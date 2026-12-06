
import argparse
import json
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd
import torch

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    choices=["chronos2", "tirex2"],
    required=True
)
parser.add_argument("--sanity", action="store_true")
parser.add_argument("--resume", action="store_true")
parser.add_argument(
    "--phase",
    choices=["calendar", "semantic", "decomposition", "all"],
    default="all"
)
args = parser.parse_args()

MODEL = args.model
H = 7

LENGTHS = [90, 365, 730, 1096]
MODES = ["independent", "joint_zip"]

OUT = Path("results/final_test") / MODEL
if args.sanity:
    OUT = OUT / "sanity"

OUT.mkdir(parents=True, exist_ok=True)

BASE = "data/Austin_311_UT_daily_training.csv"

base = pd.read_csv(
    BASE,
    dtype={"Zip Code": str},
    parse_dates=["Date"]
).sort_values(["Zip Code", "Date"])

with open("data/expanded/feature_metadata.json") as f:
    metadata = json.load(f)

windows = pd.read_csv(
    "data/forecast_windows.csv",
    parse_dates=[
        "forecast_origin",
        "target_start",
        "target_end"
    ]
)

windows = windows[
    windows["split"] == "test"
].sort_values("forecast_origin")

TRAIN_END = pd.Timestamp("2024-12-31")

if args.sanity:
    windows = windows.head(1)
    LENGTHS = [730]

IDS = sorted(base["Zip Code"].unique())
ZIP_IDS = [z for z in IDS if z != "TOTAL"]

TARGET = "Request Count"

def as_binary(s):

    out = (
        s.astype(str)
        .str.lower()
        .str.strip()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "1.0": 1,
            "0.0": 0
        })
    )

    assert out.notna().all()
    return out.astype(float)


# =====================================
# Calendar encoding
# =====================================

holiday_names = sorted(
    base.loc[
        base["Date"] <= TRAIN_END,
        "holiday_name"
    ].dropna().astype(str).unique()
)

def encode_calendar(df):

    df = df.copy()

    dow = df["Date"].dt.day_of_week
    month = df["Date"].dt.month - 1

    df["dow_sin"] = np.sin(2*np.pi*dow/7)
    df["dow_cos"] = np.cos(2*np.pi*dow/7)

    df["month_sin"] = np.sin(2*np.pi*month/12)
    df["month_cos"] = np.cos(2*np.pi*month/12)

    df["weekend_flag"] = as_binary(
        df["is_weekend"]
    )

    df["holiday_flag"] = as_binary(
        df["is_holiday"]
    )

    names = df["holiday_name"].fillna(
        "NO_HOLIDAY"
    ).astype(str)

    holiday_cols = []

    for i, name in enumerate(holiday_names):

        col = f"holiday_{i:02d}"

        df[col] = (names == name).astype(float)

        holiday_cols.append(col)

    df["holiday_other"] = (
        (names != "NO_HOLIDAY")
        & ~names.isin(holiday_names)
    ).astype(float)

    holiday_cols.append("holiday_other")

    calendar = [
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "weekend_flag",
        "holiday_flag"
    ] + holiday_cols

    return df, calendar


base, CALENDAR = encode_calendar(base)

CALENDAR_BASIC = [
    "dow_sin", "dow_cos",
    "month_sin", "month_cos"
]

CALENDAR_WEEKEND = CALENDAR_BASIC + [
    "weekend_flag"
]

print("Calendar covariates:", CALENDAR)
print("Training holiday vocabulary:", holiday_names)


# =====================================
# Model loading
# =====================================

assert torch.cuda.is_available()

print("GPU:", torch.cuda.get_device_name(0))

if MODEL == "chronos2":

    from chronos import Chronos2Pipeline

    model = Chronos2Pipeline.from_pretrained(
        "amazon/chronos-2",
        device_map="cuda"
    )

else:

    from tirex2 import TimeseriesType, load_model

    model = load_model(
        "NX-AI/TiRex-2",
        device="cuda"
    )


# =====================================
# Experimental configurations
# =====================================

CONFIGS = {}

def register(name, df, targets, past, future):

    CONFIGS[name] = {
        "df": df,
        "targets": targets,
        "past": past,
        "future": future
    }


if args.phase in ["calendar", "all"]:

    register(
        "C0_univariate",
        base, [TARGET], [], []
    )

    register(
        "C1_basic_calendar",
        base, [TARGET], [], CALENDAR_BASIC
    )

    register(
        "C2_calendar_weekend",
        base, [TARGET], [], CALENDAR_WEEKEND
    )

    register(
        "C3_full_calendar",
        base, [TARGET], [], CALENDAR
    )


if args.phase in [
    "semantic", "decomposition", "all"
]:

    for name, info in metadata.items():

        df = pd.read_csv(
            f"data/expanded/{name}.csv",
            dtype={"Zip Code": str},
            parse_dates=["Date"]
        ).sort_values(["Zip Code", "Date"])

        df, _ = encode_calendar(df)

        cols = info["features"]

        if args.phase in ["semantic", "all"]:

            # Historical absolute counts
            register(
                f"counts_{name}",
                df, [TARGET], cols, CALENDAR
            )

            # Composition features:
            # trailing 7-day and 28-day shares
            shares = df.copy()
            share_cols = []

            denominator = df.groupby(
                "Zip Code"
            )[TARGET]

            for k in [7, 28]:

                total = denominator.transform(
                    lambda s: s.rolling(
                        k, min_periods=1
                    ).sum()
                )

                for c in cols:

                    numerator = df.groupby(
                        "Zip Code"
                    )[c].transform(
                        lambda s: s.rolling(
                            k, min_periods=1
                        ).sum()
                    )

                    new_col = f"{c}_share{k}"

                    shares[new_col] = (
                        numerator
                        / total.replace(0, np.nan)
                    ).fillna(0)

                    share_cols.append(new_col)

            register(
                f"shares_{name}",
                shares, [TARGET],
                share_cols, CALENDAR
            )

        # Decomposition requires a single
        # mutually exclusive feature family.
        if (
            args.phase in ["decomposition", "all"]
            and not name.startswith("combined")
        ):

            assert np.array_equal(
                df[cols].sum(axis=1).to_numpy(),
                df[TARGET].to_numpy()
            )

            register(
                f"decompose_{name}",
                df, cols, [], CALENDAR
            )


if args.sanity:

    selected = [
        "C0_univariate",
        "C3_full_calendar",
        "counts_department_top5",
        "shares_department_top5",
        "decompose_department_top5"
    ]

    CONFIGS = {
        k: v for k, v in CONFIGS.items()
        if k in selected
    }


# =====================================
# Historical and future inputs
# =====================================

def get_inputs(info, origin, length):

    df = info["df"]

    hist = (
        df[df["Date"] <= origin]
        .groupby("Zip Code", sort=False)
        .tail(length)
        .copy()
    )

    future = df[
        (df["Date"] > origin)
        & (
            df["Date"]
            <= origin + pd.Timedelta(days=H)
        )
    ][
        ["Zip Code", "Date"] + info["future"]
    ].copy()

    assert hist["Date"].max() == origin
    assert len(future) == len(IDS)*H

    return hist, future


# =====================================
# Chronos-2
# =====================================

def predict_chronos(
    hist, future, targets, past, known, mode
):

    contexts = []
    futures = []

    for target in targets:

        context = hist[
            ["Zip Code", "Date", target]
            + past + known
        ].copy()

        context["id"] = (
            context["Zip Code"]
            + "__" + target
        )

        context = context.rename(columns={
            "Date": "timestamp",
            target: "target"
        })

        contexts.append(
            context.drop(columns=["Zip Code"])
        )

        if known:

            f = future[
                ["Zip Code", "Date"] + known
            ].copy()

            f["id"] = (
                f["Zip Code"] + "__" + target
            )

            f = f.rename(columns={
                "Date": "timestamp"
            })

            futures.append(
                f.drop(columns=["Zip Code"])
            )

    context = pd.concat(
        contexts, ignore_index=True
    )

    future_df = (
        pd.concat(futures, ignore_index=True)
        if futures else None
    )

    if mode == "independent":

        groups = [context]

    else:

        mask = context["id"].str.startswith(
            "TOTAL__"
        )

        groups = [
            context[~mask],
            context[mask]
        ]

    outputs = []

    for group in groups:

        kwargs = {}

        if future_df is not None:

            kwargs["future_df"] = future_df[
                future_df["id"].isin(
                    group["id"].unique()
                )
            ]

        pred = model.predict_df(
            group,
            prediction_length=H,
            quantile_levels=[0.1, 0.5, 0.9],
            id_column="id",
            timestamp_column="timestamp",
            target="target",
            cross_learning=(mode == "joint_zip"),
            batch_size=256,
            **kwargs
        )

        pred["Zip Code"] = (
            pred["id"].str.split("__", n=1).str[0]
        )

        pred["component"] = (
            pred["id"].str.split("__", n=1).str[1]
        )

        pred["Date"] = pred["timestamp"]
        pred["y_pred"] = pred["0.5"]

        outputs.append(
            pred[[
                "Zip Code", "component",
                "Date", "y_pred"
            ]]
        )

    return pd.concat(
        outputs, ignore_index=True
    )


# =====================================
# TiRex-2
# =====================================

def predict_tirex(
    hist, future, targets, past, known,
    mode, origin
):

    if mode == "independent":

        groups = [[z] for z in IDS]

    else:

        groups = [ZIP_IDS, ["TOTAL"]]

    inputs = []
    output_labels = []

    for group in groups:

        target_values = []
        past_values = []
        future_values = []
        labels = []

        for z in group:

            h = hist[
                hist["Zip Code"] == z
            ].sort_values("Date")

            f = future[
                future["Zip Code"] == z
            ].sort_values("Date")

            for target in targets:

                target_values.append(
                    h[target].to_numpy(
                        dtype=np.float32
                    )
                )

                labels.append((z, target))

            for c in past:

                past_values.append(
                    h[c].to_numpy(
                        dtype=np.float32
                    )
                )

            # Known covariates span T + H.
            for c in known:

                future_values.append(
                    np.concatenate([
                        h[c].to_numpy(
                            dtype=np.float32
                        ),
                        f[c].to_numpy(
                            dtype=np.float32
                        )
                    ])
                )

        def tensor(values):

            if not values:
                return None

            return torch.from_numpy(
                np.stack(values)
            )

        inputs.append(
            TimeseriesType(
                target=tensor(target_values),
                past_covariates=tensor(past_values),
                future_covariates=tensor(
                    future_values
                )
            )
        )

        output_labels.append(labels)

    output = model.forecast(
        inputs,
        prediction_length=H,
        output_type="numpy",
        tta_sign_flip=False,
        tta_diff=True,
        pad_context=True
    )

    dates = pd.date_range(
        origin + pd.Timedelta(days=1),
        periods=H
    )

    rows = []

    for labels, q in zip(
        output_labels, output
    ):

        q = np.asarray(q)

        assert q.shape == (
            len(labels), 9, H
        ), q.shape

        for i, (z, target) in enumerate(labels):

            for j, date in enumerate(dates):

                rows.append({
                    "Zip Code": z,
                    "component": target,
                    "Date": date,
                    "y_pred": q[i, 4, j]
                })

    return pd.DataFrame(rows)


def forecast(info, origin, length, mode):

    hist, future = get_inputs(
        info, origin, length
    )

    targets = info["targets"]
    past = info["past"]
    known = info["future"]

    if MODEL == "chronos2":

        pred = predict_chronos(
            hist, future, targets,
            past, known, mode
        )

    else:

        pred = predict_tirex(
            hist, future, targets,
            past, known, mode, origin
        )

    assert len(pred) == len(IDS)*H*len(targets)

    assert np.isfinite(pred["y_pred"]).all()

    return pred


# =====================================
# Run experiments
# =====================================


# Restrict experiments to calendar and department information.
original = CONFIGS.copy()
CONFIGS = {}

calendar_options = {
    "basic": CALENDAR_BASIC,
    "holiday": CALENDAR_BASIC + ["holiday_flag"],
    "full": CALENDAR
}

if args.phase in ["calendar", "all"]:

    register(
        "univariate",
        base, [TARGET], [], []
    )

    for cal_name, cal_cols in calendar_options.items():

        register(
            f"calendar_{cal_name}",
            base, [TARGET], [], cal_cols
        )

if args.phase in ["semantic", "all"]:

    for cal_name, cal_cols in calendar_options.items():

        # Matched calendar-only baseline
        register(
            f"calendar_{cal_name}",
            base, [TARGET], [], cal_cols
        )

        for name, info in original.items():

            if not (
                name.startswith("counts_department_")
                or name.startswith("shares_department_")
            ):
                continue

            register(
                f"{name}_{cal_name}",
                info["df"],
                info["targets"],
                info["past"],
                cal_cols
            )

if args.phase == "decomposition":

    for cal_name, cal_cols in calendar_options.items():

        for name, info in original.items():

            if not name.startswith(
                "decompose_department_"
            ):
                continue

            register(
                f"{name}_{cal_name}",
                info["df"],
                info["targets"],
                info["past"],
                cal_cols
            )

if args.sanity:

    CONFIGS = {
        k: v for k, v in CONFIGS.items()
        if "top5" in k or k.startswith("calendar_")
    }


# Freeze the configuration selected on validation.
CONFIGS = {
    "shares_department_top5_full":
        CONFIGS["shares_department_top5_full"]
}

LENGTHS = [1096]
MODES = ["joint_zip"]

configs = list(product(
    CONFIGS, LENGTHS, MODES
))

summary_file = OUT / f"summary_{args.phase}.csv"

if args.resume and summary_file.exists():

    summary = pd.read_csv(
        summary_file
    ).to_dict("records")

else:

    summary = []

failures = []

for i, (name, length, mode) in enumerate(configs):

    experiment = f"{name}_{length}_{mode}"
    info = CONFIGS[name]

    path = OUT / f"{experiment}.csv"

    completed = any(
        r["experiment"] == experiment
        for r in summary
    )

    if args.resume and completed and path.exists():

        print("Skipping:", experiment)
        continue

    print(
        f"\n[{i+1}/{len(configs)}] "
        f"{experiment}",
        flush=True
    )

    try:

        predictions = []
        components = []
        latencies = []
        memory = []

        with torch.inference_mode():

            forecast(
                info,
                windows.iloc[0]["forecast_origin"],
                length, mode
            )

        torch.cuda.synchronize()

        for _, window in windows.iterrows():

            origin = window["forecast_origin"]

            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

            start = time.perf_counter()

            with torch.inference_mode():

                pred = forecast(
                    info, origin,
                    length, mode
                )

            torch.cuda.synchronize()

            latencies.append(
                time.perf_counter() - start
            )

            memory.append(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

            pred["forecast_origin"] = origin

            # Save individual service forecasts
            if len(info["targets"]) > 1:

                actual_components = (
                    info["df"][
                        ["Zip Code", "Date"]
                        + info["targets"]
                    ].melt(
                        id_vars=["Zip Code", "Date"],
                        var_name="component",
                        value_name="y_true"
                    )
                )

                comp = pred.merge(
                    actual_components,
                    on=[
                        "Zip Code", "Date",
                        "component"
                    ],
                    validate="one_to_one"
                )

                components.append(comp)

            # Sum predicted component counts
            pred = pred.groupby(
                ["Zip Code", "Date"],
                as_index=False
            )["y_pred"].sum()

            pred = pred.merge(
                base[[
                    "Zip Code",
                    "Date",
                    TARGET
                ]],
                on=["Zip Code", "Date"],
                validate="one_to_one"
            ).rename(columns={
                TARGET: "y_true"
            })

            assert len(pred) == 70

            assert pred["Date"].min() == (
                window["target_start"]
            )

            assert pred["Date"].max() == (
                window["target_end"]
            )

            pred["forecast_origin"] = origin
            pred["model"] = MODEL
            pred["experiment"] = experiment
            pred["split"] = "test"

            predictions.append(pred)

        pred = pd.concat(
            predictions, ignore_index=True
        )

        assert len(pred) == len(windows)*70

        pred.to_csv(path, index=False)

        if components:

            pd.concat(
                components, ignore_index=True
            ).to_csv(
                OUT / f"{experiment}_components.csv",
                index=False
            )

        summary = [
            r for r in summary
            if r["experiment"] != experiment
        ]

        for level, sub in [
            ("ZIP", pred[pred["Zip Code"] != "TOTAL"]),
            ("TOTAL", pred[pred["Zip Code"] == "TOTAL"]),
            ("ALL", pred)
        ]:

            err = sub["y_true"] - sub["y_pred"]

            summary.append({
                "model": MODEL,
                "experiment": experiment,
                "dataset": name,
                "context_length": length,
                "mode": mode,
                "n_targets": len(info["targets"]),
                "n_past_covariates": len(info["past"]),
                "n_future_covariates": len(info["future"]),
                "level": level,
                "MAE": np.abs(err).mean(),
                "RMSE": np.sqrt((err**2).mean()),
                "latency_ms": np.mean(latencies)*1000,
                "peak_gpu_mib": max(memory),
                "n_windows": len(windows)
            })

        pd.DataFrame(summary).to_csv(
            summary_file, index=False
        )

        print(
            f"ZIP MAE={summary[-3]['MAE']:.6f} | "
            f"RMSE={summary[-3]['RMSE']:.6f} | "
            f"Latency={np.mean(latencies)*1000:.2f} ms",
            flush=True
        )

    except Exception as exc:

        print("FAILED:", repr(exc), flush=True)

        failures.append({
            "experiment": experiment,
            "error": repr(exc)
        })

        pd.DataFrame(failures).to_csv(
            OUT / f"failures_{args.phase}.csv",
            index=False
        )

        torch.cuda.empty_cache()

if summary:

    result = pd.DataFrame(summary)

    z = result[
        result["level"] == "ZIP"
    ].sort_values("MAE")

    print("\n===== TOP 30 CONFIGURATIONS =====")
    print(z.head(30).to_string(index=False))

    print("\n===== BEST PER DATASET =====")

    print(
        z.groupby("dataset", sort=False)
        .head(1).to_string(index=False)
    )

print("\nFailed configurations:", len(failures))
