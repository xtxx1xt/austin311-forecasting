from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("member_c_outputs")
OUT.mkdir(exist_ok=True)

SOURCES = {
    "validation": Path(
        "results/department/chronos2/"
        "shares_department_top5_full_1096_joint_zip.csv"
    ),
    "test": Path(
        "results/final_test/chronos2/"
        "shares_department_top5_full_1096_joint_zip.csv"
    )
}

windows = pd.read_csv(
    "data/forecast_windows.csv",
    parse_dates=["forecast_origin"]
)

base = pd.read_csv(
    "data/Austin_311_UT_daily_training.csv",
    dtype={"Zip Code": str}
)

nodes = sorted(base["Zip Code"].unique())

KEY = [
    "split", "forecast_origin",
    "target_date", "zip_code"
]

COLS = KEY + ["horizon", "model", "y_pred"]

for split, path in SOURCES.items():

    if not path.exists():
        print(f"Skipping {split}: file not generated yet")
        continue

    df = pd.read_csv(
        path,
        dtype={"Zip Code": str}
    ).rename(columns={
        "Date": "target_date",
        "Zip Code": "zip_code"
    })

    if "split" in df:
        assert df["split"].eq(split).all()

    df["split"] = split
    df["model"] = "Selected_TSFM"

    for c in ["target_date", "forecast_origin"]:
        df[c] = pd.to_datetime(df[c])

    df["horizon"] = (
        df["target_date"] - df["forecast_origin"]
    ).dt.days

    assert np.isfinite(df["y_pred"]).all()
    assert not df.duplicated(KEY).any()

    # Match Member B's nonnegative prediction policy
    negative = (df["y_pred"] < 0).sum()
    print("Negative predictions:", negative)
    df["y_pred"] = df["y_pred"].clip(lower=0)

    expected = pd.DataFrame([
        (split, r.forecast_origin,
         r.forecast_origin + pd.Timedelta(days=h), z)
        for r in windows[
            windows["split"] == split
        ].itertuples()
        for h in range(1, 8)
        for z in nodes
    ], columns=KEY)

    check = expected.merge(
        df[KEY],
        on=KEY,
        how="outer",
        indicator=True,
        validate="one_to_one"
    )

    assert check["_merge"].eq("both").all()

    df = df[COLS].sort_values(KEY + ["model"])

    output = OUT / f"tsfm_{split}_predictions.csv"

    df.to_csv(
        output,
        index=False,
        date_format="%Y-%m-%d"
    )

    print(f"\nSaved: {output}")
    print("Rows:", len(df))
    print("Windows:", df["forecast_origin"].nunique())
    print("Series:", df["zip_code"].nunique())
    print(df.head())

