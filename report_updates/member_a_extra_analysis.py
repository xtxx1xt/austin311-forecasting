"""Extra evaluation analyses added for the final report (Member A).

Usage (from the Project folder):
    python report_updates/member_a_extra_analysis.py \
        Member_A_final member_c_outputs/department_top5.csv report_updates

Inputs are the saved predictions and the daily panel; no model is refit.
Outputs (CSV) go to the third argument:
    wape.csv                      scale-free test error per model and level
    zip_relative_error.csv        per-ZIP test MAE divided by mean test demand
    bootstrap_window_diffs.csv    paired bootstrap over the 26 test windows
    validation_storm_window.csv   validation MAE with/without origin 2025-05-27
    department_share_by_quarter.csv  quarterly department shares (label drift)
    chronos2_global_blending.csv  global blending (Eq. 8-9) over an alpha grid
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

A, DEPT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUT.mkdir(exist_ok=True)
RAW = "Chronos2_Calendar_DepartmentShares_Raw"
REC = "Chronos2_Reconciled_TopDown_ForecastProportions"
RF = "RandomForest_Direct7"
WM = "SeasonalWeekdayMean_Selected"
STORM_ORIGIN = "2025-05-27"

p = pd.read_csv(A / "data/all_predictions_with_actuals.csv", dtype={"zip_code": str})
test = p[p.split == "test"]

# 1. WAPE = sum|y - yhat| / sum y
wape = (test.groupby(["level", "model"])
            .apply(lambda g: 100 * g.absolute_error.sum() / g.y_true.sum(), include_groups=False)
            .rename("WAPE_pct").reset_index())
wape.to_csv(OUT / "wape.csv", index=False)

# 2. Per-ZIP MAE relative to mean test demand
z = test[test.level == "ZIP"]
rel = z.groupby(["model", "zip_code"]).agg(MAE=("absolute_error", "mean"),
                                          mean_demand=("y_true", "mean")).reset_index()
rel["relative_MAE_pct"] = 100 * rel.MAE / rel.mean_demand
rel.to_csv(OUT / "zip_relative_error.csv", index=False)

# 3. Paired bootstrap over test windows (window-level ZIP MAE)
w = z.groupby(["model", "forecast_origin"]).absolute_error.mean().unstack(0)
rng = np.random.default_rng(42)
n = len(w)
rows = []
for a, b in [(RF, RAW), (REC, RAW), (WM, RF)]:
    d = (w[a] - w[b]).to_numpy()
    draws = np.array([d[rng.integers(0, n, n)].mean() for _ in range(10_000)])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    rows.append(dict(model_a=a, model_b=b, mean_diff=d.mean(), ci_low=lo, ci_high=hi,
                     windows_b_better=int((d > 0).sum()), windows=n))
pd.DataFrame(rows).to_csv(OUT / "bootstrap_window_diffs.csv", index=False)

# 4. Validation sensitivity to the storm window
v = p[(p.split == "validation") & (p.model == RAW)]
storm = []
for level in ["ZIP", "TOTAL"]:
    x = v[v.level == level]
    storm.append(dict(level=level, MAE_all=x.absolute_error.mean(),
                      MAE_excl_storm=x[x.forecast_origin != STORM_ORIGIN].absolute_error.mean()))
pd.DataFrame(storm).to_csv(OUT / "validation_storm_window.csv", index=False)

# 5. Department label drift (quarterly shares of TOTAL requests)
d = pd.read_csv(DEPT, parse_dates=["Date"])
t = d[d["Zip Code"].astype(str) == "TOTAL"].set_index("Date")
cols = [c for c in t.columns if c.startswith("department_")]
q = t[cols].resample("QE").sum()
(100 * q.div(q.sum(axis=1), axis=0)).round(2).to_csv(OUT / "department_share_by_quarter.csv")

# 6. Chronos-2 global blending (Sec. 3.3, Eq. 8-9) on saved raw forecasts
ZIPS = ["78701", "78702", "78703", "78705", "78722", "78723", "78751", "78752", "78756"]
raw = p[p.model == RAW]
blend_rows = []
for split in ["validation", "test"]:
    s = raw[raw.split == split]
    P = s.pivot(index=["forecast_origin", "target_date"], columns="zip_code", values="y_pred")
    Y = s.pivot(index=["forecast_origin", "target_date"], columns="zip_code", values="y_true")
    B, T = P[ZIPS].sum(axis=1), P["TOTAL"]
    assert (B > 0).all()
    for alpha in np.round(np.arange(0, 1.0001, 0.05), 2):
        newT = (1 - alpha) * B + alpha * T
        Z = P[ZIPS].mul(newT / B, axis=0)
        blend_rows.append(dict(split=split, alpha=alpha,
                               ZIP_MAE=(Z - Y[ZIPS]).abs().to_numpy().mean(),
                               ZIP_RMSE=np.sqrt(((Z - Y[ZIPS]) ** 2).to_numpy().mean()),
                               TOTAL_MAE=(newT - Y["TOTAL"]).abs().mean(),
                               TOTAL_RMSE=np.sqrt(((newT - Y["TOTAL"]) ** 2).mean())))
gb = pd.DataFrame(blend_rows)
gb.to_csv(OUT / "chronos2_global_blending.csv", index=False)
print("\n== chronos2_global_blending (alpha = 0.75, 0.85)\n",
      gb[gb.alpha.isin([0.75, 0.85])].round(4).to_string(index=False))

for f in ["wape", "bootstrap_window_diffs", "validation_storm_window"]:
    print(f"\n== {f}\n", pd.read_csv(OUT / f"{f}.csv").round(3).to_string(index=False))
