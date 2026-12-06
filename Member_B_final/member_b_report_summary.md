# Member B - Reproducible Experiment Summary

## Methods and protocol
We forecast daily Austin 311 request counts for nine selected ZIP codes and their aggregate TOTAL.
Training covers January 2023 through December 2024. Settings are selected on 25 non-overlapping
seven-day validation windows (January 1-June 24, 2025). The final comparison uses 26 test windows
(July 1-December 29, 2025). Historical inputs advance at each origin; model fitting and selection
never use future target observations within a forecast window.

The weekly seasonal-naive reference uses the previous week's same weekday. The selected seasonal
baseline averages the previous 52 occurrences of the target weekday, chosen from
[1, 4, 8, 13, 26, 52] using validation ZIP MAE. A pooled ZIP Random Forest and a separate TOTAL Random
Forest directly predict seven targets. RFs use origin-relative lags, rolling statistics, known
future calendars, and ZIP indicators, and are fitted only on 2023-2024 labels.

Member C supplied nonnegative median forecasts from Chronos-2 with full calendar and top-five
plus OTHER department rolling shares. ZIPs are forecast jointly and TOTAL separately. Member B
compared bottom-up, forecast-proportion top-down, nonnegative OLS, and structural nonnegative WLS.
The validation-selected coherent method was **TopDown_ForecastProportions**. The raw-versus-reconciled
accuracy recommendation, also fixed on validation, was **Chronos2_Reconciled_TopDown_ForecastProportions**.
No TSFM inference or fine-tuning was rerun in this notebook.

## Validation results
| model | ZIP_MAE | ZIP_RMSE | TOTAL_MAE | TOTAL_RMSE |
| --- | --- | --- | --- | --- |
| Chronos2_Reconciled_TopDown_ForecastProportions | 7.435488 | 11.502242 | 37.669021 | 67.622675 |
| Chronos2_Calendar_DepartmentShares_Raw | 7.473147 | 11.634626 | 37.669021 | 67.622675 |
| SeasonalWeekdayMean_Selected | 8.115385 | 12.541916 | 46.504835 | 77.023459 |
| RandomForest_Direct7 | 8.281903 | 12.410225 | 41.283446 | 69.719775 |
| SeasonalNaive_7d | 10.814603 | 15.984655 | 57.685714 | 92.817517 |

## Reconciliation before/after
Positive improvement percentages mean lower error; negative values mean worse performance.
| split | level | metric | raw | reconciled | error_reduction | improvement_pct |
| --- | --- | --- | --- | --- | --- | --- |
| validation | ZIP | MAE | 7.473147 | 7.435488 | 0.037659 | 0.503920 |
| validation | ZIP | RMSE | 11.634626 | 11.502242 | 0.132384 | 1.137844 |
| validation | TOTAL | MAE | 37.669021 | 37.669021 | -0.000000 | -0.000000 |
| validation | TOTAL | RMSE | 67.622675 | 67.622675 | 0.000000 | 0.000000 |
| test | ZIP | MAE | 5.824193 | 5.866756 | -0.042563 | -0.730802 |
| test | ZIP | RMSE | 8.030929 | 8.108454 | -0.077525 | -0.965334 |
| test | TOTAL | MAE | 26.950876 | 26.950876 | 0.000000 | 0.000000 |
| test | TOTAL | RMSE | 34.432285 | 34.432285 | 0.000000 | 0.000000 |

## Final test results
| model | ZIP_MAE | ZIP_RMSE | TOTAL_MAE | TOTAL_RMSE |
| --- | --- | --- | --- | --- |
| Chronos2_Calendar_DepartmentShares_Raw | 5.824193 | 8.030929 | 26.950876 | 34.432285 |
| Chronos2_Reconciled_TopDown_ForecastProportions | 5.866756 | 8.108454 | 26.950876 | 34.432285 |
| RandomForest_Direct7 | 6.244931 | 8.502228 | 29.672272 | 38.639240 |
| SeasonalWeekdayMean_Selected | 6.933620 | 9.570254 | 37.030220 | 51.950225 |
| SeasonalNaive_7d | 8.133089 | 11.194637 | 36.362637 | 49.203658 |

Under the frozen reconciliation choice, test ZIP MAE increased from 5.824193 to 5.866756; signed error reduction -0.731%. This is a descriptive held-out comparison, not evidence of statistical significance.

## Interpretation and limitations
Reconciliation enforces the nine-ZIP sum constraint but is not guaranteed to improve accuracy.
Top-down preserves the independently forecasted TOTAL; bottom-up preserves ZIP forecasts.
All coherent methods produce nonnegative fractional point forecasts, not coherent prediction
intervals or a calibrated joint distribution. TOTAL is not citywide demand.

The baseline RF is intentionally the earlier Member B direct-seven-output design. Its results
need not equal the deck's different RF. Do not replace notebook metrics with preliminary slide
numbers. The 52-week weekday-mean candidate corresponds to the deck's seasonal baseline.

TSFM augmentation and many settings were explored on the same validation period by Member C;
validation gains can be optimistic. Forecasts may also reflect the pretraining knowledge of a
foundation model; absence of project fine-tuning does not prove absence of pretraining overlap.
The source data are a later snapshot, not an archived real-time feed, so revisions and reporting
latency are not audited. Department categories and calendar annotations are used as supplied by
the team. This notebook verifies computational leakage boundaries, not historical data vintages.

The notebook's choices are validation-only. Member C's final-test script includes score
calculation, so we cannot certify that the test results were never previously viewed by any
team member. Do not tune further on these test scores and call a repeated result untouched.

Member B timings are CPU feature/prediction/postprocessing timings; Member C's supplied GPU
latency is not a directly comparable measurement and has not been rerun here.

## Attribution and AI assistance
Data preparation and calendar annotations: Member A/team. Chronos inference and exported
predictions: Member C (`ECE381K_Austin311_C.py`, `evaluate_best_tsfm_test.py`,
`export_team_predictions.py`, `tsfm_settings.json`). Member B notebook construction, debugging,
and documentation were assisted by ChatGPT. The submitting team must review the implementation,
rerun it in its own environment, and take responsibility for the reported findings.

## References
[1] scikit-learn, RandomForestRegressor API (native multi-output regression):
https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
[2] Hyndman and Athanasopoulos, Forecasting: Principles and Practice, forecast reconciliation
and structural scaling: https://otexts.com/fpp3/reconciliation.html
[3] SciPy, scipy.optimize.nnls (nonnegative least squares):
https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.nnls.html
