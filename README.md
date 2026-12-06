# Austin 311 Service Demand Forecasting

ECE 381K Applied Machine Learning, Fall 2026, Group 7: Xiner Tan, Cihang Huang, Jisu Kim.

We forecast daily Austin 311 service requests seven days ahead for nine central-Austin ZIP codes and their sum (TOTAL). We compare seasonal baselines and a direct multi-output Random Forest with six pretrained time-series models (Chronos-Bolt, Moirai-2, TiRex-2, TimesFM-2.5, Chronos-2, TimesFM-3.0), and evaluate hierarchical reconciliation between the ZIP and TOTAL levels.

## Data

Source: [City of Austin Open Data, Austin 311 Public Data (dataset xwdj-i9he)](https://data.austintexas.gov/d/xwdj-i9he), downloaded on November 9, 2026.

| Step | File | Rows |
|---|---|---|
| Full export | `Austin_311_Public_Data_20261109.csv` (not in repo, 1 GB) | 2,582,600 |
| Created Date in 2023–2025 | `Austin_311_2023_2025.csv` / `_slim.csv` (not in repo) | 943,098 |
| Ten ZIP codes around the UT campus | `Austin_311_UT_10ZIP_2023_2025.csv` (not in repo, 28 MB) | 269,017 |
| Daily panel, nine ZIPs (78712 removed: 891 requests in three years) + TOTAL | `data/Austin_311_UT_daily_training.csv` | 10,960 daily rows; 268,126 requests |

The large intermediate files are available on Box: **[Box link]**. They can also be rebuilt from the public dataset with the steps above.

Splits: training Jan 2023–Dec 2024; validation Jan–Jun 2025 (25 weekly windows); test Jul–Dec 2025 (26 weekly windows). The shared windows are in `data/forecast_windows.csv`.

## Repository layout

| Folder | Owner | Contents |
|---|---|---|
| `data/` | Xiner Tan | Daily ZIP–TOTAL panel with calendar fields; forecast windows |
| `SNRF baseline/` | Cihang Huang | Seasonal-naive, weekday-mean and Random Forest validation/test predictions and settings |
| `Member_B_final/` | Cihang Huang | `Member_B_Austin311.ipynb`: baselines, Random Forest, Chronos-2 reconciliation (bottom-up, top-down, NN-OLS, NN-WLS) |
| `Member_C_Outputs/` | Jisu Kim | `ECE381K_Austin311_C.py` (pretrained-model search; needs a CUDA GPU), `evaluate_best_tsfm_test.py`, `export_team_predictions.py`, selected settings and predictions |
| `Member_A_final/` | Xiner Tan | `member_a_evaluate.py`: independent scoring of all saved predictions, 195 integrity checks, tables and figures (CPU only) |
| `report_updates/` | Xiner Tan | `member_a_extra_analysis.py`, `member_a_replot_figures.py`: additional analyses and report figures |

## Reproducing the report

| Report item | How to reproduce |
|---|---|
| Tables 7–8 (baseline and RF search), Chronos-2 reconciliation | Run `Member_B_final/Member_B_Austin311.ipynb` |
| Chronos-2 / TiRex-2 search and selected configuration | `python Member_C_Outputs/ECE381K_Austin311_C.py --model chronos2` (GPU), then `evaluate_best_tsfm_test.py` |
| Table 2, Table 3, TimesFM-3.0 rows of Tables 5–6 | **[TODO Jisu: add scripts and predictions]** |
| Table 4, Figures 2–3, coherence and reconciliation summaries | `cd Member_A_final && python member_a_evaluate.py` |

Software: Python 3.12–3.13, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0, Matplotlib 3.10.8 (see `Member_A_final/requirements.txt`). Pretrained models: **[TODO Jisu: torch / chronos / tirex2 / timesfm versions, GPU]**.

## Code reuse and AI assistance

Pretrained models are run through their released inference packages without modification. See Section 7 of the report for what was reused, what the team wrote, and how AI tools were used.
