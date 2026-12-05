# Historical stock-price comparison

A small project for exploring next-session closing-price regression on the supplied historical CSVs. It compares four regressors and a persistence baseline; it is not a live forecast or investment advice.

## Files

- `stock_prediction.py` loads data, derives past-only features, trains models, evaluates splits, and creates charts.
- `predict.py` runs one ticker from the command line.
- `app.py` shows the same results in a small Streamlit app.
- `notebooks/` contains data exploration, feature engineering, and model comparison notebooks. They use the shared project code where applicable.
- `*.csv` are the supplied historical tables.

## Install and run

Use Python 3.13 from the repository root. On Windows, create the local environment and install the CPU-only PyTorch build plus project dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run an evaluation or start the app:

```powershell
.\.venv\Scripts\python.exe predict.py GOOGL
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The CLI opens a chart; add `--no-chart` for a headless run. Choose `GOOGL`, `IBM`, `JNJ`, `KO`, `NFLX`, `NIO`, or `NKE`.

## Data and target

Each CSV contains 64 columns: dates, current OHLCV values, precomputed lags and indicators, calendar values, index prices, and `Close_forcast`. The workflow reads only `Date`, `Close(t)`, and `Close_forcast`; the other supplied columns are not used. `Close_forcast` matches the close on the next dated row. The final row’s target is excluded because its target date is absent from the file.

The seven files have 5,608 rows total, no missing cells, and end on 2020-04-23. The modeling features are calculated from `Close(t)` only: current close, 1/5/20-row returns, gaps to 5/20-row moving averages, and 5/20-row return volatility. These calculations use the current or earlier rows. The 20-row warm-up and final undated target leave 5,461 usable labeled rows.

| Ticker | CSV rows | CSV dates | Usable | Train rows; target dates | Validation rows; target dates | Test rows; target dates |
| --- | ---: | --- | ---: | --- | --- | --- |
| GOOGL | 1,054 | 2016-02-17 to 2020-04-23 | 1,033 | 619; 2016-03-17 to 2018-08-29 | 207; 2018-08-30 to 2019-06-27 | 207; 2019-06-28 to 2020-04-23 |
| IBM | 131 | 2019-10-16 to 2020-04-23 | 110 | 66; 2019-11-14 to 2020-02-20 | 22; 2020-02-21 to 2020-03-23 | 22; 2020-03-24 to 2020-04-23 |
| JNJ | 1,054 | 2016-02-17 to 2020-04-23 | 1,033 | 619; 2016-03-17 to 2018-08-29 | 207; 2018-08-30 to 2019-06-27 | 207; 2019-06-28 to 2020-04-23 |
| KO | 1,054 | 2016-02-17 to 2020-04-23 | 1,033 | 619; 2016-03-17 to 2018-08-29 | 207; 2018-08-30 to 2019-06-27 | 207; 2019-06-28 to 2020-04-23 |
| NFLX | 1,054 | 2016-02-17 to 2020-04-23 | 1,033 | 619; 2016-03-17 to 2018-08-29 | 207; 2018-08-30 to 2019-06-27 | 207; 2019-06-28 to 2020-04-23 |
| NIO | 207 | 2019-06-28 to 2020-04-23 | 186 | 111; 2019-07-30 to 2020-01-06 | 37; 2020-01-07 to 2020-02-28 | 38; 2020-03-02 to 2020-04-23 |
| NKE | 1,054 | 2016-02-17 to 2020-04-23 | 1,033 | 619; 2016-03-17 to 2018-08-29 | 207; 2018-08-30 to 2019-06-27 | 207; 2019-06-28 to 2020-04-23 |
| **Total** | **5,608** | | **5,461** | **3,272** | **1,094** | **1,095** |

The row ranges above are target dates. The CSVs are precomputed feature tables and do not document full upstream provenance; this project does not download or refresh prices.

## Models and evaluation

Rows stay in date order: the first 60% train, the next 20% validate, and the final 20% test. Validation MAE selects the preferred model. All five comparisons use the same held-out target dates:

- Persistence: predict `Close(t)` as the next close.
- Linear regression.
- Random forest and XGBoost with fixed, small tree configurations.
- A small CPU PyTorch LSTM using the prior 10 feature rows. Its feature and target scalers fit on training data only; validation MAE selects its stopping epoch.

The final model comparisons refit on training plus validation data before the single held-out test evaluation. The persistence baseline matters because daily prices can change little compared with their level; a more complex model is useful only when it improves on that simple rule for unseen dates. MAE and RMSE are price-error metrics; lower is better. R² describes variance explained and may be negative. F1 is not used because this project predicts prices, not up/down classes.

The CLI prints the validation and test MAE, RMSE, and R² for every model, the selected model, and the date ranges. The included histories are short, especially IBM and NIO; a single historical split cannot establish reliable future performance. The latest estimate is labeled historical because these files end in 2020. Prices and predictions are uncertain and are not investment advice.

## Verified test results

Each model below was scored on the same chronological test dates for its ticker. Values are MAE / RMSE / R².

| Ticker | Validation selection | Persistence | Linear regression | Random forest | XGBoost | PyTorch LSTM |
| --- | --- | --- | --- | --- | --- | --- |
| GOOGL | Persistence | 18.122 / 28.420 / 0.938 | 18.382 / 28.580 / 0.937 | 66.298 / 99.001 / 0.242 | 98.794 / 134.586 / -0.400 | 108.728 / 139.203 / -0.498 |
| IBM | Persistence | 3.798 / 4.619 / 0.378 | 8.278 / 10.231 / -2.054 | 4.977 / 6.193 / -0.119 | 5.774 / 6.739 / -0.325 | 10.024 / 10.800 / -2.403 |
| JNJ | Persistence | 1.677 / 2.713 / 0.893 | 1.696 / 2.758 / 0.889 | 2.334 / 3.397 / 0.832 | 3.241 / 4.585 / 0.694 | 4.082 / 5.899 / 0.494 |
| KO | Persistence | 0.654 / 1.033 / 0.935 | 0.650 / 1.029 / 0.936 | 3.008 / 3.637 / 0.196 | 4.577 / 5.061 / -0.556 | 5.602 / 6.122 / -1.277 |
| NFLX | Linear regression | 6.543 / 9.255 / 0.948 | 6.483 / 9.195 / 0.949 | 8.072 / 11.141 / 0.925 | 16.198 / 22.954 / 0.682 | 35.190 / 43.729 / -0.155 |
| NIO | Persistence | 0.126 / 0.161 / 0.875 | 0.120 / 0.159 / 0.878 | 0.179 / 0.224 / 0.758 | 0.165 / 0.205 / 0.797 | 0.309 / 0.386 / 0.280 |
| NKE | Linear regression | 1.356 / 2.037 / 0.936 | 1.350 / 2.040 / 0.936 | 5.873 / 7.879 / 0.040 | 9.297 / 11.177 / -0.931 | 8.392 / 9.924 / -0.522 |

Validation selected persistence for five tickers and linear regression for NFLX and NKE. Persistence had the lowest test MAE for GOOGL, IBM, and JNJ; linear regression had the lowest for KO, NFLX, NIO, and NKE. The small differences for KO, NFLX, NIO, and NKE do not establish a robust advantage. The LSTM ran for all tickers but had higher test MAE than persistence and linear regression on every ticker; it reached the 40-epoch cap for NIO and NKE. Its 10-row sequences leave only 57 LSTM training sequences for IBM and 102 for NIO before validation, so those results are especially limited. The tree and sequence models did not improve the held-out MAE in this run.
