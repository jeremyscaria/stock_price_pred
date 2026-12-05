# Historical stock-price comparison

A small project for exploring next-session closing-price regression on the supplied historical CSVs. It compares four regressors and a persistence baseline; it is not a live forecast or investment advice.

## Files

- `stock_prediction.py` loads data, derives past-only features, trains models, evaluates splits, and creates charts.
- `predict.py` runs one ticker from the command line.
- `app.py` shows the same results in a small Streamlit app.
- [`notebooks/data_exploration.ipynb`](notebooks/data_exploration.ipynb) inspects the supplied data.
- [`notebooks/feature_engineering.ipynb`](notebooks/feature_engineering.ipynb) demonstrates the shared past-only feature preparation.
- [`notebooks/model_comparison.ipynb`](notebooks/model_comparison.ipynb) runs all tickers through the central evaluator and records the full results.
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

The seven files have 5,608 rows total, no missing cells, and end on 2020-04-23. GOOGL, JNJ, KO, NFLX, and NKE each have 1,054 rows from 2016-02-17; IBM has 131 rows from 2019-10-16; NIO has 207 rows from 2019-06-28. The 20-row feature warm-up and final undated target leave 5,461 usable labeled rows. The CSVs are precomputed feature tables and do not document full upstream provenance; this project does not download or refresh prices. Full per-ticker counts and chronological split dates are in the [model comparison notebook](notebooks/model_comparison.ipynb).

## Models and evaluation

Rows stay in date order: the first 60% train, the next 20% validate, and the final 20% test. Validation MAE selects the preferred model. All five comparisons use the same held-out target dates:

- Persistence: predict `Close(t)` as the next close.
- Linear regression.
- Random forest and XGBoost with fixed, small tree configurations.
- A small CPU PyTorch LSTM using the prior 10 feature rows. Its feature and target scalers fit on training data only; validation MAE selects its stopping epoch.

The final model comparisons refit on training plus validation data before the single held-out test evaluation. The persistence baseline matters because daily prices can change little compared with their level; a more complex model is useful only when it improves on that simple rule for unseen dates. MAE and RMSE are price-error metrics; lower is better. R² describes variance explained and may be negative. F1 is not used because this project predicts prices, not up/down classes.

The CLI prints the validation and test MAE, RMSE, and R² for every model, the selected model, and the date ranges. The included histories are short, especially IBM and NIO; a single historical split cannot establish reliable future performance. The latest estimate is labeled historical because these files end in 2020. Prices and predictions are uncertain and are not investment advice.

## Historical test findings

On the shared chronological test dates, persistence had the lowest MAE for GOOGL (18.122), IBM (3.798), and JNJ (1.677). Linear regression had the lowest for KO (0.650), NFLX (6.483), NIO (0.120), and NKE (1.350), though its differences from persistence were small. Random Forest, XGBoost, and the LSTM had larger MAE than both of those models on every ticker in this run. The detailed per-model MAE, RMSE, R², split counts, settings, and charts are generated in the [model comparison notebook](notebooks/model_comparison.ipynb). These single historical test windows do not establish a reliable advantage or future performance.
