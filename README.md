# Historical stock-price experiments

This project compares next-session closing-price estimates with a simple baseline using the historical feature tables in the repository. It is a small educational example, not a live forecasting service or investment advice.

## Project layout

- `stock_prediction.py` loads the shared data and implements evaluation, model selection, and charts.
- `predict.py` provides the command-line workflow.
- `app.py` provides a small Streamlit view of the same evaluation code.
- `notebooks/` contains the main data inspection and model comparison notebooks.
- `experiments/notebooks/` retains renamed historical feature-engineering, model-pipeline, LSTM, and portfolio notebooks.
- `experiments/archive/` contains the old web exports and legacy app files; they are not part of the supported workflow.
- `*.csv` are the supplied historical feature tables.

See the [notebook index](notebooks/README.md) and [experiment index](experiments/notebooks/README.md) for context.

## Install and run

Use Python 3.13. From the repository root, create the environment and install the listed packages:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run a ticker evaluation or start the app:

```powershell
.\.venv\Scripts\python.exe predict.py GOOGL
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The CLI opens a chart by default. Add `--no-chart` for batch or headless runs. Choose `GOOGL`, `IBM`, `JNJ`, `KO`, `NFLX`, `NIO`, or `NKE`.

## Data and target

Each CSV has 64 columns: a date, current OHLCV values, precomputed price lags, technical indicators, calendar fields, same-date index features, and `Close_forcast`. The target is the `Close(t)` from the next dated row. The loader checks this alignment for adjacent rows and excludes the final row’s target because its target date is not present in the file. It uses a small, explicit feature list and never passes the target into a model.

The files have no missing values. Their ranges are:

| Tickers | Rows per file | Date range |
| --- | ---: | --- |
| GOOGL, JNJ, KO, NFLX, NKE | 1,054 | 2016-02-17 to 2020-04-23 |
| IBM | 131 | 2019-10-16 to 2020-04-23 |
| NIO | 207 | 2019-06-28 to 2020-04-23 |

After excluding the final row’s undated target, the usable sample counts are one lower. IBM and NIO therefore provide particularly small evaluation windows. The CSVs contain precomputed features, not raw histories from which this project rebuilds and audits each indicator. The repository has no provenance manifest for every CSV; archived feature notebooks describe Alpha Vantage retrieval, but that does not independently establish the origin or calculation of every supplied value. The workflow does not download or refresh data.

## Evaluation and models

Rows are sorted by date and split into the earliest 60% for training, the next 20% for validation, and the final 20% for testing. Validation MAE selects the preferred model. Each model is then refit on training plus validation rows and compared once on the same held-out test dates:

- Persistence baseline: predict the next close as the current `Close(t)`.
- Linear regression.
- Random forest with a fixed, small tree depth.
- XGBoost with a fixed, small tree depth.

MAE is the average absolute price error. RMSE is in the same price units and gives larger errors more weight. Lower values are better. The persistence baseline matters because daily prices often change little relative to their level; a complex model is useful only if it beats this simple prediction on unseen dates.

In the local verification run, validation selected persistence for all seven tickers, and persistence had the lowest held-out MAE on all seven. For GOOGL, persistence MAE/RMSE was 18.009/28.233 versus 19.356/29.465 for linear regression. For IBM, it was 3.671/4.447 versus 16.539/18.695. KO linear regression had slightly lower test RMSE than persistence (1.022 versus 1.024), while its MAE was higher (0.674 versus 0.648). These are results from one historical split, not a promise of future performance.

The included files are old and some contain only a few hundred rows or fewer. A single chronological holdout is useful for a demonstration but is not enough to establish robust future performance across market conditions. No neural network is part of the supported model comparison; the archived LSTM notebook is a limited historical experiment and is not evidence of a reliable advantage on these small samples. Prices and model estimates are uncertain.

The optional final estimate uses the most recent feature row and the model preferred on validation. Its final-row target is not used for fitting. With the included 2020 data, the CLI and app label this as a **historical estimate**, not a genuine current next-session forecast.
