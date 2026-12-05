"""Shared data, model, and evaluation code for the stock-price project."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
TICKERS = ("GOOGL", "IBM", "JNJ", "KO", "NFLX", "NIO", "NKE")
TARGET = "Close_forcast"
PERSISTENCE = "Persistence baseline"

# These values are available after the close on the input date. The target is
# the close on the next dated row. The supplied indicators are not recalculated.
FEATURES = (
    "Close(t)",
    "S_Close(t-1)",
    "S_Close(t-2)",
    "S_Close(t-3)",
    "S_Close(t-5)",
    "MA5",
    "MA20",
    "MA50",
    "MA200",
    "RSI",
    "MACD",
    "QQQ_Close",
    "SnP_Close",
    "DJIA_Close",
)


@dataclass
class Evaluation:
    ticker: str
    data_end: pd.Timestamp
    train_rows: int
    validation_rows: int
    test_rows: int
    selected_model: str
    validation_metrics: pd.DataFrame
    test_metrics: pd.DataFrame
    predictions: pd.DataFrame
    forecast_input_date: pd.Timestamp
    forecast_status: str
    forecast_note: str
    forecast_estimate: float
    persistence_estimate: float


def model_factories() -> dict[str, object]:
    """Return fixed, small model configurations for a fair comparison."""
    return {
        "Linear regression": lambda: LinearRegression(),
        "Random forest": lambda: RandomForestRegressor(
            n_estimators=100,
            max_depth=4,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=1,
        ),
        "XGBoost": lambda: XGBRegressor(
            objective="reg:squarederror",
            n_estimators=100,
            max_depth=2,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        ),
    }


def load_ticker_data(ticker: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load data and return dated labels plus the final feature row."""
    ticker = ticker.upper()
    if ticker not in TICKERS:
        raise ValueError(f"Ticker must be one of: {', '.join(TICKERS)}")

    path = ROOT / f"{ticker}.csv"
    data = pd.read_csv(path, parse_dates=["Date"])
    required = ["Date", *FEATURES, TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"{path.name} is missing required columns: {', '.join(missing)}")

    data = data[required].sort_values("Date").reset_index(drop=True)
    if data["Date"].isna().any() or data["Date"].duplicated().any():
        raise ValueError(f"{path.name} has invalid or duplicate dates")

    # The supplied target should equal the following dated row's close. The
    # final target has no matching date in this file and is intentionally unused.
    expected = pd.to_numeric(data["Close(t)"], errors="coerce").shift(-1)
    observed = pd.to_numeric(data[TARGET], errors="coerce")
    adjacent = expected.notna() & observed.notna()
    if not adjacent.any() or not np.allclose(
        observed[adjacent].to_numpy(), expected[adjacent].to_numpy(), rtol=1e-8, atol=1e-8
    ):
        raise ValueError(f"{path.name} target does not match the next dated row's close")

    data["Target date"] = data["Date"].shift(-1)
    feature_rows = data.dropna(subset=["Date", *FEATURES]).reset_index(drop=True)
    labeled_rows = feature_rows.dropna(subset=[TARGET, "Target date"]).reset_index(drop=True)
    if len(labeled_rows) < 30:
        raise ValueError("At least 30 dated target rows are required for chronological evaluation")
    return labeled_rows, feature_rows.iloc[[-1]].reset_index(drop=True)


def _error_row(name: str, actual: pd.Series, predicted: np.ndarray) -> dict[str, float | str]:
    return {
        "Model": name,
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
    }


def evaluate_ticker(ticker: str) -> Evaluation:
    """Select a model on validation data and compare all models on one test window."""
    labeled, latest = load_ticker_data(ticker)
    train_end = int(len(labeled) * 0.60)
    validation_end = int(len(labeled) * 0.80)
    if train_end < 20 or validation_end <= train_end or validation_end >= len(labeled):
        raise ValueError("Not enough dated rows for chronological train/validation/test splits")

    train = labeled.iloc[:train_end]
    validation = labeled.iloc[train_end:validation_end]
    development = labeled.iloc[:validation_end]
    test = labeled.iloc[validation_end:]

    validation_rows = [
        _error_row(
            PERSISTENCE,
            validation[TARGET],
            validation["Close(t)"].to_numpy(),
        )
    ]
    factories = model_factories()
    for name, factory in factories.items():
        model = factory()
        model.fit(train[list(FEATURES)], train[TARGET])
        validation_rows.append(
            _error_row(name, validation[TARGET], model.predict(validation[list(FEATURES)]))
        )
    validation_metrics = pd.DataFrame(validation_rows).sort_values("MAE").reset_index(drop=True)
    selected_model = str(validation_metrics.iloc[0]["Model"])

    predictions = pd.DataFrame(
        {
            "Date": test["Target date"].to_numpy(),
            "Actual next close": test[TARGET].to_numpy(),
            PERSISTENCE: test["Close(t)"].to_numpy(),
        }
    )
    test_rows = [
        _error_row(PERSISTENCE, test[TARGET], test["Close(t)"].to_numpy())
    ]
    for name, factory in factories.items():
        model = factory()
        model.fit(development[list(FEATURES)], development[TARGET])
        prediction = model.predict(test[list(FEATURES)])
        predictions[name] = prediction
        test_rows.append(_error_row(name, test[TARGET], prediction))
    test_metrics = pd.DataFrame(test_rows).sort_values("MAE").reset_index(drop=True)

    latest_date = pd.Timestamp(latest["Date"].iloc[0])
    latest_target = latest[TARGET].iloc[0]
    current_cutoff = pd.Timestamp(date.today()) - pd.Timedelta(days=4)
    if pd.notna(latest_target) or latest_date < current_cutoff:
        forecast_status = "Historical estimate"
        forecast_note = (
            "The input data is historical. This estimate is anchored to the final feature date "
            "in the CSV and is not a current-market forecast."
        )
    else:
        forecast_status = "Next-session estimate"
        forecast_note = "Uses the latest dated feature row; the CSV has no target for that row."

    persistence_estimate = float(latest["Close(t)"].iloc[0])
    if selected_model == PERSISTENCE:
        forecast_estimate = persistence_estimate
    else:
        final_model = factories[selected_model]()
        # Fit only labels whose target dates are already known by the final
        # feature date; the final row's target is deliberately excluded.
        final_model.fit(labeled[list(FEATURES)], labeled[TARGET])
        forecast_estimate = float(final_model.predict(latest[list(FEATURES)])[0])

    return Evaluation(
        ticker=ticker.upper(),
        data_end=latest_date,
        train_rows=len(train),
        validation_rows=len(validation),
        test_rows=len(test),
        selected_model=selected_model,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        predictions=predictions,
        forecast_input_date=latest_date,
        forecast_status=forecast_status,
        forecast_note=forecast_note,
        forecast_estimate=forecast_estimate,
        persistence_estimate=persistence_estimate,
    )


def evaluation_figure(result: Evaluation) -> plt.Figure:
    """Create a held-out chart showing actual values and all four comparisons."""
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(result.predictions["Date"], result.predictions["Actual next close"], label="Actual next close")
    for name in ("Linear regression", "Random forest", "XGBoost", PERSISTENCE):
        axis.plot(result.predictions["Date"], result.predictions[name], label=name)
    axis.set_title(f"{result.ticker}: chronological test window")
    axis.set_xlabel("Target date")
    axis.set_ylabel("Close price")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def print_evaluation(result: Evaluation) -> None:
    """Print validation selection, held-out errors, and the final estimate."""
    print(f"Ticker: {result.ticker}")
    print(f"Latest feature date: {result.data_end.date()}")
    print(
        "Chronological rows: "
        f"train={result.train_rows}, validation={result.validation_rows}, test={result.test_rows}"
    )
    print(f"Selected on validation MAE: {result.selected_model}")
    print("Validation metrics (model selection):")
    print(result.validation_metrics.to_string(index=False, formatters={"MAE": "{:.3f}".format, "RMSE": "{:.3f}".format}))
    print("Held-out test metrics (lower is better):")
    print(result.test_metrics.to_string(index=False, formatters={"MAE": "{:.3f}".format, "RMSE": "{:.3f}".format}))
    print(f"{result.forecast_status} (input date: {result.forecast_input_date.date()}):")
    print(f"  {result.forecast_note}")
    print(f"  Validation-selected estimate: {result.forecast_estimate:.3f}")
    print(f"  Persistence estimate: {result.persistence_estimate:.3f}")
