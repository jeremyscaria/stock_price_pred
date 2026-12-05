"""Shared data preparation, model fitting, and evaluation code."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent
TICKERS = ("GOOGL", "IBM", "JNJ", "KO", "NFLX", "NIO", "NKE")
TARGET = "Close_forcast"
PERSISTENCE = "Persistence baseline"
LSTM_NAME = "PyTorch LSTM"
LOOKBACK = 10
MAX_EPOCHS = 40
PATIENCE = 6

# All features are calculated from Close(t) on or before the input date.
FEATURES = (
    "close",
    "return_1d",
    "return_5d",
    "return_20d",
    "close_to_ma5",
    "close_to_ma20",
    "volatility_5d",
    "volatility_20d",
)

torch.set_num_threads(1)


@dataclass
class Evaluation:
    ticker: str
    csv_rows: int
    usable_rows: int
    train_rows: int
    validation_rows: int
    test_rows: int
    train_dates: tuple[str, str]
    validation_dates: tuple[str, str]
    test_dates: tuple[str, str]
    data_end: pd.Timestamp
    selected_model: str
    lstm_epochs: int
    validation_metrics: pd.DataFrame
    test_metrics: pd.DataFrame
    predictions: pd.DataFrame
    forecast_input_date: pd.Timestamp
    forecast_status: str
    forecast_note: str
    forecast_estimate: float
    persistence_estimate: float


class PriceLSTM(nn.Module):
    """A small, single-layer CPU LSTM for short feature sequences."""

    def __init__(self, feature_count: int, hidden_size: int = 12) -> None:
        super().__init__()
        self.recurrent = nn.LSTM(feature_count, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        values, _ = self.recurrent(sequence)
        return self.output(values[:, -1, :])


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create a few past-only features and the following dated close target."""
    required = ["Date", "Close(t)", TARGET]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Data is missing required columns: {', '.join(missing)}")

    ordered = data[required].copy()
    ordered["Date"] = pd.to_datetime(ordered["Date"], errors="coerce")
    ordered["Close(t)"] = pd.to_numeric(ordered["Close(t)"], errors="coerce")
    ordered[TARGET] = pd.to_numeric(ordered[TARGET], errors="coerce")
    ordered = ordered.sort_values("Date").reset_index(drop=True)

    close = ordered["Close(t)"]
    daily_return = close.pct_change(fill_method=None)
    prepared = pd.DataFrame(
        {
            "Date": ordered["Date"],
            "Target date": ordered["Date"].shift(-1),
            "Close(t)": close,
            TARGET: ordered[TARGET],
            "close": close,
            "return_1d": daily_return,
            "return_5d": close.pct_change(5, fill_method=None),
            "return_20d": close.pct_change(20, fill_method=None),
            "close_to_ma5": close / close.rolling(5, min_periods=5).mean() - 1.0,
            "close_to_ma20": close / close.rolling(20, min_periods=20).mean() - 1.0,
            "volatility_5d": daily_return.rolling(5, min_periods=5).std(),
            "volatility_20d": daily_return.rolling(20, min_periods=20).std(),
        }
    )
    return prepared


def load_ticker_data(
    ticker: str,
) -> tuple[int, pd.DataFrame, pd.DataFrame]:
    """Load a ticker and return raw row count, dated labels, and latest features."""
    ticker = ticker.upper()
    if ticker not in TICKERS:
        raise ValueError(f"Ticker must be one of: {', '.join(TICKERS)}")

    path = ROOT / f"{ticker}.csv"
    raw = pd.read_csv(path)
    if "Date" not in raw or "Close(t)" not in raw or TARGET not in raw:
        raise ValueError(f"{path.name} must contain Date, Close(t), and {TARGET}")

    dates = pd.to_datetime(raw["Date"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{path.name} has invalid or duplicate dates")

    ordered = raw.assign(Date=dates).sort_values("Date").reset_index(drop=True)
    close = pd.to_numeric(ordered["Close(t)"], errors="coerce")
    target = pd.to_numeric(ordered[TARGET], errors="coerce")
    expected_next_close = close.shift(-1)
    dated_labels = expected_next_close.notna()
    if target[dated_labels].isna().any() or not np.allclose(
        target[dated_labels].to_numpy(),
        expected_next_close[dated_labels].to_numpy(),
        rtol=1e-8,
        atol=1e-8,
    ):
        raise ValueError(f"{path.name} target does not match the next dated row's close")

    prepared = prepare_features(ordered)
    feature_rows = prepared.dropna(subset=["Date", *FEATURES]).reset_index(drop=True)
    usable = feature_rows.dropna(subset=[TARGET, "Target date"]).reset_index(drop=True)
    if len(usable) < 40:
        raise ValueError("At least 40 usable rows are required for chronological evaluation")
    latest = feature_rows.iloc[[-1]].reset_index(drop=True)
    return len(raw), usable, latest


def model_factories() -> dict[str, Any]:
    """Return fixed, compact model configurations for comparison."""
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


def _sequence_batch(
    scaled_features: np.ndarray,
    scaled_targets: np.ndarray,
    start: int,
    end: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    first = max(start, LOOKBACK - 1)
    sequences = [scaled_features[index - LOOKBACK + 1 : index + 1] for index in range(first, end)]
    labels = [scaled_targets[index] for index in range(first, end)]
    return (
        torch.tensor(np.asarray(sequences), dtype=torch.float32, device="cpu"),
        torch.tensor(np.asarray(labels).reshape(-1, 1), dtype=torch.float32, device="cpu"),
    )


def _new_lstm(feature_count: int) -> PriceLSTM:
    torch.manual_seed(42)
    return PriceLSTM(feature_count)


def _fit_lstm_for_validation(
    features: pd.DataFrame,
    targets: pd.Series,
    train_end: int,
    validation_end: int,
) -> tuple[np.ndarray, int]:
    """Fit scaling on training only and stop at the best validation MAE."""
    x_scaler = StandardScaler().fit(features.iloc[:train_end])
    y_scaler = StandardScaler().fit(targets.iloc[:train_end].to_numpy().reshape(-1, 1))
    scaled_x = x_scaler.transform(features)
    scaled_y = y_scaler.transform(targets.to_numpy().reshape(-1, 1)).ravel()
    x_train, y_train = _sequence_batch(scaled_x, scaled_y, 0, train_end)
    x_validation, _ = _sequence_batch(scaled_x, scaled_y, train_end, validation_end)
    if len(x_train) == 0 or len(x_validation) == 0:
        raise ValueError("Not enough rows to form LSTM training and validation sequences")

    model = _new_lstm(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.MSELoss()
    best_state = None
    best_epoch = 1
    best_mae = float("inf")
    stale_epochs = 0
    validation_actual = targets.iloc[train_end:validation_end].to_numpy()

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_function(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_scaled = model(x_validation).cpu().numpy()
        validation_prediction = y_scaler.inverse_transform(validation_scaled).ravel()
        validation_mae = mean_absolute_error(validation_actual, validation_prediction)
        if validation_mae < best_mae:
            best_mae = float(validation_mae)
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("LSTM did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_scaled = model(x_validation).cpu().numpy()
    return y_scaler.inverse_transform(validation_scaled).ravel(), best_epoch


def _fit_lstm_fixed_epochs(
    features: pd.DataFrame,
    targets: pd.Series,
    fit_end: int,
    epochs: int,
) -> tuple[PriceLSTM, StandardScaler, StandardScaler, np.ndarray]:
    """Fit a fresh LSTM and scalers using only rows before fit_end."""
    x_scaler = StandardScaler().fit(features.iloc[:fit_end])
    y_scaler = StandardScaler().fit(targets.iloc[:fit_end].to_numpy().reshape(-1, 1))
    scaled_x = x_scaler.transform(features)
    scaled_y = y_scaler.transform(targets.to_numpy().reshape(-1, 1)).ravel()
    x_train, y_train = _sequence_batch(scaled_x, scaled_y, 0, fit_end)
    model = _new_lstm(features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_function = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = loss_function(model(x_train), y_train)
        loss.backward()
        optimizer.step()
    model.eval()
    return model, x_scaler, y_scaler, scaled_x


def _lstm_predict(
    model: PriceLSTM,
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    feature_values: np.ndarray,
) -> np.ndarray:
    if len(feature_values) < LOOKBACK:
        raise ValueError(f"LSTM needs at least {LOOKBACK} feature rows")
    scaled = x_scaler.transform(feature_values)
    sequence = torch.tensor(scaled[-LOOKBACK:][None, :, :], dtype=torch.float32, device="cpu")
    with torch.no_grad():
        prediction = model(sequence).cpu().numpy()
    return y_scaler.inverse_transform(prediction).ravel()


def _error_row(name: str, actual: pd.Series, predicted: np.ndarray) -> dict[str, float | str]:
    return {
        "Model": name,
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def _target_range(rows: pd.DataFrame) -> tuple[str, str]:
    return (
        pd.Timestamp(rows["Target date"].iloc[0]).date().isoformat(),
        pd.Timestamp(rows["Target date"].iloc[-1]).date().isoformat(),
    )


def evaluate_ticker(ticker: str) -> Evaluation:
    """Select using validation, then compare all models on the same test dates."""
    csv_rows, labeled, latest = load_ticker_data(ticker)
    train_end = int(len(labeled) * 0.60)
    validation_end = int(len(labeled) * 0.80)
    if train_end < LOOKBACK + 5 or validation_end <= train_end or validation_end >= len(labeled):
        raise ValueError("Not enough usable rows for chronological train/validation/test splits")

    train = labeled.iloc[:train_end]
    validation = labeled.iloc[train_end:validation_end]
    development = labeled.iloc[:validation_end]
    test = labeled.iloc[validation_end:]
    x = labeled[list(FEATURES)]
    y = labeled[TARGET]

    factories = model_factories()
    validation_rows = [
        _error_row(PERSISTENCE, validation[TARGET], validation["Close(t)"].to_numpy())
    ]
    for name, factory in factories.items():
        model = factory()
        model.fit(train[list(FEATURES)], train[TARGET])
        validation_prediction = model.predict(validation[list(FEATURES)])
        validation_rows.append(_error_row(name, validation[TARGET], validation_prediction))

    validation_lstm_prediction, lstm_epochs = _fit_lstm_for_validation(
        x, y, train_end, validation_end
    )
    validation_rows.append(
        _error_row(LSTM_NAME, validation[TARGET], validation_lstm_prediction)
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

    x_all = labeled[list(FEATURES)]
    y_all = labeled[TARGET]
    lstm_model, x_scaler, y_scaler, scaled_x = _fit_lstm_fixed_epochs(
        x_all, y_all, validation_end, lstm_epochs
    )
    test_sequences, _ = _sequence_batch(
        scaled_x,
        y_scaler.transform(y_all.to_numpy().reshape(-1, 1)).ravel(),
        validation_end,
        len(labeled),
    )
    with torch.no_grad():
        test_scaled_prediction = lstm_model(test_sequences).cpu().numpy()
    lstm_test_prediction = y_scaler.inverse_transform(test_scaled_prediction).ravel()
    predictions[LSTM_NAME] = lstm_test_prediction
    test_rows.append(_error_row(LSTM_NAME, test[TARGET], lstm_test_prediction))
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
    elif selected_model == LSTM_NAME:
        final_features = pd.concat([x_all, latest[list(FEATURES)]], ignore_index=True)
        final_targets = pd.concat([y_all, pd.Series([np.nan])], ignore_index=True)
        final_model, final_x_scaler, final_y_scaler, _ = _fit_lstm_fixed_epochs(
            final_features, final_targets, len(labeled), lstm_epochs
        )
        forecast_estimate = float(
            _lstm_predict(
                final_model,
                final_x_scaler,
                final_y_scaler,
                final_features.to_numpy(),
            )[0]
        )
    else:
        final_model = factories[selected_model]()
        final_model.fit(x_all, y_all)
        forecast_estimate = float(final_model.predict(latest[list(FEATURES)])[0])

    return Evaluation(
        ticker=ticker.upper(),
        csv_rows=csv_rows,
        usable_rows=len(labeled),
        train_rows=len(train),
        validation_rows=len(validation),
        test_rows=len(test),
        train_dates=_target_range(train),
        validation_dates=_target_range(validation),
        test_dates=_target_range(test),
        data_end=latest_date,
        selected_model=selected_model,
        lstm_epochs=lstm_epochs,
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
    """Plot actual next closes and every model on the shared test dates."""
    figure, axis = plt.subplots(figsize=(11, 5))
    axis.plot(result.predictions["Date"], result.predictions["Actual next close"], label="Actual next close")
    for name in (
        "Linear regression",
        "Random forest",
        "XGBoost",
        LSTM_NAME,
        PERSISTENCE,
    ):
        axis.plot(result.predictions["Date"], result.predictions[name], label=name)
    axis.set_title(f"{result.ticker}: historical chronological test window")
    axis.set_xlabel("Target date")
    axis.set_ylabel("Close price")
    axis.legend()
    figure.autofmt_xdate()
    figure.tight_layout()
    return figure


def print_evaluation(result: Evaluation) -> None:
    """Print data coverage, splits, validation selection, and test metrics."""
    print(f"Ticker: {result.ticker}")
    print(f"CSV rows: {result.csv_rows}")
    print(f"Usable modeling rows: {result.usable_rows}")
    print(f"Train: {result.train_rows} rows; target dates {result.train_dates[0]} to {result.train_dates[1]}")
    print(
        f"Validation: {result.validation_rows} rows; target dates "
        f"{result.validation_dates[0]} to {result.validation_dates[1]}"
    )
    print(f"Test: {result.test_rows} rows; target dates {result.test_dates[0]} to {result.test_dates[1]}")
    print(f"Latest feature date: {result.data_end.date()}")
    print(f"Selected on validation MAE: {result.selected_model}")
    print(f"LSTM validation-selected epochs: {result.lstm_epochs}")
    formatters = {name: "{:.3f}".format for name in ("MAE", "RMSE", "R2")}
    print("Validation metrics (model selection):")
    print(result.validation_metrics.to_string(index=False, formatters=formatters))
    print("Historical held-out test metrics (lower MAE/RMSE is better):")
    print(result.test_metrics.to_string(index=False, formatters=formatters))
    print(f"{result.forecast_status} (input date: {result.forecast_input_date.date()}):")
    print(f"  {result.forecast_note}")
    print(f"  Validation-selected estimate: {result.forecast_estimate:.3f}")
    print(f"  Persistence estimate: {result.persistence_estimate:.3f}")
