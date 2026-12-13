
"""
Manual Gradient Descent vs Ordinary Least Squares (OLS)
AI-Based Stock Market Prediction and Portfolio Optimization System

Implements linear regression from scratch using NumPy gradient descent
and compares it with Scikit-learn LinearRegression.

Uses chronological train/validation/test splits to avoid look-ahead bias.

Outputs:
    reports/gradient_descent_comparison.csv
    reports/gradient_descent_predictions.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

CONFIG_PATH = ROOT_DIR / "config.yaml"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ---------------------------------------------------------
# Load stock data
# ---------------------------------------------------------

def load_stock_data(ticker):
    """
    Loads engineered stock features if available.
    Falls back to cleaned OHLCV data when necessary.
    """

    possible_files = [
        DATA_DIR / f"{ticker}_features.parquet",
        DATA_DIR / f"{ticker}_clean.parquet",
    ]

    file_path = next(
        (path for path in possible_files if path.exists()),
        None,
    )

    if file_path is None:
        raise FileNotFoundError(
            f"No processed data found for {ticker}. "
            "Run ingestion, cleaning, and feature engineering first."
        )

    df = pd.read_parquet(file_path)

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{ticker}: Datetime index is missing.")

    df = df.sort_index()

    return df


# ---------------------------------------------------------
# Prepare regression features
# ---------------------------------------------------------

def prepare_data(df):
    """
    Predict next-day adjusted closing price percentage return.

    Features are based only on information available at time t.
    Target is return at time t+1.
    """

    if "Adj Close" not in df.columns:
        raise ValueError("Adjusted Close column is missing.")

    close = df["Adj Close"].astype(float)

    daily_return = close.pct_change(fill_method=None)

    features = pd.DataFrame(index=df.index)

    # Lagged returns
    features["return_1d"] = daily_return
    features["return_5d"] = close.pct_change(5, fill_method=None)
    features["return_10d"] = close.pct_change(10, fill_method=None)

    # Moving average deviations
    sma_5 = close.rolling(5).mean()
    sma_20 = close.rolling(20).mean()

    features["sma_5_deviation"] = (close / sma_5) - 1
    features["sma_20_deviation"] = (close / sma_20) - 1

    # Rolling volatility
    features["volatility_5d"] = daily_return.rolling(5).std()
    features["volatility_20d"] = daily_return.rolling(20).std()

    # Target: next trading day's return
    target = daily_return.shift(-1)
    target.name = "next_day_return"

    dataset = features.join(target)

    dataset = dataset.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    return dataset


# ---------------------------------------------------------
# Chronological split
# ---------------------------------------------------------

def chronological_split(dataset):
    """
    70% train, 15% validation, 15% test.
    """

    n = len(dataset)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train = dataset.iloc[:train_end]
    validation = dataset.iloc[train_end:validation_end]
    test = dataset.iloc[validation_end:]

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Not enough rows for chronological split.")

    return train, validation, test


# ---------------------------------------------------------
# Manual standardization
# ---------------------------------------------------------

def standardize_features(X_train, X_validation, X_test):
    """
    Standardizes features using training data only.
    """

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0, ddof=0)

    std = std.replace(0, 1)

    X_train_scaled = (X_train - mean) / std
    X_validation_scaled = (X_validation - mean) / std
    X_test_scaled = (X_test - mean) / std

    return (
        X_train_scaled.to_numpy(dtype=float),
        X_validation_scaled.to_numpy(dtype=float),
        X_test_scaled.to_numpy(dtype=float),
    )


# ---------------------------------------------------------
# Manual Gradient Descent
# ---------------------------------------------------------

def gradient_descent(
    X,
    y,
    learning_rate=0.01,
    epochs=5000,
):
    """
    Linear regression trained using batch gradient descent.

    Model:
        prediction = X @ weights + bias

    Loss:
        Mean Squared Error

    Gradient:
        dL/dw = 2 / n * X.T @ error
        dL/db = 2 / n * sum(error)
    """

    n_samples, n_features = X.shape

    weights = np.zeros(n_features, dtype=float)
    bias = 0.0

    loss_history = []

    for epoch in range(epochs):

        predictions = X @ weights + bias

        errors = predictions - y

        loss = np.mean(errors ** 2)

        loss_history.append(loss)

        weight_gradient = (
            2.0 / n_samples
        ) * (X.T @ errors)

        bias_gradient = (
            2.0 / n_samples
        ) * np.sum(errors)

        weights -= learning_rate * weight_gradient
        bias -= learning_rate * bias_gradient

        if not np.isfinite(loss):
            raise FloatingPointError(
                "Gradient Descent diverged. "
                "Try reducing the learning rate."
            )

    return weights, bias, loss_history


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

def evaluate_model(y_true, y_pred, model_name, ticker, split_name):
    """

    Calculates regression evaluation metrics.
    """

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)

    return {
        "Ticker": ticker,
        "Model": model_name,
        "Split": split_name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
    }


# ---------------------------------------------------------
# Run experiment for ticker
# ---------------------------------------------------------

def run_experiment(ticker):

    print(f"\nProcessing {ticker}")

    df = load_stock_data(ticker)

    dataset = prepare_data(df)

    train, validation, test = chronological_split(dataset)

    feature_columns = [
        column
        for column in dataset.columns
        if column != "next_day_return"
    ]

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]
    X_test = test[feature_columns]

    y_train = train["next_day_return"].to_numpy(dtype=float)
    y_validation = validation["next_day_return"].to_numpy(dtype=float)
    y_test = test["next_day_return"].to_numpy(dtype=float)

    (
        X_train_scaled,
        X_validation_scaled,
        X_test_scaled,
    ) = standardize_features(
        X_train,
        X_validation,
        X_test,
    )

    # -----------------------------------------------------
    # Manual Gradient Descent
    # -----------------------------------------------------

    weights, bias, loss_history = gradient_descent(
        X_train_scaled,
        y_train,
        learning_rate=0.01,
        epochs=5000,
    )

    validation_predictions_gd = (
        X_validation_scaled @ weights + bias
    )

    test_predictions_gd = (
        X_test_scaled @ weights + bias
    )

    # -----------------------------------------------------
    # OLS
    # -----------------------------------------------------

    ols = LinearRegression()

    ols.fit(
        X_train_scaled,
        y_train,
    )

    validation_predictions_ols = ols.predict(
        X_validation_scaled
    )

    test_predictions_ols = ols.predict(
        X_test_scaled
    )

    # -----------------------------------------------------
    # Validation and test results
    # -----------------------------------------------------

    results = []

    results.append(
        evaluate_model(
            y_validation,
            validation_predictions_gd,
            "Manual Gradient Descent",
            ticker,
            "Validation",
        )
    )

    results.append(
        evaluate_model(
            y_validation,
            validation_predictions_ols,
            "Scikit-learn OLS",
            ticker,
            "Validation",
        )
    )

    results.append(
        evaluate_model(
            y_test,
            test_predictions_gd,
            "Manual Gradient Descent",
            ticker,
            "Test",
        )
    )

    results.append(
        evaluate_model(
            y_test,
            test_predictions_ols,
            "Scikit-learn OLS",
            ticker,
            "Test",
        )
    )

    print("\nTest Results:")

    for result in results[-2:]:

        print(
            f"{result['Model']} | "
            f"RMSE={result['RMSE']:.6f} | "
            f"MAE={result['MAE']:.6f} | "
            f"R2={result['R2']:.6f}"
        )

    # -----------------------------------------------------
    # Prediction records
    # -----------------------------------------------------

    prediction_df = pd.DataFrame(
        {
            "Date": test.index,
            "Ticker": ticker,
            "Actual_Return": y_test,
            "Gradient_Descent_Prediction": test_predictions_gd,
            "OLS_Prediction": test_predictions_ols,
        }
    )

    loss_df = pd.DataFrame(
        {
            "Epoch": np.arange(1, len(loss_history) + 1),
            "Training_MSE": loss_history,
        }
    )

    loss_df.to_csv(
        REPORT_DIR / f"{ticker}_gradient_descent_loss.csv",
        index=False,
    )

    return results, prediction_df


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    config = load_config()

    tickers = config["data"]["tickers"]

    all_results = []
    all_predictions = []

    print("=" * 65)
    print("MANUAL GRADIENT DESCENT VS OLS")
    print("=" * 65)

    for ticker in tickers:

        try:

            results, predictions = run_experiment(ticker)

            all_results.extend(results)

            all_predictions.append(predictions)

        except Exception as error:

            print(f"[ERROR] {ticker}: {error}")

    if not all_results:

        raise RuntimeError(
            "No tickers were processed successfully."
        )

    results_df = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    results_df.to_csv(
        REPORT_DIR / "gradient_descent_comparison.csv",
        index=False,
    )

    predictions_df.to_csv(
        REPORT_DIR / "gradient_descent_predictions.csv",
        index=False,
    )

    print("\nResults saved:")
    print("reports/gradient_descent_comparison.csv")
    print("reports/gradient_descent_predictions.csv")

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
