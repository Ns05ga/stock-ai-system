
"""
Classical Machine Learning Models
AI-Based Stock Market Prediction & Portfolio Optimization System

Models:
1. Linear Regression
2. Ridge Regression
3. Random Forest
4. XGBoost
5. Support Vector Regression

Evaluation:
RMSE, MAE, MAPE, R2, Directional Accuracy

Uses chronological data and validation-based model selection.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yaml
import joblib

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

warnings.filterwarnings("ignore")

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

def load_config():
    with open(ROOT_DIR / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):
    actual = np.asarray(actual).flatten()
    predicted = np.asarray(predicted).flatten()

    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)

    # Avoid division by zero for financial returns
    nonzero = np.abs(actual) > 1e-8

    if nonzero.any():
        mape = np.mean(
            np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])
        ) * 100
    else:
        mape = np.nan

    r2 = r2_score(actual, predicted)

    directional_accuracy = np.mean(
        np.sign(actual) == np.sign(predicted)
    ) * 100

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE": mape,
        "R2": r2,
        "Directional_Accuracy": directional_accuracy,
    }


# ---------------------------------------------------------
# Load sequence data
# ---------------------------------------------------------

def load_ticker_data(ticker_dir):
    X_train = np.load(ticker_dir / "X_train.npy")
    y_train = np.load(ticker_dir / "y_train.npy")

    X_val = np.load(ticker_dir / "X_val.npy")
    y_val = np.load(ticker_dir / "y_val.npy")

    X_test = np.load(ticker_dir / "X_test.npy")
    y_test = np.load(ticker_dir / "y_test.npy")

    y_scaler = joblib.load(ticker_dir / "y_scaler.pkl")

    # Classical ML uses the latest day of each 60-day sequence.
    # Deep learning models will use the full 3D sequences.
    X_train = X_train[:, -1, :]
    X_val = X_val[:, -1, :]
    X_test = X_test[:, -1, :]

    # Convert scaled target returns back to real return values
    y_train = y_scaler.inverse_transform(
        y_train.reshape(-1, 1)
    ).flatten()

    y_val = y_scaler.inverse_transform(
        y_val.reshape(-1, 1)
    ).flatten()

    y_test = y_scaler.inverse_transform(
        y_test.reshape(-1, 1)
    ).flatten()

    return X_train, y_train, X_val, y_val, X_test, y_test


# ---------------------------------------------------------
# Model definitions
# ---------------------------------------------------------

def get_models():
    models = {
        "LinearRegression": LinearRegression(),

        "Ridge": Ridge(),

        "RandomForest": RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ),

        "SVR": SVR(),
    }

    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

    except ImportError:
        print("XGBoost not installed. Skipping XGBoost model.")

    return models


# ---------------------------------------------------------
# Hyperparameter tuning
# ---------------------------------------------------------

def tune_model(name, model, X_train, y_train):
    """
    Tune using TimeSeriesSplit, preserving chronological order.
    """

    param_grids = {
        "LinearRegression": {},

        "Ridge": {
            "alpha": [0.1, 1.0, 10.0, 100.0]
        },

        "RandomForest": {
            "n_estimators": [100, 200],
            "max_depth": [5, 10, None],
            "min_samples_leaf": [2, 5],
        },

        "SVR": {
            "C": [0.1, 1, 10],
            "epsilon": [0.01, 0.1],
            "kernel": ["rbf"],
        },

        "XGBoost": {
            "n_estimators": [100, 200],
            "max_depth": [3, 5],
            "learning_rate": [0.03, 0.1],
            "subsample": [0.8, 1.0],
        },
    }

    grid = param_grids.get(name, {})

    if not grid:
        model.fit(X_train, y_train)
        return model

    cv = TimeSeriesSplit(n_splits=3)

    search = GridSearchCV(
        estimator=model,
        param_grid=grid,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=-1,
        verbose=0,
    )

    search.fit(X_train, y_train)

    print(f"{name} best parameters: {search.best_params_}")

    return search.best_estimator_


# ---------------------------------------------------------
# Train and evaluate models
# ---------------------------------------------------------

def train_ticker(ticker_dir):
    ticker = ticker_dir.name

    print("\n" + "=" * 60)
    print(f"TRAINING CLASSICAL ML MODELS: {ticker}")
    print("=" * 60)

    (
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    ) = load_ticker_data(ticker_dir)

    results = []

    models = get_models()

    best_model = None
    best_model_name = None
    best_val_mae = float("inf")

    # -----------------------------------------------------
    # Train each model and select using validation MAE
    # -----------------------------------------------------

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model = tune_model(
            name,
            model,
            X_train,
            y_train
        )

        # Validation predictions
        val_predictions = model.predict(X_val)

        val_mae = mean_absolute_error(
            y_val,
            val_predictions
        )

        print(f"{name} Validation MAE: {val_mae:.6f}")

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_model = model
            best_model_name = name

        # Test predictions
        test_predictions = model.predict(X_test)

        metrics = calculate_metrics(
            y_test,
            test_predictions
        )

        metrics["Ticker"] = ticker
        metrics["Model"] = name
        metrics["Validation_MAE"] = val_mae

        results.append(metrics)

        # Save model
        model_path = ticker_dir / f"{name}.pkl"

        joblib.dump(model, model_path)

    # -----------------------------------------------------
    # Naive baseline: predict zero daily return
    # -----------------------------------------------------

    baseline_predictions = np.zeros_like(y_test)

    baseline_metrics = calculate_metrics(
        y_test,
        baseline_predictions
    )

    baseline_metrics["Ticker"] = ticker
    baseline_metrics["Model"] = "ZeroReturnBaseline"
    baseline_metrics["Validation_MAE"] = np.nan

    results.append(baseline_metrics)

    # -----------------------------------------------------
    # Save selected model
    # -----------------------------------------------------

    if best_model is not None:

        joblib.dump(
            best_model,
            ticker_dir / "best_ml_model.pkl"
        )

        with open(
            ticker_dir / "best_ml_model_name.txt",
            "w",
            encoding="utf-8"
        ) as f:
            f.write(best_model_name)

        print(f"\nBest model: {best_model_name}")
        print(f"Validation MAE: {best_val_mae:.6f}")

    return results


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    ticker_dirs = [
        path for path in MODELS_DIR.iterdir()
        if path.is_dir()
        and (path / "X_train.npy").exists()
    ]

    if not ticker_dirs:
        print("No sequence data found. Run sequences.py first.")
        return

    all_results = []

    for ticker_dir in sorted(ticker_dirs):

        try:
            results = train_ticker(ticker_dir)
            all_results.extend(results)

        except Exception as error:
            print(f"Error training {ticker_dir.name}: {error}")
            raise

    results_df = pd.DataFrame(all_results)

    output_file = REPORT_DIR / "classical_ml_results.csv"

    results_df.to_csv(
        output_file,
        index=False
    )

    print("\n" + "=" * 60)
    print("CLASSICAL ML MODEL COMPARISON")
    print("=" * 60)

    print(
        results_df[
            [
                "Ticker",
                "Model",
                "RMSE",
                "MAE",
                "R2",
                "Directional_Accuracy",
            ]
        ].to_string(index=False)
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
