
"""
Stock Recommendation and Rebalancing Engine
AI-Based Stock Market Prediction & Portfolio Optimization System

Features:
- Trained classical ML forecast per ticker
- Latest engineered features and saved scaler
- Historical FinBERT sentiment without look-ahead
- Historical annualized volatility risk score
- Optimized portfolio target weights
- Optional real current holdings
- 5% portfolio drift rebalancing threshold
- Benchmark excluded from individual stock recommendations

Output:
reports/stock_recommendations.csv
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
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
# Portfolio target weights
# ---------------------------------------------------------

def load_portfolio_weights():
    path = REPORT_DIR / "optimal_portfolio_weights.csv"

    if not path.exists():
        raise FileNotFoundError(
            "optimal_portfolio_weights.csv not found. "
            "Run src/portfolio.py first."
        )

    df = pd.read_csv(path)

    if df.shape[1] < 2:
        raise ValueError("Portfolio weights file has invalid columns.")

    ticker_col = df.columns[0]
    weight_col = df.columns[1]

    df[ticker_col] = df[ticker_col].astype(str).str.upper()
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")

    df = df.dropna(subset=[ticker_col, weight_col])

    weights = dict(zip(df[ticker_col], df[weight_col]))

    return {
        ticker: float(weight)
        for ticker, weight in weights.items()
        if np.isfinite(weight)
    }


# ---------------------------------------------------------
# Sentiment
# ---------------------------------------------------------

def load_sentiment(forecasts):
    path = DATA_DIR / "sentiment_daily.parquet"

    if not path.exists():
        warnings.warn(
            "Sentiment data unavailable. "
            "Neutral sentiment will be used."
        )
        return {}

    df = pd.read_parquet(path)

    required = {"ticker", "session_date", "finbert_sentiment"}

    if not required.issubset(df.columns):
        warnings.warn(
            f"Sentiment data missing columns: "
            f"{required - set(df.columns)}"
        )
        return {}

    df["ticker"] = df["ticker"].astype(str).str.upper()
    df["session_date"] = pd.to_datetime(
        df["session_date"], errors="coerce"
    )
    df["finbert_sentiment"] = pd.to_numeric(
        df["finbert_sentiment"], errors="coerce"
    )

    df = df.dropna(subset=["ticker", "session_date", "finbert_sentiment"])

    result = {}

    for ticker, forecast_data in forecasts.items():
        forecast_date = pd.to_datetime(
            forecast_data["Forecast_Date"], errors="coerce"
        )

        ticker_df = df[df["ticker"] == ticker].copy()

        if pd.notna(forecast_date):
            ticker_df = ticker_df[
                ticker_df["session_date"] <= forecast_date
            ]

        if ticker_df.empty:
            result[ticker] = 0.50
            continue

        latest = ticker_df.sort_values("session_date").iloc[-1]

        # FinBERT sentiment is expected to be in [-1, 1].
        sentiment = float(latest["finbert_sentiment"])

        result[ticker] = float(
            np.clip((sentiment + 1.0) / 2.0, 0.0, 1.0)
        )

    return result


# ---------------------------------------------------------
# Forecasts from saved trained models
# ---------------------------------------------------------

def load_forecasts():
    forecasts = {}

    ticker_dirs = [
        path for path in MODELS_DIR.iterdir()
        if path.is_dir()
        and (path / "best_ml_model.pkl").exists()
        and (path / "x_scaler.pkl").exists()
        and (path / "feature_names.csv").exists()
    ]

    for ticker_dir in sorted(ticker_dirs):
        ticker = ticker_dir.name.upper()

        try:
            model = joblib.load(ticker_dir / "best_ml_model.pkl")
            scaler = joblib.load(ticker_dir / "x_scaler.pkl")

            feature_names = pd.read_csv(
                ticker_dir / "feature_names.csv"
            )["feature_name"].astype(str).tolist()

            feature_file = DATA_DIR / f"{ticker}_features.parquet"

            if not feature_file.exists():
                warnings.warn(f"{ticker}: feature file missing.")
                continue

            df = pd.read_parquet(feature_file)

            if df.empty:
                continue

            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df = df.sort_values("date").reset_index(drop=True)
                dates = df["date"]
            elif isinstance(df.index, pd.DatetimeIndex):
                df = df.sort_index()
                dates = pd.Series(df.index, index=df.index)
            else:
                dates = pd.Series(pd.NaT, index=df.index)

            missing = [col for col in feature_names if col not in df.columns]

            if missing:
                warnings.warn(
                    f"{ticker}: trained features missing: {missing[:5]}"
                )
                continue

            X = df[feature_names].apply(pd.to_numeric, errors="coerce")
            X = X.replace([np.inf, -np.inf], np.nan)

            valid = X.notna().all(axis=1)
            X = X.loc[valid]

            if X.empty:
                warnings.warn(f"{ticker}: no valid feature rows.")
                continue

            latest_index = X.index[-1]
            latest_features = X.iloc[-1].to_numpy(dtype=np.float64).reshape(1, -1)

            latest_scaled = scaler.transform(latest_features)
            prediction = float(model.predict(latest_scaled)[0])

            if not np.isfinite(prediction):
                continue

            if "date" in df.columns:
                forecast_date = pd.to_datetime(
                    df.loc[latest_index, "date"], errors="coerce"
                )
            elif isinstance(df.index, pd.DatetimeIndex):
                forecast_date = pd.to_datetime(latest_index, errors="coerce")
            else:
                forecast_date = pd.NaT

            forecasts[ticker] = {
                "Forecast_Return": prediction,
                "Forecast_Date": forecast_date,
            }

            print(
                f"{ticker}: Forecast daily return = {prediction:.6%}"
            )

        except Exception as error:
            warnings.warn(f"Forecast failed for {ticker}: {error}")

    if not forecasts:
        raise RuntimeError(
            "No ML forecasts generated. Check models/<TICKER>/ "
            "and data/processed/."
        )

    return forecasts


# ---------------------------------------------------------
# Historical volatility risk score
# ---------------------------------------------------------

def load_risk_scores():
    risk_scores = {}

    # Correct path and file format produced by portfolio.py.
    returns_path = DATA_DIR / "portfolio_daily_returns.csv"

    if not returns_path.exists():
        warnings.warn(
            f"Historical portfolio returns not found: {returns_path}. "
            "Risk scores will be unavailable."
        )
        return risk_scores

    try:
        df = pd.read_csv(returns_path, index_col=0, parse_dates=True)
    except Exception as error:
        warnings.warn(f"Could not read daily returns CSV: {error}")
        return risk_scores

    if df.empty:
        warnings.warn("Historical daily returns file is empty.")
        return risk_scores

    df.columns = [str(col).upper() for col in df.columns]

    for ticker in df.columns:
        returns = pd.to_numeric(df[ticker], errors="coerce")
        returns = returns.replace([np.inf, -np.inf], np.nan).dropna()

        # Require enough observations for a meaningful volatility estimate.
        if len(returns) < 63:
            continue

        recent_returns = returns.tail(63)

        annualized_volatility = float(
            recent_returns.std(ddof=1) * np.sqrt(252)
        )

        if not np.isfinite(annualized_volatility):
            continue

        # Risk score:
        # 10% annual volatility -> 0
        # 50% annual volatility -> 1
        risk_score = np.clip(
            (annualized_volatility - 0.10) / 0.40,
            0.0,
            1.0,
        )

        risk_scores[ticker] = float(risk_score)

    return risk_scores


# ---------------------------------------------------------
# Current portfolio holdings
# ---------------------------------------------------------

def load_current_weights():
    path = REPORT_DIR / "current_portfolio_weights.csv"

    if not path.exists():
        warnings.warn(
            "Actual holdings file not found. "
            "Current weights and rebalance status will be unavailable."
        )
        return {}

    df = pd.read_csv(path)

    if df.empty:
        warnings.warn(
            "Current holdings file is empty. "
            "Enter actual holdings to calculate portfolio drift."
        )
        return {}

    ticker_col = next(
        (
            col for col in df.columns
            if col.lower() in ["ticker", "symbol"]
        ),
        df.columns[0],
    )

    weight_col = next(
        (
            col for col in df.columns
            if col.lower() in [
                "current_weight",
                "weight",
                "portfolio_weight",
            ]
        ),
        None,
    )

    if weight_col is None:
        raise ValueError(
            "Current holdings CSV must contain a weight column."
        )

    df[ticker_col] = df[ticker_col].astype(str).str.upper()
    df[weight_col] = pd.to_numeric(df[weight_col], errors="coerce")
    df = df.dropna(subset=[ticker_col, weight_col])

    weights = dict(zip(df[ticker_col], df[weight_col]))

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Current portfolio weights cannot be negative.")

    total = sum(weights.values())

    if total > 0:
        weights = {
            ticker: weight / total
            for ticker, weight in weights.items()
        }

    return weights


# ---------------------------------------------------------
# Forecast score
# ---------------------------------------------------------

def forecast_to_score(forecast_return):
    score = 0.5 + 0.5 * np.tanh(forecast_return * 50)
    return float(np.clip(score, 0.0, 1.0))


# ---------------------------------------------------------
# Recommendation engine
# ---------------------------------------------------------

def generate_recommendations():
    config = load_config()

    portfolio_weights = load_portfolio_weights()
    forecasts = load_forecasts()
    sentiments = load_sentiment(forecasts)
    risks = load_risk_scores()
    current_weights = load_current_weights()

    benchmark = str(config.get("data", {}).get("benchmark", "SPY")).upper()

    rec_config = config.get("recommendation", {})

    forecast_weight = float(rec_config.get("forecast_weight", 0.50))
    sentiment_weight = float(rec_config.get("sentiment_weight", 0.30))
    risk_weight = float(rec_config.get("risk_weight", 0.20))

    total_weight = forecast_weight + sentiment_weight + risk_weight

    if total_weight <= 0:
        raise ValueError("Recommendation weights must sum to a positive value.")

    forecast_weight /= total_weight
    sentiment_weight /= total_weight
    risk_weight /= total_weight

    rebalance_band = float(rec_config.get("rebalance_band", 0.05))

    if not 0 <= rebalance_band <= 1:
        raise ValueError("rebalance_band must be between 0 and 1.")

    results = []

    for ticker, forecast_data in forecasts.items():

        # SPY is the benchmark, not an individual stock recommendation.
        if ticker == benchmark:
            continue

        forecast_return = forecast_data["Forecast_Return"]
        forecast_date = forecast_data["Forecast_Date"]

        forecast_score = forecast_to_score(forecast_return)

        sentiment_score = sentiments.get(ticker, 0.50)
        risk_score = risks.get(ticker, np.nan)

        # Missing risk data is neutral, but clearly marked in the output.
        if pd.notna(risk_score):
            risk_adjusted_score = 1.0 - risk_score
        else:
            risk_adjusted_score = 0.50

        final_score = (
            forecast_score * forecast_weight
            + sentiment_score * sentiment_weight
            + risk_adjusted_score * risk_weight
        )

        if final_score >= 0.65:
            recommendation = "BUY"
        elif final_score <= 0.35:
            recommendation = "SELL"
        else:
            recommendation = "HOLD"

        target_weight = portfolio_weights.get(ticker, 0.0)
        current_weight = current_weights.get(ticker, np.nan)

        if pd.notna(current_weight):
            weight_drift = abs(target_weight - current_weight)
            rebalance_required = weight_drift >= rebalance_band
        else:
            weight_drift = np.nan
            rebalance_required = np.nan

        results.append({
            "Ticker": ticker,
            "Forecast_Date": forecast_date,
            "Forecast_Return": forecast_return,
            "Forecast_Score": forecast_score,
            "Sentiment_Score": sentiment_score,
            "Risk_Score": risk_score,
            "Final_Score": final_score,
            "Recommendation": recommendation,
            "Target_Weight": target_weight,
            "Current_Weight": current_weight,
            "Weight_Drift": weight_drift,
            "Rebalance_Required": rebalance_required,
        })

    if not results:
        raise RuntimeError(
            "No stock recommendations generated after benchmark exclusion."
        )

    results_df = pd.DataFrame(results).sort_values(
        "Final_Score", ascending=False
    )

    output_path = REPORT_DIR / "stock_recommendations.csv"
    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("STOCK RECOMMENDATIONS")
    print("=" * 65)

    print(
        results_df[
            [
                "Ticker",
                "Forecast_Return",
                "Sentiment_Score",
                "Risk_Score",
                "Final_Score",
                "Recommendation",
            ]
        ].to_string(index=False)
    )

    print(f"\nRecommendations saved to: {output_path}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    generate_recommendations()


if __name__ == "__main__":
    main()
