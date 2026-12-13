
"""
Sentiment Impact Experiment
Baseline technical features vs technical + financial sentiment.

Uses matched sentiment dates only, chronological splits,
and reports sample sufficiency before interpreting metrics.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "JPM", "JNJ", "XOM", "WMT"
]

SENTIMENT_FEATURES = [
    "finbert_sentiment",
    "vader_sentiment",
    "article_count",
    "positive_ratio",
    "negative_ratio",
    "neutral_ratio",
    "finbert_sentiment_3d_momentum",
    "news_volume_spike",
]

MIN_TOTAL_ROWS = 100
MIN_TEST_ROWS = 20


def load_matched_data(ticker):
    feature_path = DATA_DIR / f"{ticker}_features.parquet"

    if not feature_path.exists():
        raise FileNotFoundError(feature_path)

    features = pd.read_parquet(feature_path)
    features.index = pd.to_datetime(features.index).normalize()

    sentiment_path = DATA_DIR / "sentiment_daily.parquet"
    sentiment = pd.read_parquet(sentiment_path)

    sentiment = sentiment[
        sentiment["ticker"] == ticker
    ].copy()

    sentiment["session_date"] = pd.to_datetime(
        sentiment["session_date"]
    ).dt.normalize()

    sentiment = sentiment.set_index("session_date")

    available_sentiment = [
        col for col in SENTIMENT_FEATURES
        if col in sentiment.columns
    ]

    if not available_sentiment:
        raise ValueError("No sentiment columns available")

    merged = features.join(
        sentiment[available_sentiment],
        how="inner"
    )

    # Target: next trading day's adjusted-close return.
    merged["target_next_return"] = (
        merged["Adj Close"].pct_change().shift(-1)
    )

    # Only real matched sentiment rows and valid targets.
    merged = merged.dropna(
        subset=available_sentiment + ["target_next_return"]
    )

    return merged, available_sentiment


def evaluate_model(X_train, y_train, X_test, y_test):
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = Ridge(alpha=1.0)

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    return {
        "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
        "MAE": mean_absolute_error(y_test, predictions),
        "R2": r2_score(y_test, predictions),
    }


def run_ticker(ticker):
    print(f"\nProcessing {ticker}")

    data, sentiment_cols = load_matched_data(ticker)

    # Keep numeric technical features only.
    technical_cols = [
        col for col in data.columns
        if col not in sentiment_cols
        and col not in ["Ticker", "target_next_return"]
        and pd.api.types.is_numeric_dtype(data[col])
    ]

    # Exclude price/volume levels and outlier flags.
    technical_cols = [
        col for col in technical_cols
        if col not in ["Open", "High", "Low", "Close",
                       "Adj Close", "Volume", "is_outlier"]
    ]

    data = data.replace([np.inf, -np.inf], np.nan)

    data = data.dropna(
        subset=technical_cols + sentiment_cols + ["target_next_return"]
    )

    n = len(data)

    if n < MIN_TOTAL_ROWS:
        print(
            f"INSUFFICIENT DATA: only {n} matched observations; "
            f"minimum required is {MIN_TOTAL_ROWS}."
        )

        return {
            "ticker": ticker,
            "matched_rows": n,
            "train_rows": 0,
            "test_rows": 0,
            "status": "INSUFFICIENT_DATA",
        }

    train_end = int(n * 0.70)
    test_start = int(n * 0.85)

    train = data.iloc[:train_end]
    test = data.iloc[test_start:]

    if len(test) < MIN_TEST_ROWS:
        print(
            f"INSUFFICIENT TEST DATA: only {len(test)} rows; "
            f"minimum required is {MIN_TEST_ROWS}."
        )

        return {
            "ticker": ticker,
            "matched_rows": n,
            "train_rows": len(train),
            "test_rows": len(test),
            "status": "INSUFFICIENT_TEST_DATA",
        }

    X_train_base = train[technical_cols]
    X_test_base = test[technical_cols]

    X_train_sent = train[technical_cols + sentiment_cols]
    X_test_sent = test[technical_cols + sentiment_cols]

    y_train = train["target_next_return"]
    y_test = test["target_next_return"]

    baseline = evaluate_model(
        X_train_base, y_train, X_test_base, y_test
    )

    enhanced = evaluate_model(
        X_train_sent, y_train, X_test_sent, y_test
    )

    print("Baseline:", baseline)
    print("With sentiment:", enhanced)

    return {
        "ticker": ticker,
        "matched_rows": n,
        "train_rows": len(train),
        "test_rows": len(test),
        "baseline_RMSE": baseline["RMSE"],
        "sentiment_RMSE": enhanced["RMSE"],
        "baseline_MAE": baseline["MAE"],
        "sentiment_MAE": enhanced["MAE"],
        "baseline_R2": baseline["R2"],
        "sentiment_R2": enhanced["R2"],
        "status": "EXPERIMENTAL",
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for ticker in TICKERS:
        try:
            results.append(run_ticker(ticker))
        except Exception as exc:
            print(f"ERROR processing {ticker}: {exc}")

            results.append({
                "ticker": ticker,
                "status": "ERROR",
                "error": str(exc),
            })

    report = pd.DataFrame(results)

    output_path = REPORT_DIR / "sentiment_impact_results.csv"

    report.to_csv(output_path, index=False)

    print("\n" + "=" * 65)
    print("SENTIMENT IMPACT EXPERIMENT SUMMARY")
    print("=" * 65)

    print(report.to_string(index=False))

    print(f"\nSaved: {output_path}")
    print("\nNote: Very small matched samples are not reliable evidence.")


if __name__ == "__main__":
    main()
