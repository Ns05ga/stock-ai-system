
import pandas as pd
from pathlib import Path

sentiment = pd.read_parquet(
    "data/processed/sentiment_daily.parquet"
)

tickers = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA",
    "META", "JPM", "JNJ", "XOM", "WMT"
]

results = []

for ticker in tickers:
    feature_path = (
        Path("data/processed") /
        f"{ticker}_features.parquet"
    )

    features = pd.read_parquet(feature_path)
    features.index = pd.to_datetime(
        features.index
    ).normalize()

    ticker_sentiment = sentiment[
        sentiment["ticker"] == ticker
    ].copy()

    ticker_sentiment["session_date"] = pd.to_datetime(
        ticker_sentiment["session_date"]
    ).dt.normalize()

    matched = ticker_sentiment[
        ticker_sentiment["session_date"].isin(features.index)
    ]

    usable_targets = sum(
        date < features.index.max()
        for date in matched["session_date"]
    )

    results.append({
        "ticker": ticker,
        "sentiment_rows": len(ticker_sentiment),
        "matched_feature_dates": len(matched),
        "usable_next_day_targets": usable_targets
    })

report = pd.DataFrame(results)

print("\nSENTIMENT / FEATURE DATE COVERAGE")
print("=" * 65)
print(report.to_string(index=False))

output_path = Path("reports/sentiment_coverage.csv")
report.to_csv(output_path, index=False)

print(f"\nSaved report: {output_path}")
