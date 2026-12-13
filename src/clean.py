
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
REPORT_DIR = Path("reports")

PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close"]
REQUIRED_COLUMNS = PRICE_COLUMNS + ["Volume"]


def clean_prices(df: pd.DataFrame, ticker: str) -> tuple[pd.DataFrame, dict]:
    """Clean one ticker's daily OHLCV data and return a quality report."""

    rows_in = len(df)

    # Ensure the index is a datetime index
    df.index = pd.to_datetime(df.index)
    df.index.name = "Date"

    # Stage 1: sort dates and remove duplicate dates
    df = df.sort_index()
    duplicate_count = int(df.index.duplicated(keep="last").sum())
    df = df[~df.index.duplicated(keep="last")].copy()

    # Stage 2: numeric conversion and missing-value handling
    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    price_missing_before = int(df[PRICE_COLUMNS].isna().sum().sum())

    # Fill only short gaps; never use backward fill
    df[PRICE_COLUMNS] = df[PRICE_COLUMNS].ffill(limit=3)

    gaps_filled = price_missing_before - int(
        df[PRICE_COLUMNS].isna().sum().sum()
    )

    # Missing volume is set to zero, as specified in the PRD
    volume_missing = int(df["Volume"].isna().sum())
    df["Volume"] = df["Volume"].fillna(0)

    # Stage 3: validate OHLC relationships
    bad_ohlc = (
        (df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
        | (df["High"] < df[["Open", "Close", "Low"]].max(axis=1))
        | (df["Low"] > df["High"])
    )

    invariant_violations = int(bad_ohlc.sum())

    # Quarantine invalid rows by setting them to missing
    df.loc[bad_ohlc, REQUIRED_COLUMNS] = np.nan

    # Stage 4: flag unusual adjusted-close returns
    log_returns = np.log(df["Adj Close"]).diff()

    rolling_mean = log_returns.rolling(63, min_periods=20).mean()
    rolling_std = log_returns.rolling(63, min_periods=20).std()

    rolling_zscore = (log_returns - rolling_mean) / rolling_std
    df["is_outlier"] = rolling_zscore.abs() > 5

    outliers_flagged = int(df["is_outlier"].sum())

    # Keep outliers for review; do not automatically remove them
    df = df.dropna(subset=["Adj Close"]).copy()

    rows_out = len(df)

    report = {
        "ticker": ticker,
        "rows_in": rows_in,
        "rows_out": rows_out,
        "duplicate_dates_removed": duplicate_count,
        "price_gaps_filled": gaps_filled,
        "missing_volume_filled": volume_missing,
        "ohlc_invariant_violations": invariant_violations,
        "outliers_flagged": outliers_flagged,
    }

    return df, report


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    raw_files = list(RAW_DIR.glob("*.parquet"))

    # Ignore the combined file if individual ticker files exist
    raw_files = [
        file for file in raw_files
        if file.name != "market_data_raw.parquet"
    ]

    if not raw_files:
        print("No individual Parquet files found in data/raw.")
        print("Run src/ingest.py first.")
        return

    reports = []

    for file_path in raw_files:
        ticker = file_path.stem

        try:
            df = pd.read_parquet(file_path)

            missing_columns = [
                col for col in REQUIRED_COLUMNS
                if col not in df.columns
            ]

            if missing_columns:
                print(f"Skipping {ticker}: missing {missing_columns}")
                continue

            cleaned_df, report = clean_prices(df, ticker)

            output_path = PROCESSED_DIR / f"{ticker}_clean.parquet"
            cleaned_df.to_parquet(output_path)

            reports.append(report)

            print(
                f"{ticker}: {report['rows_in']} rows in -> "
                f"{report['rows_out']} rows out"
            )

        except Exception as error:
            print(f"Error processing {ticker}: {error}")

    if reports:
        report_df = pd.DataFrame(reports)
        report_path = REPORT_DIR / "data_quality_report.csv"
        report_df.to_csv(report_path, index=False)

        print("\nCleaning completed.")
        print(f"Quality report saved to: {report_path}")
        print(report_df.to_string(index=False))


if __name__ == "__main__":
    main()
