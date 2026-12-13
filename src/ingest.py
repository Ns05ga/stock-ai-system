
from pathlib import Path
from datetime import date

import yaml
import yfinance as yf
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT_DIR / "config.yaml"
RAW_DIR = ROOT_DIR / "data" / "raw"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def download_stock_data(ticker, start_date, end_date=None):
    print(f"Downloading data for {ticker}...")

    data = yf.download(
        ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False
    )

    if data.empty:
        raise ValueError(f"No data downloaded for {ticker}")

    # Handle yfinance MultiIndex columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume"
    ]

    missing = [
        col for col in required_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for {ticker}: {missing}"
        )

    data = data[required_columns].copy()

    data.index = pd.to_datetime(data.index)
    data.index.name = "Date"

    data["Ticker"] = ticker

    return data


def main():
    config = load_config()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    tickers = config["data"]["tickers"]
    benchmark = config["data"]["benchmark"]
    start_date = config["data"]["start_date"]
    end_date = config["data"]["end_date"]

    if end_date is None:
        end_date = date.today().isoformat()

    universe = tickers + [benchmark]

    downloaded_data = []

    for ticker in universe:
        try:
            data = download_stock_data(
                ticker,
                start_date,
                end_date
            )

            output_path = RAW_DIR / f"{ticker}.parquet"

            data.to_parquet(output_path)

            downloaded_data.append(data)

            print(
                f"Saved {ticker}: "
                f"{len(data)} rows"
            )

        except Exception as error:
            print(f"Error downloading {ticker}: {error}")

    if not downloaded_data:
        raise RuntimeError("No stock data downloaded.")

    combined = pd.concat(downloaded_data)

    combined = combined.reset_index()

    combined.to_parquet(
        RAW_DIR / "market_data_raw.parquet",
        index=False
    )

    print("\nData ingestion completed.")
    print(f"Total records: {len(combined)}")
    print(f"Output directory: {RAW_DIR}")


if __name__ == "__main__":
    main()
