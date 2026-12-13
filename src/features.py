
from pathlib import Path
import numpy as np
import pandas as pd


PROCESSED_DIR = Path("data/processed")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate time-series features using information available
    only at or before the current date.
    """

    df = df.copy()
    df = df.sort_index()

    # Use Adjusted Close for return and target-related features
    price = df["Adj Close"]
    returns = np.log(price).diff()

    # -------------------------
    # 1. Returns
    # -------------------------
    df["ret1"] = returns
    df["ret5"] = np.log(price).diff(5)
    df["ret10"] = np.log(price).diff(10)
    df["ret21"] = np.log(price).diff(21)

    # -------------------------
    # 2. Trend: SMA and EMA
    # -------------------------
    for window in [10, 20, 50, 200]:
        df[f"sma{window}"] = price.rolling(window).mean()
        df[f"ema{window}"] = price.ewm(
            span=window, adjust=False
        ).mean()

        df[f"p_sma{window}"] = price / df[f"sma{window}"]
        df[f"p_ema{window}"] = price / df[f"ema{window}"]

    # -------------------------
    # 3. MACD
    # -------------------------
    ema12 = price.ewm(span=12, adjust=False).mean()
    ema26 = price.ewm(span=26, adjust=False).mean()

    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(
        span=9, adjust=False
    ).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # -------------------------
    # 4. RSI (14)
    # -------------------------
    delta = price.diff()

    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(14).mean()
    avg_loss = losses.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi14"] = 100 - (100 / (1 + rs))

    # -------------------------
    # 5. Stochastic %K and %D
    # -------------------------
    lowest_low = df["Low"].rolling(14).min()
    highest_high = df["High"].rolling(14).max()

    price_range = (highest_high - lowest_low).replace(0, np.nan)

    df["stoch_k"] = (
        (df["Close"] - lowest_low) / price_range
    ) * 100

    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # -------------------------
    # 6. Rate of Change (ROC)
    # -------------------------
    df["roc10"] = price.pct_change(10) * 100
    df["roc21"] = price.pct_change(21) * 100

    # -------------------------
    # 7. Volatility
    # -------------------------
    df["vol10"] = returns.rolling(10).std()
    df["vol21"] = returns.rolling(21).std()
    df["vol63"] = returns.rolling(63).std()

    # -------------------------
    # 8. ATR (14)
    # -------------------------
    previous_close = df["Close"].shift(1)

    true_range = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - previous_close).abs(),
            (df["Low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    df["atr14"] = true_range.rolling(14).mean()

    # -------------------------
    # 9. Bollinger Band Width
    # -------------------------
    middle = price.rolling(20).mean()
    std = price.rolling(20).std()

    upper = middle + 2 * std
    lower = middle - 2 * std

    df["bb_width"] = (upper - lower) / middle

    # -------------------------
    # 10. Volume features
    # -------------------------
    volume_mean = df["Volume"].rolling(20).mean()
    volume_std = df["Volume"].rolling(20).std()

    df["volume_zscore"] = (
        df["Volume"] - volume_mean
    ) / volume_std.replace(0, np.nan)

    # On-Balance Volume
    direction = np.sign(price.diff()).fillna(0)
    df["obv"] = (direction * df["Volume"]).cumsum()

    # Volume / price divergence
    df["volume_change10"] = df["Volume"].pct_change(10)
    df["price_change10"] = price.pct_change(10)

    df["volume_price_divergence"] = (
        df["volume_change10"] - df["price_change10"]
    )

    # -------------------------
    # 11. Calendar features
    # -------------------------
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month

    # First or last 3 calendar days of the month
    df["turn_of_month"] = (
        (df.index.day <= 3) | (df.index.day >= 28)
    ).astype(int)

    # -------------------------
    # 12. Lagged target / returns
    # -------------------------
    for lag in range(1, 6):
        df[f"price_lag{lag}"] = price.shift(lag)
        df[f"return_lag{lag}"] = returns.shift(lag)

    # Remove indicator warm-up rows
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()

    return df


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    files = list(PROCESSED_DIR.glob("*_clean.parquet"))

    if not files:
        print("No cleaned files found. Run src/clean.py first.")
        return

    for file_path in files:
        ticker = file_path.stem.replace("_clean", "")

        try:
            df = pd.read_parquet(file_path)

            feature_df = add_features(df)

            output_path = PROCESSED_DIR / f"{ticker}_features.parquet"
            feature_df.to_parquet(output_path)

            print(
                f"{ticker}: {len(df)} clean rows -> "
                f"{len(feature_df)} feature rows"
            )
            print(f"Saved: {output_path}")

        except Exception as error:
            print(f"Error processing {ticker}: {error}")


if __name__ == "__main__":
    main()
