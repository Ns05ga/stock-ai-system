
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew, kurtosis, norm, probplot
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "eda"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")


def run_eda(file_path):
    df = pd.read_parquet(file_path).sort_index()

    if "Adj Close" not in df.columns:
        print(f"Skipping {file_path.name}: Adj Close missing")
        return

    ticker = file_path.name.replace("_features.parquet", "")

    price = df["Adj Close"].dropna()
    returns = df["ret1"].dropna()

    # 1. Price trend, moving averages, and volume
    df["MA50"] = price.rolling(50).mean()
    df["MA200"] = price.rolling(200).mean()

    fig, axes = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1]}
    )

    axes[0].plot(price.index, price, label="Adjusted Close")
    axes[0].plot(df.index, df["MA50"], label="50-day MA")
    axes[0].plot(df.index, df["MA200"], label="200-day MA")
    axes[0].set_yscale("log")
    axes[0].set_title(f"{ticker} Price Trend (Log Scale)")
    axes[0].legend()

    axes[1].bar(df.index, df["Volume"], width=1)
    axes[1].set_title("Trading Volume")

    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{ticker}_trend.png", dpi=150)
    plt.close()

    # 2. ADF stationarity tests
    price_adf_p = adfuller(price)[1]
    return_adf_p = adfuller(returns)[1]

    # 3. Rolling volatility
    rolling_vol = returns.rolling(21).std() * np.sqrt(252)

    plt.figure(figsize=(12, 5))
    plt.plot(rolling_vol.index, rolling_vol)
    plt.title(f"{ticker} Annualized 21-Day Rolling Volatility")
    plt.ylabel("Volatility")
    plt.savefig(REPORT_DIR / f"{ticker}_volatility.png", dpi=150)
    plt.close()

    # 4. Return distribution and normal overlay
    plt.figure(figsize=(10, 5))
    sns.histplot(returns, bins=60, stat="density", kde=True)

    x = np.linspace(returns.min(), returns.max(), 300)
    plt.plot(x, norm.pdf(x, returns.mean(), returns.std()),
             label="Normal distribution")

    plt.title(f"{ticker} Daily Return Distribution")
    plt.legend()
    plt.savefig(REPORT_DIR / f"{ticker}_distribution.png", dpi=150)
    plt.close()

    # 5. Q-Q plot
    plt.figure(figsize=(7, 7))
    probplot(returns, dist="norm", plot=plt)
    plt.title(f"{ticker} Return Q-Q Plot")
    plt.savefig(REPORT_DIR / f"{ticker}_qq.png", dpi=150)
    plt.close()

    # 6. Monthly and weekday average returns
    monthly = returns.groupby(returns.index.month).mean()
    weekday = returns.groupby(returns.index.dayofweek).mean()

    monthly.to_csv(REPORT_DIR / f"{ticker}_monthly_returns.csv")
    weekday.to_csv(REPORT_DIR / f"{ticker}_weekday_returns.csv")

    # 7. STL decomposition of returns
    if len(returns) >= 60:
        stl = STL(returns, period=21, robust=True).fit()
        stl.plot()
        plt.suptitle(f"{ticker} Return STL Decomposition")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"{ticker}_stl.png", dpi=150)
        plt.close()

    # 8. Summary statistics
    stats = {
        "ticker": ticker,
        "observations": len(returns),
        "mean_daily_return": returns.mean(),
        "std_daily_return": returns.std(),
        "skew": skew(returns),
        "excess_kurtosis": kurtosis(returns),
        "price_adf_p_value": price_adf_p,
        "return_adf_p_value": return_adf_p,
    }

    print(f"\n--- {ticker} EDA ---")
    print(f"Price ADF p-value: {price_adf_p:.5f}")
    print(f"Return ADF p-value: {return_adf_p:.5f}")
    print(f"Skew: {stats['skew']:.3f}")
    print(f"Excess kurtosis: {stats['excess_kurtosis']:.3f}")

    return stats


def main():
    files = list(DATA_DIR.glob("*_features.parquet"))

    if not files:
        print("No feature files found. Run src/features.py first.")
        return

    results = []

    for file_path in files:
        result = run_eda(file_path)
        if result:
            results.append(result)

    pd.DataFrame(results).to_csv(
        ROOT / "reports" / "eda_summary.csv", index=False
    )

    # Correlation heatmap across tickers
    return_data = {}

    for file_path in files:
        ticker = file_path.name.replace("_features.parquet", "")
        df = pd.read_parquet(file_path)
        if "ret1" in df.columns:
            return_data[ticker] = df["ret1"]

    returns_df = pd.DataFrame(return_data).dropna()

    if not returns_df.empty:
        correlation = returns_df.corr(method="pearson")

        plt.figure(figsize=(12, 9))
        sns.heatmap(correlation, annot=True, cmap="coolwarm",
                    center=0, fmt=".2f")
        plt.title("Stock Daily Return Correlation")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / "correlation_heatmap.png", dpi=150)
        plt.close()

        returns_df.corr(method="spearman").to_csv(
            REPORT_DIR / "spearman_correlation.csv"
        )

    print("\nEDA completed. Results saved in reports/eda/")


if __name__ == "__main__":
    main()
