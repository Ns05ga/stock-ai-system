
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(exist_ok=True)

nb = nbf.v4.new_notebook()

cells = [
    nbf.v4.new_markdown_cell(
        """# Exploratory Data Analysis of Stock Market Data

## AI-Based Stock Market Prediction and Portfolio Optimization System

### Objective
This notebook explores historical stock prices and returns to understand market trends, volatility, statistical properties, and relationships between assets.

### Dataset
- Universe: AAPL, MSFT, GOOGL, AMZN, NVDA, META, JPM, JNJ, XOM, WMT
- Benchmark: SPY
- Historical period: configured from 2016 onward
- Frequency: daily trading observations
- Main input: processed feature Parquet files

### Important limitation
Historical patterns and statistical relationships do not guarantee future market performance. EDA is descriptive and does not establish causal relationships.
"""
    ),
    nbf.v4.new_code_cell(
        """from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew, kurtosis, probplot
from statsmodels.tsa.stattools import adfuller

ROOT = Path.cwd()

if not (ROOT / "data" / "processed").exists():
    ROOT = ROOT.parent

DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "eda"

sns.set_theme(style="whitegrid")

files = sorted(DATA_DIR.glob("*_features.parquet"))

print("Project root:", ROOT)
print("Processed data directory:", DATA_DIR)
print("Feature files found:", len(files))
print([f.name for f in files])

if not files:
    raise FileNotFoundError("No feature Parquet files found. Run src/features.py first.")
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 1. Dataset Inspection

We inspect available ticker files, column names, date coverage, and missing values before conducting statistical analysis.

This helps identify incomplete datasets and ensures the analysis uses available processed data rather than assuming every ticker has identical coverage.
"""
    ),
    nbf.v4.new_code_cell(
        """inspection = []

for file in files:
    df = pd.read_parquet(file).sort_index()
    ticker = file.name.replace("_features.parquet", "")

    inspection.append({
        "Ticker": ticker,
        "Rows": len(df),
        "Columns": len(df.columns),
        "Start_Date": df.index.min(),
        "End_Date": df.index.max(),
        "Missing_Cells": int(df.isna().sum().sum()),
        "Duplicate_Index": int(df.index.duplicated().sum()),
        "Has_Adj_Close": "Adj Close" in df.columns,
        "Has_Returns": "ret1" in df.columns,
    })

inspection_df = pd.DataFrame(inspection)
inspection_df
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 2. Adjusted Close Price Trends

Adjusted close prices help visualize long-term price evolution while accounting for historical corporate-action adjustments.

The logarithmic vertical scale helps compare proportional price growth over time across stocks with different price levels.

The 50-day and 200-day moving averages provide smoothed views of shorter- and longer-term price trends. They are descriptive indicators, not standalone trading signals.
"""
    ),
    nbf.v4.new_code_cell(
        """ticker = "AAPL"
file_path = DATA_DIR / f"{ticker}_features.parquet"

if file_path.exists():
    df = pd.read_parquet(file_path).sort_index()

    if "Adj Close" in df.columns:
        price = df["Adj Close"].dropna()
        plt.figure(figsize=(14, 6))
        plt.plot(price.index, price, label="Adjusted Close")
        plt.plot(price.index, price.rolling(50).mean(), label="50-day moving average")
        plt.plot(price.index, price.rolling(200).mean(), label="200-day moving average")
        plt.yscale("log")
        plt.title(f"{ticker}: Adjusted Close and Moving Averages")
        plt.xlabel("Date")
        plt.ylabel("Price (log scale)")
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print("Adjusted Close unavailable.")
else:
    print(f"{ticker} file not found.")
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 3. Daily Return Analysis

Daily returns describe percentage-like changes in price rather than absolute price levels.

Returns are useful for comparing assets with different prices and are commonly used in volatility, portfolio, and risk calculations.

A return series may still exhibit changing volatility, extreme observations, and dependence over time.
"""
    ),
    nbf.v4.new_code_cell(
        """ticker = "AAPL"
df = pd.read_parquet(DATA_DIR / f"{ticker}_features.parquet").sort_index()

returns = pd.to_numeric(df["ret1"], errors="coerce").dropna()

plt.figure(figsize=(14, 5))
plt.plot(returns.index, returns)
plt.title(f"{ticker}: Daily Returns Through Time")
plt.xlabel("Date")
plt.ylabel("Daily Return")
plt.tight_layout()
plt.show()

print("Observations:", len(returns))
print("Mean daily return:", returns.mean())
print("Daily standard deviation:", returns.std())
print("Annualized volatility:", returns.std() * np.sqrt(252))
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 4. Rolling Volatility

A 21-trading-day rolling standard deviation is annualized using the square root of 252 trading days.

This chart illustrates how market risk can vary across time. Volatility estimates are historical and should not be interpreted as a fixed future risk level.
"""
    ),
    nbf.v4.new_code_cell(
        """rolling_vol = returns.rolling(21).std() * np.sqrt(252)

plt.figure(figsize=(14, 5))
plt.plot(rolling_vol.index, rolling_vol)
plt.title(f"{ticker}: Annualized 21-Day Rolling Volatility")
plt.xlabel("Date")
plt.ylabel("Annualized Volatility")
plt.tight_layout()
plt.show()
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 5. Return Distribution

The histogram describes the empirical distribution of daily returns.

Financial returns can depart from a normal distribution through skewness, heavy tails, and extreme movements. The normal curve is shown only as a reference comparison.
"""
    ),
    nbf.v4.new_code_cell(
        """plt.figure(figsize=(10, 5))
sns.histplot(returns, bins=60, stat="density", kde=True)
plt.title(f"{ticker}: Daily Return Distribution")
plt.xlabel("Daily Return")
plt.tight_layout()
plt.show()

print("Skewness:", skew(returns))
print("Excess kurtosis:", kurtosis(returns))
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 6. Q-Q Plot

The normal Q-Q plot compares empirical return quantiles with theoretical normal quantiles.

Departures from the reference line indicate deviations from normality. Tail departures can be particularly relevant when assessing financial risk.
"""
    ),
    nbf.v4.new_code_cell(
        """plt.figure(figsize=(7, 7))
probplot(returns, dist="norm", plot=plt)
plt.title(f"{ticker}: Daily Return Q-Q Plot")
plt.tight_layout()
plt.show()
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 7. Augmented Dickey-Fuller Stationarity Tests

The ADF test evaluates the null hypothesis that a series has a unit root.

- Small p-value: evidence against the unit-root null
- Large p-value: insufficient evidence to reject the unit-root null

Price levels and daily returns are tested separately. The result is statistical evidence, not proof of a particular market process.
"""
    ),
    nbf.v4.new_code_cell(
        """price = df["Adj Close"].dropna()

price_adf = adfuller(price)
return_adf = adfuller(returns)

adf_results = pd.DataFrame([
    {
        "Series": "Adjusted Close",
        "ADF Statistic": price_adf[0],
        "P-Value": price_adf[1],
        "5% Critical Value": price_adf[4]["5%"],
        "Reject Unit Root at 5%": price_adf[1] < 0.05,
    },
    {
        "Series": "Daily Returns",
        "ADF Statistic": return_adf[0],
        "P-Value": return_adf[1],
        "5% Critical Value": return_adf[4]["5%"],
        "Reject Unit Root at 5%": return_adf[1] < 0.05,
    },
])

adf_results
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 8. Cross-Asset Correlation

Pearson correlation measures linear association between daily returns.

High positive correlation may reduce the diversification benefit of holding assets together. Correlation is not constant through time and does not eliminate portfolio risk.
"""
    ),
    nbf.v4.new_code_cell(
        """return_data = {}

for file in files:
    df = pd.read_parquet(file).sort_index()
    ticker = file.name.replace("_features.parquet", "")

    if "ret1" in df.columns:
        return_data[ticker] = pd.to_numeric(df["ret1"], errors="coerce")

returns_df = pd.DataFrame(return_data).dropna()

correlation = returns_df.corr()

plt.figure(figsize=(12, 9))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    center=0,
    fmt=".2f",
)
plt.title("Cross-Stock Daily Return Pearson Correlation")
plt.tight_layout()
plt.show()

correlation
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 9. Summary Statistics Across Assets

The summary table provides a comparable view of daily return behavior across all available ticker datasets.

Annualized volatility uses the conventional square-root-of-time scaling. This approximation assumes conditions that may not hold in real financial markets.
"""
    ),
    nbf.v4.new_code_cell(
        """summary = []

for ticker, series in return_data.items():
    r = pd.Series(series).dropna()

    if len(r) == 0:
        continue

    summary.append({
        "Ticker": ticker,
        "Observations": len(r),
        "Mean_Daily_Return": r.mean(),
        "Daily_Std": r.std(),
        "Annualized_Volatility": r.std() * np.sqrt(252),
        "Skewness": skew(r),
        "Excess_Kurtosis": kurtosis(r),
    })

summary_df = pd.DataFrame(summary).sort_values(
    "Annualized_Volatility", ascending=False
)

summary_df
"""
    ),
    nbf.v4.new_markdown_cell(
        """## 10. Findings and Limitations

### Interpretation guide
- Long-term price trends can differ substantially across assets.
- Return volatility changes over time, so historical risk is not constant.
- Return distributions may contain skewness and heavier tails than a normal distribution.
- Correlation patterns provide information about diversification, but can change during market stress.
- ADF tests help characterize statistical properties of prices and returns.

### Limitations
- Historical analysis cannot guarantee future performance.
- Results depend on the available dataset and its quality.
- EDA does not prove causation.
- Market regimes, liquidity, transaction costs, and corporate events can affect real-world strategies.
- Any subsequent predictive model should be evaluated chronologically to avoid look-ahead bias.

### Conclusion
This EDA provides a statistical and visual foundation for feature engineering, machine learning evaluation, risk estimation, and portfolio optimization in the project.
"""
    ),
]

nb.cells = cells
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11",
    },
}

output_path = NOTEBOOK_DIR / "stock_market_eda.ipynb"
nbf.write(nb, output_path)

print("Notebook created successfully:")
print(output_path)
