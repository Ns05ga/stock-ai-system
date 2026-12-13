
"""
Financial Mathematics Module
AI-Based Stock Market Prediction & Portfolio Optimization System

Calculates and verifies:
1. Daily returns
2. Covariance matrix
3. Beta
4. Sharpe Ratio
5. Maximum Drawdown

Uses Adjusted Close prices for return calculations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"
RAW_DIR = ROOT_DIR / "data" / "raw"
REPORT_DIR = ROOT_DIR / "reports"

CONFIG_PATH = ROOT_DIR / "config.yaml"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# Load configuration
# ---------------------------------------------------------

def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# ---------------------------------------------------------
# Load adjusted closing prices
# ---------------------------------------------------------

def load_prices():
    """
    Loads Adjusted Close prices from individual stock parquet files.

    Searches processed and raw data folders.
    """

    config = load_config()

    tickers = config["data"]["tickers"]
    benchmark = config["data"]["benchmark"]

    all_tickers = tickers + [benchmark]

    prices = {}

    for ticker in all_tickers:

        possible_files = [
            DATA_DIR / f"{ticker}_clean.parquet",
            RAW_DIR / f"{ticker}.parquet",
            RAW_DIR / f"{ticker}_raw.parquet",
        ]

        file_path = None

        for candidate in possible_files:
            if candidate.exists():
                file_path = candidate
                break

        if file_path is None:
            print(f"Warning: Data file not found for {ticker}")
            continue

        df = pd.read_parquet(file_path)

        if "Adj Close" not in df.columns:
            print(f"Warning: Adj Close missing for {ticker}")
            continue

        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")

        elif not isinstance(df.index, pd.DatetimeIndex):
            print(f"Warning: Date index missing for {ticker}")
            continue

        df = df.sort_index()

        prices[ticker] = df["Adj Close"].astype(float)

    if not prices:
        raise ValueError(
            "No price data found. Check data/raw and data/processed."
        )

    price_df = pd.DataFrame(prices)

    price_df = price_df.sort_index()

    price_df = price_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return price_df, benchmark


# ---------------------------------------------------------
# Calculate daily returns
# ---------------------------------------------------------

def calculate_returns(prices):
    """
    Calculates daily simple returns.

    Return = (Today's Adjusted Close / Yesterday's Adjusted Close) - 1
    """

    returns = prices.pct_change(fill_method=None)

    returns = returns.dropna(how="all")

    return returns


# ---------------------------------------------------------
# Calculate covariance matrix
# ---------------------------------------------------------

def calculate_covariance(returns):
    """
    Calculates daily sample covariance between asset returns.
    """

    covariance = returns.cov()

    return covariance


# ---------------------------------------------------------
# Calculate Beta
# ---------------------------------------------------------

def calculate_beta(returns, benchmark):
    """
    Beta = Covariance(stock, benchmark) / Variance(benchmark)
    """

    if benchmark not in returns.columns:
        raise ValueError(
            f"Benchmark {benchmark} not found in returns."
        )

    benchmark_returns = returns[benchmark]

    beta_values = {}

    for ticker in returns.columns:

        if ticker == benchmark:
            continue

        stock_returns = returns[ticker]

        aligned = pd.concat(
            [stock_returns, benchmark_returns],
            axis=1
        ).dropna()

        aligned.columns = [
            "stock_return",
            "benchmark_return"
        ]

        covariance = aligned["stock_return"].cov(
            aligned["benchmark_return"]
        )

        benchmark_variance = aligned["benchmark_return"].var()

        if benchmark_variance == 0:
            beta = np.nan
        else:
            beta = covariance / benchmark_variance

        beta_values[ticker] = beta

    return pd.Series(
        beta_values,
        name="Beta"
    )


# ---------------------------------------------------------
# Calculate Sharpe Ratio
# ---------------------------------------------------------

def calculate_sharpe(returns, risk_free_rate=0.04):
    """
    Annualized Sharpe Ratio.

    Sharpe = (Annual Return - Risk Free Rate) / Annual Volatility

    Uses 252 trading days per year.
    """

    daily_risk_free = (
        (1 + risk_free_rate) ** (1 / 252)
    ) - 1

    excess_returns = returns - daily_risk_free

    annual_mean = excess_returns.mean() * 252

    annual_volatility = returns.std() * np.sqrt(252)

    sharpe = annual_mean / annual_volatility

    sharpe = sharpe.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return sharpe


# ---------------------------------------------------------
# Calculate Maximum Drawdown
# ---------------------------------------------------------

def calculate_max_drawdown(prices):
    """
    Maximum Drawdown = Minimum (Price / Running Peak - 1)
    """

    running_peak = prices.cummax()

    drawdown = (prices / running_peak) - 1

    max_drawdown = drawdown.min()

    return max_drawdown


# ---------------------------------------------------------
# Verify financial calculations
# ---------------------------------------------------------

def verify_calculations(prices, returns, covariance, beta):
    """
    Independently verifies return, covariance, and beta calculations.
    """

    print("\nVERIFYING FINANCIAL CALCULATIONS")
    print("-" * 50)

    # Verify daily return calculation
    ticker = returns.columns[0]

    manual_return = (
        prices[ticker].iloc[1]
        / prices[ticker].iloc[0]
    ) - 1

    library_return = returns[ticker].iloc[0]

    print("Daily Return Verification:")
    print(f"Manual Calculation: {manual_return:.8f}")
    print(f"Pandas Calculation: {library_return:.8f}")

    print(
        "Match:",
        np.isclose(
            manual_return,
            library_return,
            atol=1e-8
        )
    )

    # Verify covariance
    if len(returns.columns) >= 2:

        stock1 = returns.columns[0]
        stock2 = returns.columns[1]

        manual_covariance = np.cov(
            returns[stock1].dropna(),
            returns[stock2].dropna()
        )[0, 1]

        library_covariance = covariance.loc[
            stock1,
            stock2
        ]

        print("\nCovariance Verification:")
        print(f"NumPy Calculation: {manual_covariance:.8f}")
        print(f"Pandas Calculation: {library_covariance:.8f}")

        print(
            "Match:",
            np.isclose(
                manual_covariance,
                library_covariance,
                atol=1e-8
            )
        )

    # Verify Beta
    benchmark = load_config()["data"]["benchmark"]

    if benchmark in returns.columns and len(beta) > 0:

        stock = beta.index[0]

        aligned = returns[
            [stock, benchmark]
        ].dropna()

        manual_beta = (
            aligned[stock].cov(aligned[benchmark])
            / aligned[benchmark].var()
        )

        library_beta = beta[stock]

        print("\nBeta Verification:")
        print(f"Manual Calculation: {manual_beta:.8f}")
        print(f"Calculated Beta: {library_beta:.8f}")

        print(
            "Match:",
            np.isclose(
                manual_beta,
                library_beta,
                atol=1e-8
            )
        )


# ---------------------------------------------------------
# Main execution
# ---------------------------------------------------------

def main():

    config = load_config()

    benchmark = config["data"]["benchmark"]

    risk_free_rate = config["portfolio"]["risk_free_rate"]

    print("=" * 60)
    print("FINANCIAL MATHEMATICS ANALYSIS")
    print("=" * 60)

    # Load adjusted close prices
    prices, benchmark = load_prices()

    # Align dates and remove incomplete rows
    prices = prices.dropna(how="any")

    print("\nLoaded Adjusted Close Prices:")
    print(prices.tail())

    # Calculate returns
    returns = calculate_returns(prices)

    print("\nDaily Returns:")
    print(returns.tail())

    # Covariance matrix
    covariance = calculate_covariance(returns)

    print("\nCovariance Matrix:")
    print(covariance)

    # Beta
    beta = calculate_beta(
        returns,
        benchmark
    )

    print("\nStock Beta:")
    print(beta)

    # Sharpe Ratio
    sharpe = calculate_sharpe(
        returns.drop(columns=[benchmark]),
        risk_free_rate
    )

    print("\nAnnualized Sharpe Ratio:")
    print(sharpe)

    # Maximum drawdown
    max_drawdown = calculate_max_drawdown(
        prices.drop(columns=[benchmark])
    )

    print("\nMaximum Drawdown:")
    print(max_drawdown)

    # Verification
    verify_calculations(
        prices,
        returns,
        covariance,
        beta
    )

    # -----------------------------------------------------
    # Save outputs
    # -----------------------------------------------------

    returns.to_csv(
        REPORT_DIR / "daily_returns.csv"
    )

    covariance.to_csv(
        REPORT_DIR / "covariance_matrix.csv"
    )

    beta.to_csv(
        REPORT_DIR / "beta_values.csv"
    )

    sharpe.to_csv(
        REPORT_DIR / "sharpe_ratios.csv"
    )

    max_drawdown.to_csv(
        REPORT_DIR / "max_drawdown.csv"
    )

    print("\nReports saved inside reports/")

    print("\nFinancial mathematics completed successfully.")


if __name__ == "__main__":
    main()
