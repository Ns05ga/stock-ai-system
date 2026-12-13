
"""
AI-Based Stock Market Prediction and Portfolio Optimization System

Portfolio module:
- Adjusted close price processing
- Chronological train/test split
- Daily return and covariance estimation
- Ledoit-Wolf covariance shrinkage
- 20,000 valid Monte Carlo portfolio simulations
- Maximum Sharpe ratio optimization
- Minimum volatility optimization
- Efficient frontier
- Out-of-sample fixed-weight backtesting
- Risk metrics and portfolio validation

Important:
All optimization inputs use DAILY returns and DAILY covariance.
Annualization is performed exactly once in portfolio_statistics().
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import yaml

from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 252
RANDOM_SEED = 42
MONTE_CARLO_TARGET = 20000
MONTE_CARLO_MAX_ATTEMPTS = 2000000


# ---------------------------------------------------------
# 1. Load project configuration
# ---------------------------------------------------------

def load_config():
    config_path = ROOT / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    tickers = list(config["data"]["tickers"])
    benchmark = config["data"]["benchmark"]

    portfolio_config = config.get("portfolio", {})

    risk_free_rate = float(
        portfolio_config.get("risk_free_rate", 0.04)
    )

    max_weight = float(
        portfolio_config.get("max_asset_weight", 0.30)
    )

    if not tickers:
        raise ValueError("No portfolio tickers configured.")

    if len(tickers) != len(set(tickers)):
        raise ValueError("Duplicate portfolio tickers detected.")

    if benchmark in tickers:
        raise ValueError(
            "Benchmark should not also be a portfolio asset."
        )

    if not 0 <= risk_free_rate < 1:
        raise ValueError(
            "Risk-free rate must be between 0 and 1."
        )

    if max_weight <= 0 or max_weight > 1:
        raise ValueError(
            "Maximum asset weight must be in (0, 1]."
        )

    if len(tickers) * max_weight < 1 - 1e-10:
        raise ValueError(
            "Maximum weight constraint makes a fully invested "
            "portfolio impossible."
        )

    return tickers, benchmark, risk_free_rate, max_weight


# ---------------------------------------------------------
# 2. Load adjusted closing prices
# ---------------------------------------------------------

def load_adjusted_prices(tickers, benchmark):
    all_tickers = list(dict.fromkeys(tickers + [benchmark]))
    price_data = {}

    for ticker in all_tickers:
        file_path = DATA_DIR / f"{ticker}_clean.parquet"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing cleaned data for {ticker}: {file_path}\n"
                "Run src/ingest.py and src/clean.py first."
            )

        df = pd.read_parquet(file_path)

        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        else:
            df.index = pd.to_datetime(df.index)

        if "Adj Close" not in df.columns:
            raise ValueError(
                f"{ticker} dataset has no 'Adj Close' column."
            )

        prices = pd.to_numeric(
            df["Adj Close"],
            errors="coerce",
        )

        prices = prices[~prices.index.duplicated(keep="last")]
        prices = prices.sort_index()
        prices = prices.dropna()

        if (prices <= 0).any():
            raise ValueError(
                f"{ticker} contains non-positive adjusted prices."
            )

        price_data[ticker] = prices.rename(ticker)

    prices = pd.concat(
        price_data.values(),
        axis=1,
    ).sort_index()

    # Use dates common to all assets and the benchmark.
    prices = prices.dropna(how="any")

    if len(prices) < 500:
        raise ValueError(
            "Insufficient common price history for portfolio analysis."
        )

    prices.to_csv(
        DATA_DIR / "portfolio_adjusted_prices.csv"
    )

    return prices


# ---------------------------------------------------------
# 3. Calculate daily returns
# ---------------------------------------------------------

def calculate_returns(prices, tickers, benchmark):
    asset_returns = prices[tickers].pct_change().dropna()
    benchmark_returns = prices[benchmark].pct_change().dropna()

    common_dates = asset_returns.index.intersection(
        benchmark_returns.index
    )

    asset_returns = asset_returns.loc[common_dates].sort_index()
    benchmark_returns = benchmark_returns.loc[common_dates].sort_index()

    if asset_returns.isna().any().any():
        raise ValueError("Missing values found in asset returns.")

    if benchmark_returns.isna().any():
        raise ValueError("Missing values found in benchmark returns.")

    if not np.isfinite(asset_returns.to_numpy()).all():
        raise ValueError("Non-finite values found in asset returns.")

    if not np.isfinite(benchmark_returns.to_numpy()).all():
        raise ValueError("Non-finite values found in benchmark returns.")

    if len(asset_returns) < 500:
        raise ValueError("Insufficient daily returns.")

    asset_returns.to_csv(
        DATA_DIR / "portfolio_daily_returns.csv"
    )

    benchmark_returns.to_csv(
        DATA_DIR / "portfolio_benchmark_returns.csv"
    )

    return asset_returns, benchmark_returns


# ---------------------------------------------------------
# 4. Portfolio statistics
# ---------------------------------------------------------

def portfolio_statistics(
    weights,
    mean_daily_returns,
    daily_covariance,
):
    """
    Calculate annualized portfolio return and volatility.

    Inputs:
        mean_daily_returns: average daily returns
        daily_covariance: covariance matrix of daily returns

    Annualization:
        Return = mean daily return * 252
        Volatility = daily volatility * sqrt(252)

    Annualization is performed exactly once.
    """

    weights = np.asarray(weights, dtype=float)
    mean_daily_returns = np.asarray(
        mean_daily_returns,
        dtype=float,
    )
    daily_covariance = np.asarray(
        daily_covariance,
        dtype=float,
    )

    annual_return = (
        np.dot(weights, mean_daily_returns) * TRADING_DAYS
    )

    daily_variance = (
        weights.T @ daily_covariance @ weights
    )

    annual_volatility = (
        np.sqrt(max(daily_variance, 0.0))
        * np.sqrt(TRADING_DAYS)
    )

    return annual_return, annual_volatility


def portfolio_sharpe(
    weights,
    mean_daily_returns,
    daily_covariance,
    risk_free_rate,
):
    annual_return, annual_volatility = portfolio_statistics(
        weights,
        mean_daily_returns,
        daily_covariance,
    )

    if annual_volatility <= 1e-12:
        return 0.0

    return (
        annual_return - risk_free_rate
    ) / annual_volatility


# ---------------------------------------------------------
# 5. Monte Carlo simulation
# ---------------------------------------------------------

def monte_carlo_simulation(
    mean_daily_returns,
    daily_covariance,
    risk_free_rate,
    max_weight,
    n_portfolios=MONTE_CARLO_TARGET,
):
    """
    Generate the requested number of VALID portfolios.

    Random Dirichlet weights are generated and portfolios
    exceeding the maximum weight cap are rejected.

    The function stops after reaching the requested valid
    count or raises an error if the attempt limit is reached.
    """

    rng = np.random.default_rng(RANDOM_SEED)

    n_assets = len(mean_daily_returns)

    results = []
    weights_list = []

    attempts = 0

    while (
        len(results) < n_portfolios
        and attempts < MONTE_CARLO_MAX_ATTEMPTS
    ):
        remaining = n_portfolios - len(results)

        batch_size = min(
            max(remaining * 3, 1000),
            50000,
        )

        candidates = rng.dirichlet(
            np.ones(n_assets),
            size=batch_size,
        )

        attempts += batch_size

        valid_mask = np.all(
            candidates <= max_weight + 1e-12,
            axis=1,
        )

        valid_candidates = candidates[valid_mask]

        for weights in valid_candidates:
            annual_return, annual_volatility = portfolio_statistics(
                weights,
                mean_daily_returns,
                daily_covariance,
            )

            sharpe = (
                (annual_return - risk_free_rate)
                / annual_volatility
                if annual_volatility > 1e-12
                else 0.0
            )

            results.append(
                [
                    annual_return,
                    annual_volatility,
                    sharpe,
                ]
            )

            weights_list.append(weights)

            if len(results) >= n_portfolios:
                break

    if len(results) < n_portfolios:
        raise RuntimeError(
            f"Only {len(results)} valid portfolios generated "
            f"after {attempts} attempts. "
            "Consider reviewing the weight constraints."
        )

    results_df = pd.DataFrame(
        results,
        columns=[
            "Annual_Return",
            "Annual_Volatility",
            "Sharpe_Ratio",
        ],
    )

    weights_df = pd.DataFrame(
        weights_list,
        columns=mean_daily_returns.index,
    )

    results_df = pd.concat(
        [results_df, weights_df],
        axis=1,
    )

    results_df.to_csv(
        REPORT_DIR / "monte_carlo_portfolios.csv",
        index=False,
    )

    print(
        f"Valid Monte Carlo portfolios: {len(results_df):,}"
    )
    print(
        f"Monte Carlo candidate attempts: {attempts:,}"
    )

    return results_df


# ---------------------------------------------------------
# 6. Validate portfolio weights
# ---------------------------------------------------------

def validate_weights(
    weights,
    max_weight,
    tolerance=1e-5,
):
    weights = np.asarray(weights, dtype=float)

    if not np.isfinite(weights).all():
        raise ValueError(
            "Portfolio weights contain invalid values."
        )

    if abs(weights.sum() - 1.0) > tolerance:
        raise ValueError(
            f"Portfolio weights do not sum to 1: {weights.sum()}"
        )

    if np.any(weights < -tolerance):
        raise ValueError("Negative weights detected.")

    if np.any(weights > max_weight + tolerance):
        raise ValueError(
            "Maximum asset weight constraint violated."
        )

    return True


# ---------------------------------------------------------
# 7. Maximum Sharpe ratio optimization
# ---------------------------------------------------------

def optimize_max_sharpe(
    mean_daily_returns,
    daily_covariance,
    risk_free_rate,
    max_weight,
):
    n_assets = len(mean_daily_returns)

    initial_weights = np.repeat(
        1.0 / n_assets,
        n_assets,
    )

    bounds = tuple(
        (0.0, max_weight)
        for _ in range(n_assets)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1.0,
        }
    ]

    def objective(weights):
        return -portfolio_sharpe(
            weights,
            mean_daily_returns,
            daily_covariance,
            risk_free_rate,
        )

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 2000,
            "ftol": 1e-10,
        },
    )

    if not result.success:
        raise RuntimeError(
            "Maximum Sharpe optimization failed: "
            + result.message
        )

    validate_weights(result.x, max_weight)

    return result.x


# ---------------------------------------------------------
# 8. Minimum volatility optimization
# ---------------------------------------------------------

def optimize_minimum_volatility(
    daily_covariance,
    max_weight,
):
    n_assets = daily_covariance.shape[0]

    initial_weights = np.repeat(
        1.0 / n_assets,
        n_assets,
    )

    bounds = tuple(
        (0.0, max_weight)
        for _ in range(n_assets)
    )

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1.0,
        }
    ]

    def objective(weights):
        variance = (
            weights.T @ daily_covariance @ weights
        )

        return np.sqrt(max(variance, 0.0))

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={
            "maxiter": 2000,
            "ftol": 1e-10,
        },
    )

    if not result.success:
        raise RuntimeError(
            "Minimum volatility optimization failed: "
            + result.message
        )

    validate_weights(result.x, max_weight)

    return result.x


# ---------------------------------------------------------
# 9. Efficient frontier
# ---------------------------------------------------------

def calculate_efficient_frontier(
    mean_daily_returns,
    daily_covariance,
    max_weight,
    points=50,
):
    """
    Construct an efficient frontier using target annual returns.

    Uses long-only weights with an upper weight cap.
    Unsuccessful target-return optimizations are excluded.
    """

    n_assets = len(mean_daily_returns)

    bounds = tuple(
        (0.0, max_weight)
        for _ in range(n_assets)
    )

    initial_weights = np.repeat(
        1.0 / n_assets,
        n_assets,
    )

    base_constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1.0,
        }
    ]

    # Lowest feasible expected return.
    min_return_result = minimize(
        lambda weights: np.dot(
            weights,
            mean_daily_returns,
        ),
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=base_constraints,
        options={"maxiter": 2000},
    )

    if not min_return_result.success:
        raise RuntimeError(
            "Minimum expected return optimization failed: "
            + min_return_result.message
        )

    # Highest feasible expected return.
    max_return_result = minimize(
        lambda weights: -np.dot(
            weights,
            mean_daily_returns,
        ),
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=base_constraints,
        options={"maxiter": 2000},
    )

    if not max_return_result.success:
        raise RuntimeError(
            "Maximum expected return optimization failed: "
            + max_return_result.message
        )

    min_annual_return = (
        np.dot(
            min_return_result.x,
            mean_daily_returns,
        ) * TRADING_DAYS
    )

    max_annual_return = (
        np.dot(
            max_return_result.x,
            mean_daily_returns,
        ) * TRADING_DAYS
    )

    target_returns = np.linspace(
        min_annual_return,
        max_annual_return,
        points,
    )

    frontier = []

    for target_annual_return in target_returns:

        target_daily_return = (
            target_annual_return / TRADING_DAYS
        )

        constraints = base_constraints + [
            {
                "type": "eq",
                "fun": (
                    lambda weights, target=target_daily_return:
                    np.dot(weights, mean_daily_returns) - target
                ),
            }
        ]

        result = minimize(
            lambda weights: np.sqrt(
                max(
                    weights.T @ daily_covariance @ weights,
                    0.0,
                )
            ),
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 2000,
                "ftol": 1e-10,
            },
        )

        if result.success:
            validate_weights(result.x, max_weight)

            annual_return, annual_volatility = portfolio_statistics(
                result.x,
                mean_daily_returns,
                daily_covariance,
            )

            frontier.append(
                [
                    annual_return,
                    annual_volatility,
                ]
            )

    frontier_df = pd.DataFrame(
        frontier,
        columns=[
            "Annual_Return",
            "Annual_Volatility",
        ],
    )

    if frontier_df.empty:
        raise RuntimeError(
            "Efficient frontier optimization produced no valid points."
        )

    frontier_df.to_csv(
        REPORT_DIR / "efficient_frontier.csv",
        index=False,
    )

    print(
        f"Efficient frontier valid points: "
        f"{len(frontier_df)} out of {points}"
    )

    return frontier_df


# ---------------------------------------------------------
# 10. Backtesting risk metrics
# ---------------------------------------------------------

def calculate_backtest_metrics(
    daily_returns,
    benchmark_returns,
    risk_free_rate,
):
    daily_returns = pd.Series(daily_returns).dropna()
    benchmark_returns = pd.Series(benchmark_returns).dropna()

    common_dates = daily_returns.index.intersection(
        benchmark_returns.index
    )

    daily_returns = daily_returns.loc[common_dates]
    benchmark_returns = benchmark_returns.loc[common_dates]

    if len(daily_returns) < 2:
        raise ValueError(
            "Insufficient aligned returns for backtesting."
        )

    daily_returns = daily_returns.astype(float)
    benchmark_returns = benchmark_returns.astype(float)

    if not np.isfinite(daily_returns.to_numpy()).all():
        raise ValueError(
            "Non-finite portfolio returns detected."
        )

    if not np.isfinite(benchmark_returns.to_numpy()).all():
        raise ValueError(
            "Non-finite benchmark returns detected."
        )

    cumulative = (1 + daily_returns).cumprod()
    cumulative_benchmark = (
        1 + benchmark_returns
    ).cumprod()

    total_return = cumulative.iloc[-1] - 1

    annualized_return = (
        cumulative.iloc[-1] ** (
            TRADING_DAYS / len(daily_returns)
        ) - 1
    )

    annualized_volatility = (
        daily_returns.std(ddof=1)
        * np.sqrt(TRADING_DAYS)
    )

    daily_rf = (
        (1 + risk_free_rate) ** (
            1 / TRADING_DAYS
        ) - 1
    )

    excess_returns = daily_returns - daily_rf

    daily_std = daily_returns.std(ddof=1)

    sharpe = (
        excess_returns.mean()
        / daily_std
        * np.sqrt(TRADING_DAYS)
        if daily_std > 1e-12
        else 0.0
    )

    # Annualized downside deviation relative to daily risk-free rate.
    downside_excess = np.minimum(
        excess_returns.to_numpy(),
        0.0,
    )

    downside_deviation = (
        np.sqrt(np.mean(downside_excess ** 2))
        * np.sqrt(TRADING_DAYS)
    )

    sortino = (
        excess_returns.mean()
        * TRADING_DAYS
        / downside_deviation
        if downside_deviation > 1e-12
        else 0.0
    )

    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    maximum_drawdown = drawdown.min()

    benchmark_variance = benchmark_returns.var(ddof=1)

    beta = (
        daily_returns.cov(benchmark_returns)
        / benchmark_variance
        if benchmark_variance > 1e-12
        else np.nan
    )

    benchmark_total_return = (
        cumulative_benchmark.iloc[-1] - 1
    )

    return {
        "Total_Return": total_return,
        "Annualized_Return": annualized_return,
        "Annualized_Volatility": annualized_volatility,
        "Sharpe_Ratio": sharpe,
        "Sortino_Ratio": sortino,
        "Beta": beta,
        "Maximum_Drawdown": maximum_drawdown,
        "Benchmark_Total_Return": benchmark_total_return,
    }


# ---------------------------------------------------------
# 11. Out-of-sample backtesting
# ---------------------------------------------------------

def backtest_portfolios(
    test_returns,
    benchmark_returns,
    optimized_weights,
    risk_free_rate,
):
    """
    Apply training-period optimized weights to test-period returns.

    Assumption:
        Fixed target weights are applied to daily test returns.

    Limitations:
        No transaction costs, tax, slippage, or periodic rebalancing.
        This is a simplified out-of-sample backtest.
    """

    validate_weights(
        optimized_weights,
        max_weight=1.0,
    )

    if len(optimized_weights) != test_returns.shape[1]:
        raise ValueError(
            "Optimized weight count does not match test assets."
        )

    equal_weights = np.repeat(
        1.0 / test_returns.shape[1],
        test_returns.shape[1],
    )

    optimized_daily_returns = (
        test_returns @ optimized_weights
    )

    equal_weight_daily_returns = (
        test_returns @ equal_weights
    )

    results = {
        "Optimized_Max_Sharpe": calculate_backtest_metrics(
            optimized_daily_returns,
            benchmark_returns,
            risk_free_rate,
        ),
        "Equal_Weight": calculate_backtest_metrics(
            equal_weight_daily_returns,
            benchmark_returns,
            risk_free_rate,
        ),
        "Benchmark_Buy_Hold": calculate_backtest_metrics(
            benchmark_returns,
            benchmark_returns,
            risk_free_rate,
        ),
    }

    results_df = pd.DataFrame(results).T

    results_df.to_csv(
        REPORT_DIR / "portfolio_backtest_metrics.csv"
    )

    equity_curves = pd.DataFrame(
        {
            "Optimized_Max_Sharpe": (
                1 + optimized_daily_returns
            ).cumprod(),
            "Equal_Weight": (
                1 + equal_weight_daily_returns
            ).cumprod(),
            "Benchmark_Buy_Hold": (
                1 + benchmark_returns
            ).cumprod(),
        },
        index=test_returns.index,
    )

    equity_curves.to_csv(
        REPORT_DIR / "portfolio_equity_curves.csv"
    )

    return results_df, equity_curves


# ---------------------------------------------------------
# 12. Main execution
# ---------------------------------------------------------

def main():
    print("=" * 60)
    print("PORTFOLIO OPTIMIZATION SYSTEM")
    print("=" * 60)

    (
        tickers,
        benchmark,
        risk_free_rate,
        max_weight,
    ) = load_config()

    print(f"Assets: {tickers}")
    print(f"Benchmark: {benchmark}")
    print(f"Risk-free rate: {risk_free_rate:.2%}")
    print(f"Maximum asset weight: {max_weight:.2%}")

    prices = load_adjusted_prices(
        tickers,
        benchmark,
    )

    asset_returns, benchmark_returns = calculate_returns(
        prices,
        tickers,
        benchmark,
    )

    # Chronological 80/20 split.
    split_index = int(len(asset_returns) * 0.80)

    train_returns = asset_returns.iloc[:split_index]
    test_returns = asset_returns.iloc[split_index:]

    test_benchmark = benchmark_returns.loc[
        test_returns.index
    ]

    print(f"\nTotal return observations: {len(asset_returns)}")
    print(f"Training observations: {len(train_returns)}")
    print(f"Testing observations: {len(test_returns)}")

    print(
        f"Training period: "
        f"{train_returns.index.min().date()} to "
        f"{train_returns.index.max().date()}"
    )

    print(
        f"Testing period: "
        f"{test_returns.index.min().date()} to "
        f"{test_returns.index.max().date()}"
    )

    # Expected daily returns estimated using training data only.
    mean_daily_returns = train_returns.mean()

    # Ledoit-Wolf covariance from training data only.
    covariance_estimator = LedoitWolf().fit(
        train_returns.values
    )

    daily_covariance = covariance_estimator.covariance_

    covariance_df = pd.DataFrame(
        daily_covariance,
        index=tickers,
        columns=tickers,
    )

    covariance_df.to_csv(
        REPORT_DIR / "ledoit_wolf_covariance.csv"
    )

    print("\nRunning Monte Carlo simulation...")

    monte_carlo_df = monte_carlo_simulation(
        mean_daily_returns,
        daily_covariance,
        risk_free_rate,
        max_weight,
        n_portfolios=MONTE_CARLO_TARGET,
    )

    print(
        f"Valid simulated portfolios: "
        f"{len(monte_carlo_df):,}"
    )

    print("\nOptimizing maximum Sharpe portfolio...")

    optimal_weights = optimize_max_sharpe(
        mean_daily_returns,
        daily_covariance,
        risk_free_rate,
        max_weight,
    )

    validate_weights(
        optimal_weights,
        max_weight,
    )

    optimal_weights_df = pd.DataFrame(
        {
            "Ticker": tickers,
            "Optimal_Weight": optimal_weights,
        }
    )

    optimal_weights_df.to_csv(
        REPORT_DIR / "optimal_portfolio_weights.csv",
        index=False,
    )

    print("\nOptimized Portfolio Weights:")
    print(
        optimal_weights_df.to_string(
            index=False,
            formatters={
                "Optimal_Weight": "{:.2%}".format
            },
        )
    )

    print("\nOptimizing minimum volatility portfolio...")

    minimum_volatility_weights = optimize_minimum_volatility(
        daily_covariance,
        max_weight,
    )

    minimum_volatility_df = pd.DataFrame(
        {
            "Ticker": tickers,
            "Minimum_Volatility_Weight": (
                minimum_volatility_weights
            ),
        }
    )

    minimum_volatility_df.to_csv(
        REPORT_DIR / "minimum_volatility_weights.csv",
        index=False,
    )

    print("\nMinimum Volatility Portfolio Weights:")
    print(
        minimum_volatility_df.to_string(
            index=False,
            formatters={
                "Minimum_Volatility_Weight": "{:.2%}".format
            },
        )
    )

    print("\nCalculating efficient frontier...")

    frontier_df = calculate_efficient_frontier(
        mean_daily_returns,
        daily_covariance,
        max_weight,
        points=50,
    )

    print(
        f"Efficient frontier portfolios: "
        f"{len(frontier_df)}"
    )

    print("\nRunning out-of-sample backtest...")

    backtest_results, equity_curves = backtest_portfolios(
        test_returns,
        test_benchmark,
        optimal_weights,
        risk_free_rate,
    )

    print("\nBACKTEST RESULTS")
    print("=" * 60)
    print(backtest_results.round(4))

    print("\nSaved outputs:")
    print(" - reports/monte_carlo_portfolios.csv")
    print(" - reports/efficient_frontier.csv")
    print(" - reports/optimal_portfolio_weights.csv")
    print(" - reports/minimum_volatility_weights.csv")
    print(" - reports/portfolio_backtest_metrics.csv")
    print(" - reports/portfolio_equity_curves.csv")
    print(" - reports/ledoit_wolf_covariance.csv")
    print(" - data/processed/portfolio_adjusted_prices.csv")
    print(" - data/processed/portfolio_daily_returns.csv")
    print(" - data/processed/portfolio_benchmark_returns.csv")

    print("\nPortfolio optimization completed successfully.")


if __name__ == "__main__":
    main()
