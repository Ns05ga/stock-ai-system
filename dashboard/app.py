
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import yaml


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

st.set_page_config(
    page_title="AI Stock Market Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_config():
    with open(ROOT / "config.yaml", "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


@st.cache_data
def load_price_data(ticker):
    file_path = DATA_DIR / f"{ticker}_clean.parquet"

    if not file_path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(file_path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")

    df = df.sort_index()

    return df


@st.cache_data
def load_feature_data(ticker):
    file_path = DATA_DIR / f"{ticker}_features.parquet"

    if not file_path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(file_path)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.set_index("Date")

    return df.sort_index()


@st.cache_data
def load_csv_report(filename):
    file_path = REPORT_DIR / filename

    if file_path.exists():
        return pd.read_csv(file_path)

    return pd.DataFrame()


@st.cache_data
def load_sentiment_data():
    file_path = DATA_DIR / "sentiment_daily.parquet"

    if file_path.exists():
        return pd.read_parquet(file_path)

    return pd.DataFrame()


# =========================================================
# SIDEBAR
# =========================================================

config = load_config()

tickers = config["data"]["tickers"]
benchmark = config["data"]["benchmark"]

st.sidebar.title("📊 Stock AI System")

selected_ticker = st.sidebar.selectbox(
    "Select Stock",
    tickers,
    index=0,
)

selected_horizon = st.sidebar.selectbox(
    "Forecast Horizon",
    ["1 Day", "5 Days", "10 Days", "21 Days"],
)

risk_free_rate = st.sidebar.number_input(
    "Risk-Free Rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=float(config["portfolio"]["risk_free_rate"] * 100),
    step=0.25,
)

st.sidebar.caption(
    "Educational research dashboard. "
    "Not financial advice."
)


# =========================================================
# LOAD CURRENT DATA
# =========================================================

prices = load_price_data(selected_ticker)
features = load_feature_data(selected_ticker)

recommendations = load_csv_report(
    "stock_recommendations.csv"
)

portfolio_weights = load_csv_report(
    "optimal_portfolio_weights.csv"
)

portfolio_metrics = load_csv_report(
    "portfolio_backtest_metrics.csv"
)

equity_curves = load_csv_report(
    "portfolio_equity_curves.csv"
)

model_results = load_csv_report(
    "classical_ml_results.csv"
)

frontier = load_csv_report(
    "efficient_frontier.csv"
)

sentiment_data = load_sentiment_data()


# =========================================================
# TITLE
# =========================================================

st.title("📈 AI-Based Stock Market Prediction & Portfolio Optimization")

st.markdown(
    """
    **Stock Intelligence Dashboard**

    Historical market analysis, machine learning, financial news sentiment,
    portfolio optimization, and risk analytics.
    """
)

st.divider()


# =========================================================
# DASHBOARD NAVIGATION
# =========================================================

tabs = st.tabs(
    [
        "Overview",
        "Price & Prediction",
        "Model Comparison",
        "Portfolio Analytics",
        "Risk Dashboard",
        "Sentiment Timeline",
        "Recommendations",
    ]
)


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.header("Market Overview")

    if not prices.empty and "Adj Close" in prices.columns:

        latest_price = prices["Adj Close"].iloc[-1]

        previous_price = prices["Adj Close"].iloc[-2]

        daily_change = (
            latest_price / previous_price - 1
        ) * 100

        total_return = (
            prices["Adj Close"].iloc[-1]
            / prices["Adj Close"].iloc[0]
            - 1
        ) * 100

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Latest Adjusted Price",
            f"${latest_price:,.2f}",
        )

        col2.metric(
            "Daily Change",
            f"{daily_change:.2f}%",
        )

        col3.metric(
            "Historical Return",
            f"{total_return:.2f}%",
        )

        col4.metric(
            "Selected Stock",
            selected_ticker,
        )

        st.subheader("Historical Market Performance")

        fig = px.line(
            prices,
            y="Adj Close",
            title=f"{selected_ticker} Adjusted Closing Price",
        )

        fig.update_layout(
            xaxis_title="Date",
            yaxis_title="Adjusted Price",
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Price data unavailable.")

    st.subheader("System Status")

    modules = {
        "Market Data": (DATA_DIR / f"{selected_ticker}_clean.parquet").exists(),
        "Feature Engineering": (DATA_DIR / f"{selected_ticker}_features.parquet").exists(),
        "Portfolio Optimization": (REPORT_DIR / "optimal_portfolio_weights.csv").exists(),
        "Sentiment Analysis": (DATA_DIR / "sentiment_daily.parquet").exists(),
        "Recommendations": (REPORT_DIR / "stock_recommendations.csv").exists(),
    }

    status_df = pd.DataFrame(
        {
            "Module": list(modules.keys()),
            "Available": [
                "Ready" if value else "Not Generated"
                for value in modules.values()
            ],
        }
    )

    st.dataframe(status_df, use_container_width=True)


# =========================================================
# TAB 2: PRICE & PREDICTION
# =========================================================

with tabs[1]:

    st.header("Price Analysis & Forecasting")

    if not prices.empty:

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=prices.index,
                y=prices["Adj Close"],
                mode="lines",
                name="Adjusted Close",
            )
        )

        if "SMA_20" in features.columns:
            fig.add_trace(
                go.Scatter(
                    x=features.index,
                    y=features["SMA_20"],
                    mode="lines",
                    name="SMA 20",
                )
            )

        if "SMA_50" in features.columns:
            fig.add_trace(
                go.Scatter(
                    x=features.index,
                    y=features["SMA_50"],
                    mode="lines",
                    name="SMA 50",
                )
            )

        fig.update_layout(
            title=f"{selected_ticker} Price and Moving Averages",
            xaxis_title="Date",
            yaxis_title="Price",
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Forecast Output")

        st.info(
            "Forecast horizon selected: "
            f"{selected_horizon}"
        )

        st.warning(
            "A verified ticker-level forecast export is not yet connected. "
            "This panel currently displays historical price analysis, "
            "not a live prediction."
        )

    else:
        st.warning("Price data unavailable.")


# =========================================================
# TAB 3: MODEL COMPARISON
# =========================================================

with tabs[2]:

    st.header("Machine Learning Model Comparison")

    if not model_results.empty:

        st.dataframe(
            model_results,
            use_container_width=True,
        )

        numeric_columns = model_results.select_dtypes(
            include=np.number
        ).columns.tolist()

        if "MAE" in model_results.columns:
            fig = px.bar(
                model_results,
                x=model_results.columns[0],
                y="MAE",
                title="Model MAE Comparison",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        if "RMSE" in model_results.columns:
            fig = px.bar(
                model_results,
                x=model_results.columns[0],
                y="RMSE",
                title="Model RMSE Comparison",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    else:
        st.warning(
            "Model evaluation results not generated yet. "
            "Run src/models_ml.py."
        )


# =========================================================
# TAB 4: PORTFOLIO ANALYTICS
# =========================================================

with tabs[3]:

    st.header("Portfolio Optimization")

    if not portfolio_weights.empty:

        st.subheader("Optimized Asset Allocation")

        fig = px.pie(
            portfolio_weights,
            names="Ticker",
            values="Optimal_Weight",
            title="Maximum Sharpe Ratio Portfolio",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.dataframe(
            portfolio_weights,
            use_container_width=True,
        )

    else:
        st.warning(
            "Portfolio weights unavailable. "
            "Run src/portfolio.py."
        )

    st.subheader("Efficient Frontier")

    if not frontier.empty:

        fig = px.scatter(
            frontier,
            x="Annual_Volatility",
            y="Annual_Return",
            title="Efficient Frontier",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    else:
        st.warning("Efficient frontier data unavailable.")

    st.subheader("Portfolio Backtest")

    if not equity_curves.empty:
        numeric_equity_curves = equity_curves.select_dtypes(
            include="number"
        )

        if not numeric_equity_curves.empty:
            fig = px.line(
                numeric_equity_curves,
                title="Portfolio Growth During Test Period",
            )

            fig.update_layout(
                xaxis_title="Trading Days",
                yaxis_title="Portfolio Value (Growth of $1)",
                legend_title="Portfolio Strategy",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )
        else:
            st.warning("Portfolio backtest has no numeric equity-curve data.")
    else:
        st.warning("Portfolio equity-curve data unavailable.")

    if not portfolio_metrics.empty:

        st.dataframe(
            portfolio_metrics,
            use_container_width=True,
        )


# =========================================================
# TAB 5: RISK DASHBOARD
# =========================================================

with tabs[4]:

    st.header("Risk Analytics")

    if not portfolio_metrics.empty:

        st.dataframe(
            portfolio_metrics,
            use_container_width=True,
        )

        metric_columns = [
            "Sharpe_Ratio",
            "Sortino_Ratio",
            "Annualized_Volatility",
            "Beta",
            "Maximum_Drawdown",
        ]

        available_columns = [
            column
            for column in metric_columns
            if column in portfolio_metrics.columns
        ]

        if available_columns:

            st.subheader("Risk Metric Comparison")

            st.bar_chart(
                portfolio_metrics[available_columns]
            )

    else:
        st.warning(
            "Risk metrics unavailable. "
            "Run src/portfolio.py."
        )

    if not prices.empty:

        returns = prices["Adj Close"].pct_change()

        rolling_volatility = (
            returns.rolling(21).std() * np.sqrt(252)
        )

        fig = px.line(
            rolling_volatility,
            title=f"{selected_ticker} Rolling 21-Day Annualized Volatility",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )


# =========================================================
# TAB 6: SENTIMENT TIMELINE
# =========================================================

with tabs[5]:

    st.header("Financial News Sentiment")

    if not sentiment_data.empty:

        if "ticker" in sentiment_data.columns:

            ticker_sentiment = sentiment_data[
                sentiment_data["ticker"].astype(str).str.upper()
                == selected_ticker
            ]

        else:
            ticker_sentiment = sentiment_data

        st.dataframe(
            ticker_sentiment,
            use_container_width=True,
        )

        score_columns = [
            column
            for column in [
                "finbert_sentiment",
                "finbert_score",
                "sentiment_score",
                "compound",
            ]
            if column in ticker_sentiment.columns
        ]

        date_column = next(
            (
                column
                for column in ["date", "Date"]
                if column in ticker_sentiment.columns
            ),
            None,
        )

        if score_columns and date_column:

            fig = px.line(
                ticker_sentiment,
                x=date_column,
                y=score_columns[0],
                title=f"{selected_ticker} News Sentiment",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    else:
        st.warning(
            "Sentiment data unavailable. "
            "Run src/sentiment.py."
        )


# =========================================================
# TAB 7: RECOMMENDATIONS
# =========================================================

with tabs[6]:

    st.header("AI Stock Recommendations")

    if not recommendations.empty:

        if "Unnamed: 0" in recommendations.columns:
            recommendations = recommendations.rename(
                columns={"Unnamed: 0": "Ticker"}
            )

        if "Ticker" in recommendations.columns:

            selected_recommendation = recommendations[
                recommendations["Ticker"].astype(str).str.upper()
                == selected_ticker
            ]

            st.subheader(
                f"Recommendation for {selected_ticker}"
            )

            st.dataframe(
                selected_recommendation,
                use_container_width=True,
            )

        st.subheader("All Stock Recommendations")

        st.dataframe(
            recommendations,
            use_container_width=True,
        )

        if "Recommendation" in recommendations.columns:

            recommendation_counts = (
                recommendations["Recommendation"]
                .value_counts()
                .reset_index()
            )

            recommendation_counts.columns = [
                "Recommendation",
                "Count",
            ]

            fig = px.bar(
                recommendation_counts,
                x="Recommendation",
                y="Count",
                title="BUY / HOLD / SELL Distribution",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        if "Rebalance_Required" in recommendations.columns:

            rebalance = recommendations[
                recommendations["Rebalance_Required"] == True
            ]

            st.subheader("Rebalancing Alerts")

            if not rebalance.empty:

                st.warning(
                    "Allocation drift exceeded the configured threshold."
                )

                st.dataframe(
                    rebalance,
                    use_container_width=True,
                )

            else:

                st.success(
                    "No rebalancing alerts based on current holdings data."
                )

    else:
        st.warning(
            "Recommendations unavailable. "
            "Run src/recommend.py."
        )


# =========================================================
# FOOTER
# =========================================================

st.divider()

st.caption(
    "AI-Based Stock Market Prediction & Portfolio Optimization System | "
    "Academic Capstone | Educational Use Only | Not Financial Advice"
)
