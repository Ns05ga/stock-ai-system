
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Table,
    TableStyle,
    Image,
)

warnings.filterwarnings("ignore")

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

OUTPUT_PDF = REPORTS / "final_project_report.pdf"

CSV_FILES = {
    "classical_ml": REPORTS / "classical_ml_results.csv",
    "deep_learning": REPORTS / "deep_learning_results.csv",
    "eda": REPORTS / "eda_summary.csv",
    "data_quality": REPORTS / "data_quality_report.csv",
    "sentiment": REPORTS / "sentiment_summary.csv",
    "gradient_descent": REPORTS / "gradient_descent_comparison.csv",
    "sentiment_impact": REPORTS / "sentiment_impact_results.csv",
    "portfolio": REPORTS / "portfolio_backtest_metrics.csv",
    "weights": REPORTS / "optimal_portfolio_weights.csv",
    "recommendations": REPORTS / "stock_recommendations.csv",
    "daily_returns": REPORTS / "daily_returns.csv",
    "frontier": REPORTS / "efficient_frontier.csv",
    "monte_carlo": REPORTS / "monte_carlo_portfolios.csv",
}

CHART_DIR = REPORTS / "report_charts"
CHART_DIR.mkdir(exist_ok=True)

# ============================================================
# LOAD ACTUAL PROJECT RESULTS
# ============================================================

def load_csv(name):
    path = CSV_FILES.get(name)

    if path is None or not path.exists():
        print(f"[WARNING] Missing CSV: {name}")
        return pd.DataFrame()

    try:
        df = pd.read_csv(path)
        print(f"[OK] Loaded {path.name}: {df.shape}")
        return df
    except Exception as exc:
        print(f"[WARNING] Could not read {path.name}: {exc}")
        return pd.DataFrame()


DATA = {name: load_csv(name) for name in CSV_FILES}


def clean_text(value):
    if pd.isna(value):
        return "N/A"

    if isinstance(value, (float, np.floating)):
        return f"{value:.4f}"

    return str(value)


def find_column(df, possible_names):
    if df.empty:
        return None

    lower_map = {str(col).lower(): col for col in df.columns}

    for name in possible_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]

    for col in df.columns:
        for name in possible_names:
            if name.lower() in str(col).lower():
                return col

    return None


def numeric_columns(df):
    if df.empty:
        return []

    return list(df.select_dtypes(include=np.number).columns)


# ============================================================
# CHART GENERATION
# ============================================================

def save_chart(fig, filename):
    path = CHART_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


def create_eda_chart():
    df = DATA["eda"]

    ticker_col = find_column(df, ["Ticker", "Symbol"])
    std_col = find_column(
        df,
        ["std_daily_return", "Daily_Return_Std", "Return_Std", "Volatility"]
    )
    mean_col = find_column(
        df,
        ["mean_daily_return", "Mean_Return", "Average_Daily_Return"]
    )

    if df.empty or not ticker_col or not std_col:
        return None

    plot_df = df[[ticker_col, std_col]].copy()
    plot_df[std_col] = pd.to_numeric(plot_df[std_col], errors="coerce")
    plot_df = plot_df.dropna().sort_values(std_col)

    if plot_df.empty:
        return None

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(plot_df[ticker_col].astype(str), plot_df[std_col])
    ax.set_title("Daily Return Volatility by Ticker")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Standard Deviation of Daily Returns")
    ax.tick_params(axis="x", rotation=45)

    return save_chart(fig, "eda_volatility.png")


def create_ml_chart():
    df = DATA["classical_ml"]

    model_col = find_column(df, ["Model", "Model_Name"])
    metric_col = find_column(df, ["MAE", "RMSE"])

    if df.empty or not model_col or not metric_col:
        return None

    plot_df = df.copy()
    plot_df[metric_col] = pd.to_numeric(
        plot_df[metric_col], errors="coerce"
    )
    plot_df = plot_df.dropna(subset=[metric_col])

    if plot_df.empty:
        return None

    summary = plot_df.groupby(model_col)[metric_col].mean().sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary.index.astype(str), summary.values)
    ax.set_title(f"Average Classical ML {metric_col}")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric_col)
    ax.tick_params(axis="x", rotation=35)

    return save_chart(fig, "classical_ml_comparison.png")


def create_dl_chart():
    df = DATA["deep_learning"]

    model_col = find_column(df, ["Model", "Model_Name"])
    metric_col = find_column(df, ["MAE", "RMSE"])

    if df.empty or not model_col or not metric_col:
        return None

    plot_df = df.copy()
    plot_df[metric_col] = pd.to_numeric(
        plot_df[metric_col], errors="coerce"
    )
    plot_df = plot_df.dropna(subset=[metric_col])

    if plot_df.empty:
        return None

    summary = plot_df.groupby(model_col)[metric_col].mean().sort_values()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(summary.index.astype(str), summary.values)
    ax.set_title(f"Average Deep Learning {metric_col}")
    ax.set_xlabel("Model")
    ax.set_ylabel(metric_col)
    ax.tick_params(axis="x", rotation=35)

    return save_chart(fig, "deep_learning_comparison.png")



def create_portfolio_chart():
    df = DATA["portfolio"].copy()

    if df.empty:
        print("[WARNING] Portfolio CSV is empty.")
        return None

    strategy_col = find_column(
        df,
        ["Strategy", "Portfolio", "Model", "Portfolio_Name", "Unnamed: 0"]
    )

    return_col = find_column(
        df,
        ["Total_Return", "Total Return", "Cumulative_Return"]
    )

    if not strategy_col or not return_col:
        print("[WARNING] Could not detect portfolio strategy or return columns.")
        print("Available columns:", df.columns.tolist())
        return None

    plot_df = df[[strategy_col, return_col]].copy()

    plot_df[return_col] = pd.to_numeric(
        plot_df[return_col],
        errors="coerce"
    )

    plot_df = plot_df.dropna(subset=[return_col])

    if plot_df.empty:
        print("[WARNING] No valid portfolio returns found.")
        return None

    plot_df[return_col] = plot_df[return_col] * 100

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(
        plot_df[strategy_col].astype(str),
        plot_df[return_col]
    )

    ax.set_title("Portfolio Backtest Total Returns")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Total Return (%)")
    ax.tick_params(axis="x", rotation=20)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    print("[OK] Portfolio return chart generated.")

    return save_chart(fig, "portfolio_returns.png")


CHARTS = {
    "eda": create_eda_chart(),
    "classical_ml": create_ml_chart(),
    "deep_learning": create_dl_chart(),
    "portfolio": create_portfolio_chart(),
}


# ============================================================
# REPORT STYLES
# ============================================================

styles = getSampleStyleSheet()

styles.add(
    ParagraphStyle(
        name="CoverTitle",
        parent=styles["Title"],
        fontSize=23,
        leading=30,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#163A5F"),
        spaceAfter=25,
    )
)

styles.add(
    ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading1"],
        fontSize=16,
        leading=21,
        textColor=colors.HexColor("#163A5F"),
        spaceBefore=8,
        spaceAfter=12,
    )
)

styles.add(
    ParagraphStyle(
        name="SubHeading",
        parent=styles["Heading2"],
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#245B85"),
        spaceBefore=8,
        spaceAfter=7,
    )
)

styles.add(
    ParagraphStyle(
        name="BodyCustom",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=15,
        spaceAfter=9,
    )
)

styles.add(
    ParagraphStyle(
        name="SmallCustom",
        parent=styles["BodyText"],
        fontSize=7.5,
        leading=10,
    )
)


# ============================================================
# REPORT HELPERS
# ============================================================

story = []


def add_title(text):
    story.append(Paragraph(text, styles["SectionHeading"]))
    story.append(Spacer(1, 0.2 * cm))


def add_body(text):
    story.append(Paragraph(text, styles["BodyCustom"]))


def add_bullets(items):
    for item in items:
        story.append(
            Paragraph(
                f"&bull; {item}",
                styles["BodyCustom"]
            )
        )


def add_table(df, max_rows=18, max_cols=8):
    if df is None or df.empty:
        add_body("No corresponding result CSV was available.")
        return

    display_df = df.copy()

    if len(display_df) > max_rows:
        display_df = display_df.head(max_rows)

    if len(display_df.columns) > max_cols:
        display_df = display_df.iloc[:, :max_cols]

    data = [
        [clean_text(col) for col in display_df.columns]
    ]

    for _, row in display_df.iterrows():
        data.append([clean_text(value) for value in row.values])

    table = Table(
        data,
        repeatRows=1,
        hAlign="LEFT",
    )

    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 6.5),
                ("LEADING", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.3, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                    colors.white,
                    colors.HexColor("#EDF3F8")
                ]),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )

    story.append(table)
    story.append(Spacer(1, 0.3 * cm))


def add_chart(chart_path):
    if chart_path and Path(chart_path).exists():
        story.append(
            Image(
                str(chart_path),
                width=16 * cm,
                height=9 * cm,
            )
        )
        story.append(Spacer(1, 0.3 * cm))
    else:
        add_body("Chart unavailable because required result columns were not found.")


def add_page_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)

    canvas.drawString(
        2 * cm,
        1.2 * cm,
        "AI-Based Stock Market Prediction and Portfolio Optimization"
    )

    canvas.drawRightString(
        A4[0] - 2 * cm,
        1.2 * cm,
        f"Page {doc.page}"
    )

    canvas.restoreState()


# ============================================================
# PAGE 1: COVER
# ============================================================

story.append(Spacer(1, 3 * cm))

story.append(
    Paragraph(
        "AI-Based Stock Market Prediction<br/>"
        "and Portfolio Optimization System",
        styles["CoverTitle"],
    )
)

story.append(
    Paragraph(
        "Project Report",
        ParagraphStyle(
            "CoverSubtitle",
            parent=styles["BodyCustom"],
            fontSize=17,
            alignment=TA_CENTER,
        ),
    )
)

story.append(Spacer(1, 2 * cm))

story.append(
    Paragraph(
        "Machine Learning | Deep Learning | Sentiment Analysis | "
        "Portfolio Optimization",
        ParagraphStyle(
            "CoverLine",
            parent=styles["BodyCustom"],
            alignment=TA_CENTER,
            fontSize=11,
        ),
    )
)

story.append(Spacer(1, 4 * cm))

story.append(
    Paragraph(
        "This report is generated from the project's saved experimental "
        "results and evaluation files.",
        ParagraphStyle(
            "CoverNote",
            parent=styles["BodyCustom"],
            alignment=TA_CENTER,
        ),
    )
)

story.append(PageBreak())


# ============================================================
# PAGE 2: ABSTRACT
# ============================================================

add_title("Abstract")

add_body(
    "This project investigates the use of artificial intelligence and "
    "quantitative finance techniques for stock market analysis, forecasting, "
    "and portfolio construction. The system combines historical market data, "
    "technical indicators, classical machine learning, deep learning, "
    "sentiment analysis, and Modern Portfolio Theory."
)

add_body(
    "The workflow includes market data collection, cleaning, exploratory "
    "analysis, feature engineering, chronological model evaluation, portfolio "
    "optimization, and generation of stock recommendations. The experiments "
    "are designed to compare forecasting methods against a simple baseline "
    "and evaluate portfolio strategies using historical test-period data."
)

add_body(
    "Financial markets are noisy and non-stationary. Consequently, a model "
    "with lower error on a particular historical sample does not guarantee "
    "future profitability. The report emphasizes measurable experimental "
    "results, data quality, risk, reproducibility, and limitations rather "
    "than assuming that complex models necessarily outperform simpler ones."
)

add_title("Project Objectives")

add_bullets(
    [
        "Collect and preprocess historical stock market data.",
        "Generate technical indicators and predictive features.",
        "Analyze price and return distributions and market behavior.",
        "Compare classical machine learning and deep learning models.",
        "Investigate sentiment information as an additional market feature.",
        "Construct and evaluate portfolios using risk-return measures.",
        "Produce transparent outputs and communicate model limitations.",
    ]
)

story.append(PageBreak())


# ============================================================
# PAGE 3: SYSTEM ARCHITECTURE
# ============================================================

add_title("System Architecture and Workflow")

add_body(
    "The project is organized as a modular pipeline. Each stage produces "
    "artifacts that can be inspected and reused by later stages. The "
    "architecture separates raw data, processed data, source code, trained "
    "models, notebooks, dashboard components, and generated reports."
)

add_title("Pipeline Stages")

add_bullets(
    [
        "Data ingestion: download or retrieve historical market observations.",
        "Data cleaning: validate dates, prices, volume, and OHLC relationships.",
        "Feature engineering: derive returns, momentum, trend, and volatility indicators.",
        "Exploratory data analysis: examine distributions, stationarity, and correlations.",
        "Sequence preparation: construct chronological train, validation, and test datasets.",
        "Model training: train classical ML and deep learning forecasting models.",
        "Sentiment processing: calculate sentiment features from available news data.",
        "Portfolio analysis: estimate risk and return and construct candidate allocations.",
        "Recommendation generation: combine available model and portfolio outputs.",
        "Reporting: summarize results and document limitations.",
    ]
)

add_title("Reproducibility")

add_body(
    "The project configuration defines the ticker universe, date range, "
    "sequence length, split proportions, random seed, portfolio constraints, "
    "and recommendation parameters. These settings provide a consistent "
    "starting point for reproducing experiments. Exact reproducibility still "
    "depends on data-provider changes, software versions, and whether all "
    "external sources remain available."
)

story.append(PageBreak())


# ============================================================
# PAGE 4: DATASET AND DATA QUALITY
# ============================================================

add_title("Dataset and Data Quality")

add_body(
    "The configured stock universe includes AAPL, MSFT, GOOGL, AMZN, NVDA, "
    "META, JPM, JNJ, XOM, and WMT, with SPY used as a benchmark. The project "
    "uses historical market observations and adjusted closing prices for "
    "return calculations where available."
)

add_title("Data Quality Report")

add_body(
    "The table below is loaded from the project's actual data-quality report. "
    "It provides an audit trail for row counts, missing observations, "
    "duplicates, cleaning operations, and any recorded quality flags."
)

add_table(DATA["data_quality"], max_rows=15, max_cols=8)

add_body(
    "A clean dataset is necessary but does not guarantee unbiased forecasting. "
    "Data-provider adjustments, survivorship bias, historical corporate "
    "events, and differences in information availability can still affect "
    "experimental conclusions."
)

story.append(PageBreak())


# ============================================================
# PAGE 5: EXPLORATORY DATA ANALYSIS
# ============================================================

add_title("Exploratory Data Analysis")

add_body(
    "Exploratory data analysis is used to understand the behavior of prices "
    "and returns before model training. Relevant statistics include mean "
    "daily return, return standard deviation, skewness, excess kurtosis, "
    "and Augmented Dickey-Fuller test p-values."
)

add_body(
    "Price levels and daily returns have different statistical properties. "
    "Price series may exhibit non-stationary behavior, while returns are "
    "often closer to stationary, although their volatility and distributions "
    "can still change over time."
)

add_title("EDA Summary")

add_table(DATA["eda"], max_rows=15, max_cols=8)

add_title("Daily Return Volatility")

add_chart(CHARTS["eda"])

add_body(
    "Volatility is a measure of return variability, not a direct measure of "
    "expected loss. Higher volatility may indicate greater uncertainty, "
    "but it does not by itself identify whether a stock will rise or fall."
)

story.append(PageBreak())


# ============================================================
# PAGE 6: FEATURE ENGINEERING
# ============================================================

add_title("Feature Engineering")

add_body(
    "The feature-engineering module derives numerical predictors from "
    "historical market data. These features are intended to represent "
    "trend, momentum, volatility, trading activity, and calendar effects."
)

add_title("Feature Families")

add_bullets(
    [
        "Returns: daily and lagged percentage changes.",
        "Trend: simple moving averages and exponential moving averages.",
        "Momentum: MACD, rate of change, and related indicators.",
        "Oscillators: RSI and stochastic indicators.",
        "Volatility: rolling return volatility and Average True Range.",
        "Price bands: Bollinger Band features.",
        "Volume: volume-based indicators and activity changes.",
        "Calendar: day, month, and other time-derived variables.",
        "Sequence features: historical windows used by recurrent and attention models.",
    ]
)

add_title("Leakage Prevention")

add_body(
    "Predictive features must use only information available at the forecast "
    "time. The target is based on a future return, while scaling parameters "
    "are estimated using the training period. Train, validation, and test "
    "periods are kept chronological rather than randomly shuffled."
)

add_body(
    "A remaining concern in time-series research is subtle leakage through "
    "feature construction, data revisions, or model-selection decisions. "
    "All reported performance should therefore be interpreted in the context "
    "of the specific split and preprocessing implementation."
)

story.append(PageBreak())


# ============================================================
# PAGE 7: CLASSICAL MACHINE LEARNING
# ============================================================

add_title("Classical Machine Learning Experiments")

add_body(
    "Classical machine learning provides a set of relatively interpretable "
    "and computationally practical forecasting methods. The project evaluates "
    "linear regression, Ridge regression, Random Forest, Support Vector "
    "Regression, and XGBoost, along with a zero-return baseline."
)

add_title("Model Comparison Results")

add_table(DATA["classical_ml"], max_rows=20, max_cols=8)

add_title("Aggregate Error Comparison")

add_chart(CHARTS["classical_ml"])

add_body(
    "Models are compared using the metrics recorded in the results CSV. "
    "MAE and RMSE measure forecast error, while R-squared describes the "
    "proportion of target variance explained relative to a constant-mean "
    "reference. Directional accuracy measures the frequency of correctly "
    "predicting the sign of the return."
)

add_body(
    "MAPE can be unstable for financial returns near zero because the "
    "percentage denominator becomes very small. It should not be used as "
    "the primary performance criterion for daily-return forecasting."
)

story.append(PageBreak())


# ============================================================
# PAGE 8: DEEP LEARNING
# ============================================================

add_title("Deep Learning Experiments")

add_body(
    "Deep learning models can represent nonlinear relationships and "
    "dependencies across sequences of observations. The project evaluates "
    "Long Short-Term Memory networks, Gated Recurrent Units, Bidirectional "
    "LSTM networks, and a Transformer-based architecture."
)

add_title("Deep Learning Results")

add_table(DATA["deep_learning"], max_rows=20, max_cols=8)

add_title("Aggregate Error Comparison")

add_chart(CHARTS["deep_learning"])

add_body(
    "The deep learning models are assessed using the same general forecasting "
    "metrics as the classical methods. A more complex architecture is not "
    "automatically superior: financial return targets are noisy, and "
    "performance can be sensitive to the training window, hyperparameters, "
    "regularization, and random initialization."
)

add_body(
    "The results should be compared with simple baselines and with the "
    "classical models under consistent chronological evaluation. Negative "
    "test R-squared values indicate that the model performed worse than "
    "predicting the test target mean under that metric."
)

story.append(PageBreak())


# ============================================================
# PAGE 9: SENTIMENT ANALYSIS
# ============================================================

add_title("Financial News Sentiment Analysis")

add_body(
    "Sentiment analysis attempts to extract information about market tone "
    "from financial news text. The project includes a sentiment-processing "
    "stage intended to associate news observations with ticker-level "
    "sentiment features."
)

add_title("Sentiment Data Summary")

add_table(DATA["sentiment"], max_rows=15, max_cols=8)

add_title("Interpretation")

add_bullets(
    [
        "News coverage can differ substantially across companies and dates.",
        "Sentiment scores are model-dependent and may disagree across methods.",
        "News timestamps and market trading hours matter when aligning features.",
        "Sparse coverage can make sentiment estimates unreliable.",
        "News sentiment should be evaluated against a model without sentiment.",
        "Sentiment correlation alone does not demonstrate predictive value.",
    ]
)

add_body(
    "A controlled with-versus-without-sentiment forecasting experiment is "
    "required before concluding that sentiment improves out-of-sample "
    "performance. Coverage limitations and provider restrictions should be "
    "reported alongside any observed effect."
)

story.append(PageBreak())

# 9A. EXPERIMENTAL ANALYSIS
story.append(PageBreak())
add_title("Experimental Analysis")

add_body(
    "A manual batch gradient descent experiment was conducted and compared "
    "with Scikit-learn Ordinary Least Squares regression. Both methods "
    "produced nearly identical test results across the selected stocks, "
    "confirming that the manual implementation closely matches the "
    "standard regression solution. However, test R2 values were mostly "
    "negative or close to zero, indicating limited predictive power "
    "for next-day stock returns."
)

add_body(
    "A sentiment impact experiment was also conducted to evaluate whether "
    "news sentiment improves next-day stock return prediction. The experiment "
    "could not produce reliable comparative results because the matched "
    "sentiment and technical feature dataset contained insufficient samples "
    "for the required training and testing splits. Therefore, no claim is "
    "made that sentiment improves predictive performance. More historical "
    "news coverage and larger matched datasets are required."
)

if DATA.get("gradient_descent") is not None:
    add_body("Manual Gradient Descent vs Scikit-learn OLS Results:")
    add_table(DATA["gradient_descent"], max_rows=12, max_cols=6)

if DATA.get("sentiment_impact") is not None:
    add_body("Sentiment Impact Experiment Data Coverage:")
    add_table(DATA["sentiment_impact"], max_rows=10, max_cols=5)


# ============================================================
# PAGE 10: PORTFOLIO OPTIMIZATION
# ============================================================

add_title("Portfolio Optimization")

add_body(
    "Portfolio optimization combines estimates of expected returns and "
    "covariance to construct allocations that balance risk and return. "
    "The project uses historical asset returns to estimate portfolio "
    "statistics and explore candidate allocations."
)

add_title("Optimization Framework")

add_bullets(
    [
        "Expected return: estimated from historical daily returns.",
        "Risk: estimated from the covariance matrix of asset returns.",
        "Sharpe ratio: excess return relative to volatility.",
        "Constraints: long-only portfolio and maximum 30% allocation per asset.",
        "Monte Carlo sampling: evaluate many candidate weight combinations.",
        "Efficient frontier: examine portfolios with different risk-return profiles.",
        "Maximum Sharpe portfolio: select an allocation with a high estimated risk-adjusted return.",
    ]
)

add_title("Optimal Portfolio Weights")

add_table(DATA["weights"], max_rows=15, max_cols=6)

add_title("Efficient Frontier Data")

add_table(DATA["frontier"], max_rows=12, max_cols=6)

add_body(
    "Optimization results are sensitive to expected-return estimates. "
    "Historical sample means can be noisy and may lead to concentrated "
    "allocations or unstable weights. The imposed weight cap limits "
    "concentration but does not eliminate estimation risk."
)

story.append(PageBreak())


# ============================================================
# PAGE 11: BACKTEST RESULTS
# ============================================================

add_title("Portfolio Backtesting and Evaluation")

add_body(
    "Portfolio strategies are evaluated on a chronological test period. "
    "The project compares an optimized portfolio with an equal-weight "
    "strategy and a benchmark buy-and-hold strategy."
)

add_title("Backtest Metrics")

add_table(DATA["portfolio"], max_rows=15, max_cols=8)

add_title("Total Return Comparison")

add_chart(CHARTS["portfolio"])

add_body(
    "Portfolio evaluation may include total return, annualized return, "
    "annualized volatility, Sharpe ratio, Sortino ratio, beta, and maximum "
    "drawdown. These metrics describe different aspects of performance "
    "and should be considered together."
)

add_body(
    "Historical backtests do not guarantee future results. Results may be "
    "affected by transaction costs, slippage, taxes, execution assumptions, "
    "and the frequency of portfolio rebalancing. Any omitted costs can "
    "overstate practical performance."
)

story.append(PageBreak())


# ============================================================
# PAGE 12: RECOMMENDATIONS
# ============================================================

add_title("Stock Recommendations and Rebalancing")

add_body(
    "The recommendation component is designed to combine forecast-related "
    "information, sentiment, and risk into a transparent stock assessment. "
    "Portfolio weights can also be compared with current holdings to identify "
    "potential allocation drift."
)

add_title("Recommendation Output")

add_table(DATA["recommendations"], max_rows=20, max_cols=8)

add_title("Recommendation Interpretation")

add_bullets(
    [
        "Forecast estimates should be traceable to trained models.",
        "Sentiment features should be supported by sufficient dated news coverage.",
        "Risk measures should be considered alongside expected return.",
        "Current holdings must be supplied to calculate meaningful weight drift.",
        "Rebalancing decisions should account for transaction costs and liquidity.",
        "A recommendation is not a guarantee of investment performance.",
    ]
)

add_body(
    "If forecast returns or holdings are unavailable, recommendation outputs "
    "may contain neutral values or incomplete drift calculations. Such "
    "outputs must not be interpreted as validated buy or sell signals."
)

story.append(PageBreak())


# ============================================================
# PAGE 13: LIMITATIONS
# ============================================================

add_title("Limitations and Failure Analysis")

add_title("Forecasting Limitations")

add_bullets(
    [
        "Daily stock returns are noisy and difficult to predict reliably.",
        "Historical relationships may change due to market regimes.",
        "Negative or near-zero R-squared values indicate limited predictive power.",
        "Directional accuracy close to random performance may not provide a trading edge.",
        "Hyperparameter tuning can overfit the validation period.",
        "Results from a single historical test period may not generalize.",
    ]
)

add_title("Data and Sentiment Limitations")

add_bullets(
    [
        "Historical data providers may revise or adjust observations.",
        "News coverage may be sparse or uneven across tickers.",
        "Sentiment models may misinterpret financial context.",
        "Timestamp alignment is important to avoid future-information leakage.",
        "Data cleaning and missing-value treatment can influence results.",
    ]
)

add_title("Portfolio Limitations")

add_bullets(
    [
        "Expected returns are estimated and inherently uncertain.",
        "Covariance can change significantly over time.",
        "Optimized weights may be sensitive to the estimation window.",
        "Backtests may omit real-world trading costs and market impact.",
        "Static allocations may not reflect practical dynamic rebalancing.",
    ]
)

add_body(
    "These limitations are central to interpreting the project honestly. "
    "A complete evaluation should report unsuccessful experiments as well "
    "as successful ones and should not present historical optimization "
    "as a guarantee of future returns."
)

story.append(PageBreak())


# ============================================================
# PAGE 14: CONCLUSION AND FUTURE WORK
# ============================================================

add_title("Conclusion")

add_body(
    "This project presents a modular framework for stock market analysis "
    "and portfolio optimization using historical financial data, technical "
    "features, machine learning, deep learning, sentiment processing, and "
    "quantitative portfolio methods."
)

add_body(
    "The workflow demonstrates how financial data can be processed, "
    "evaluated chronologically, and used to compare forecasting approaches "
    "with simple baselines. It also illustrates how portfolio risk and "
    "allocation constraints can be incorporated into a quantitative "
    "investment-analysis pipeline."
)

add_body(
    "Forecasting results should be interpreted cautiously. No model should "
    "be assumed to provide a reliable trading advantage solely because it "
    "has been trained on historical prices. A robust investment system "
    "requires independent validation, careful leakage controls, realistic "
    "trading assumptions, and ongoing monitoring."
)

add_title("Future Improvements")

add_bullets(
    [
        "Expand the walk-forward and multi-period evaluation process.",
        "Complete controlled experiments with and without sentiment features.",
        "Integrate real forecast outputs into recommendations.",
        "Add realistic transaction costs, slippage, and periodic rebalancing.",
        "Improve expected-return estimation and portfolio robustness.",
        "Add macroeconomic and market-regime features where data quality permits.",
        "Build a fully reproducible one-command workflow.",
        "Document model failures and uncertainty in the dashboard.",
    ]
)

add_title("Disclaimer")

add_body(
    "This project is intended for academic and research purposes only. "
    "It is not financial advice, and its outputs should not be used as "
    "the sole basis for investment decisions. Historical performance "
    "does not guarantee future results."
)


# ============================================================
# GENERATE PDF
# ============================================================

doc = SimpleDocTemplate(
    str(OUTPUT_PDF),
    pagesize=A4,
    rightMargin=1.8 * cm,
    leftMargin=1.8 * cm,
    topMargin=1.8 * cm,
    bottomMargin=2 * cm,
    title="AI-Based Stock Market Prediction and Portfolio Optimization System",
    author="Stock AI Project",
)

doc.build(
    story,
    onFirstPage=add_page_footer,
    onLaterPages=add_page_footer,
)

print("\n" + "=" * 60)
print("PROJECT REPORT GENERATED SUCCESSFULLY")
print("=" * 60)
print(f"PDF path: {OUTPUT_PDF}")
print(f"PDF size: {OUTPUT_PDF.stat().st_size / 1024:.2f} KB")
print(f"Charts folder: {CHART_DIR}")
print("Please open the PDF and review its content and page count.")
