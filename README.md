# AI-Based Stock Market Prediction and Portfolio Optimization System

## 1. Project Overview

This project is an educational financial analytics system combining historical stock market data processing, exploratory data analysis (EDA), technical feature engineering, classical machine learning, deep learning, financial sentiment analysis, Modern Portfolio Theory (MPT), portfolio backtesting, and stock recommendation analysis.

The system studies ten US large-cap stocks and compares them with the SPY market benchmark.

It is intended for research, academic demonstration, and historical analysis. It does not guarantee future stock prices or provide personalized financial advice.

## 2. Project Objectives

- Download and clean historical OHLCV stock market data.
- Engineer technical indicators and lagged financial features.
- Explore price, return, volatility, seasonality, and statistical properties.
- Compare classical ML and DL forecasting models.
- Evaluate prediction performance against a naive zero-return baseline.
- Analyze financial news sentiment using FinBERT and VADER.
- Optimize portfolio allocations using Modern Portfolio Theory.
- Estimate portfolio risk and evaluate historical performance.
- Generate transparent educational stock recommendation outputs.
- Visualize analytics through an interactive Streamlit dashboard.
- Produce an academic project report and EDA notebook.

## 3. Technologies Used

- Python 3.11
- NumPy, Pandas, SciPy
- Statsmodels
- Scikit-learn
- TensorFlow / Keras
- XGBoost
- FinBERT and VADER
- PyPortfolioOpt and CVXPY
- Matplotlib, Seaborn, Plotly
- Streamlit
- Yahoo Finance
- Finnhub
- Jupyter Notebook
- ReportLab

## 4. Project Structure

```text
stock-ai-system/
├── config.yaml
├── requirements.txt
├── requirements-lock.txt
├── README.md
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── eda.py
│   ├── create_eda_notebook.py
│   ├── sequences.py
│   ├── financial_math.py
│   ├── models_ml.py
│   ├── models_dl.py
│   ├── sentiment.py
│   ├── portfolio.py
│   ├── recommend.py
│   └── generate_report.py
├── models/
├── notebooks/
│   └── stock_market_eda.ipynb
├── dashboard/
│   └── app.py
└── reports/
    ├── final_project_report.pdf
    ├── classical_ml_results.csv
    ├── deep_learning_results.csv
    ├── portfolio_backtest_metrics.csv
    └── stock_recommendations.csv
```

## 5. Environment Setup

Create and activate a Python virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Python 3.11 64-bit is the intended project environment.

For exact dependency versions from the development environment, use:

```powershell
pip install -r requirements-lock.txt
```

Some deep learning dependencies may require compatible Windows runtime libraries.

## 6. Configuration

Project settings are stored in `config.yaml`.

Configuration includes:

- Stock tickers
- Benchmark ticker
- Historical data start date
- Sequence length
- Train, validation, and test proportions
- Portfolio risk-free rate
- Maximum asset allocation
- Sentiment model
- Recommendation score weights
- Rebalancing threshold

Review the configuration before rerunning the pipeline.

## 7. Execution Workflow

Run commands from the project root with the virtual environment activated.

### Step 1: Download market data

```powershell
python src/ingest.py
```

### Step 2: Clean market data

```powershell
python src/clean.py
```

### Step 3: Generate technical features

```powershell
python src/features.py
```

### Step 4: Run exploratory data analysis

```powershell
python src/eda.py
```

### Step 5: Prepare time-series sequences

```powershell
python src/sequences.py
```

### Step 6: Train classical ML models

```powershell
python src/models_ml.py
```

### Step 7: Train deep learning models

```powershell
python src/models_dl.py
```

### Step 8: Run financial sentiment analysis

```powershell
python src/sentiment.py
```

### Step 9: Optimize portfolio and evaluate backtest

```powershell
python src/portfolio.py
```

### Step 10: Generate stock recommendations

```powershell
python src/recommend.py
```

### Step 11: Generate the academic report

```powershell
python src/generate_report.py
```

### Step 12: Launch Streamlit dashboard

```powershell
streamlit run dashboard/app.py
```

Stop the dashboard with Ctrl+C.

### EDA Notebook

Generate the notebook if it is missing:

```powershell
python src/create_eda_notebook.py
```

Launch it:

```powershell
jupyter notebook notebooks/stock_market_eda.ipynb
```

In Jupyter, select Kernel → Restart Kernel and Run All Cells.

Data downloads, model training, and sentiment processing can take significant time. External APIs may impose rate limits or restrict historical access.

## 8. Generated Outputs

### Data outputs

- Raw market datasets
- Cleaned stock datasets
- Engineered feature datasets
- Portfolio adjusted price history
- Portfolio daily returns
- Benchmark daily returns

### Analysis and model outputs

- Classical ML model evaluation results
- Deep learning evaluation results
- EDA summary and charts
- Data quality report
- Sentiment summary
- Portfolio covariance matrix
- Monte Carlo portfolio simulations
- Efficient frontier data
- Optimized portfolio weights
- Portfolio backtest metrics
- Portfolio equity curves
- Stock recommendation results
- Academic PDF report

Most generated analysis outputs are stored in `reports/`.

## 9. Model Evaluation

Models are evaluated using metrics such as:

- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Mean Absolute Percentage Error (MAPE)
- R-squared
- Directional Accuracy

A naive zero-return baseline is included to compare predictive performance.

MAPE may be unstable for daily stock returns close to zero. Negative R-squared and weak directional accuracy indicate that a model may not generalize well or provide a meaningful forecasting advantage.

## 10. Portfolio Analysis

The portfolio module uses historical adjusted closing prices and daily asset returns.

It includes:

- Chronological training and test split
- Historical expected return estimation
- Ledoit-Wolf covariance shrinkage
- Monte Carlo portfolio simulation
- Maximum Sharpe ratio optimization
- Minimum volatility optimization
- Efficient frontier estimation
- Long-only portfolio constraints
- Maximum 30% allocation per asset
- Out-of-sample performance comparison

The backtest compares the optimized portfolio with equal-weight investing and SPY buy-and-hold.

The current backtest applies fixed target weights to test-period daily returns. Transaction costs, slippage, and periodic rebalancing are not fully modeled.

Historical optimization can be sensitive to estimated returns and does not guarantee future portfolio performance.

## 11. Recommendation Analysis

The recommendation engine combines forecast, sentiment, and risk scores into a weighted analysis.

It generates:

- Forecast return estimates
- Forecast scores
- Sentiment scores
- Risk scores
- Combined recommendation scores
- Buy, Hold, or Sell classifications
- Target weight and rebalancing analysis

Current portfolio holdings must be supplied separately for meaningful holdings-based rebalancing. Empty holdings templates do not represent an actual investment portfolio.

Recommendations are analytical outputs for educational use only.

## 12. Known Limitations

- Stock returns are noisy and difficult to predict reliably.
- Some ML and DL models may not outperform the naive baseline.
- News sentiment coverage may be incomplete.
- Sentiment improvement over baseline forecasts requires further experimental validation.
- Historical portfolio optimization may overfit past market behavior.
- Transaction costs, slippage, and periodic rebalancing are not fully represented.
- External market data and news APIs may have limitations.
- Historical results do not guarantee future performance.

## 13. Disclaimer

This project is for educational and analytical purposes only. It is not investment advice, a guarantee of market performance, or a recommendation to buy or sell any security.

Users should conduct independent research and consult a qualified financial professional before making investment decisions.
