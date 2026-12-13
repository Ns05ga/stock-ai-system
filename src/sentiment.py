"""
Financial News Sentiment Analysis
Project: AI-Based Stock Market Prediction & Portfolio Optimization

Data source: Finnhub Company News API
Models: FinBERT + VADER

Outputs:
  data/processed/sentiment_articles.parquet
  data/processed/sentiment_daily.parquet
  reports/sentiment_summary.csv

Note:
Finnhub's documented free tier provides company news for the latest year.
This script automatically limits requests to the latest year when the
configured project start date is older. Check current plan access/rate
limits in Finnhub before running.
"""

import os
import logging
from pathlib import Path
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yaml
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config.yaml"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

FINNHUB_NEWS_URL = "https://finnhub.io/api/v1/company-news"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_news_date_range(config):
    """Use configured dates, capped to the latest year for free-tier news."""
    today = datetime.now(timezone.utc).date()
    requested_start = pd.to_datetime(config["data"]["start_date"]).date()

    configured_end = config["data"].get("end_date")
    requested_end = pd.to_datetime(configured_end).date() if configured_end else today
    requested_end = min(requested_end, today)

    # Finnhub docs describe free company news as latest-year history.
    earliest_free_date = today - timedelta(days=365)
    actual_start = max(requested_start, earliest_free_date)
    actual_end = requested_end

    if actual_start > actual_end:
        raise ValueError(
            f"No valid news date range. Start={actual_start}, end={actual_end}."
        )

    if actual_start != requested_start:
        logger.warning(
            "Finnhub free-tier company news is documented as latest-year history. "
            "Restricting news dates from %s to %s.",
            requested_start, actual_start
        )

    return actual_start.isoformat(), actual_end.isoformat()


def fetch_company_news(ticker, start_date, end_date, api_key):
    """Download company headlines/summaries from Finnhub."""
    params = {
        "symbol": ticker,
        "from": start_date,
        "to": end_date,
        "token": api_key
    }

    try:
        response = requests.get(
            FINNHUB_NEWS_URL,
            params=params,
            timeout=30
        )

        if response.status_code == 429:
            logger.warning("Finnhub rate limit reached for %s.", ticker)
            return []

        response.raise_for_status()
        payload = response.json()

        if not isinstance(payload, list):
            logger.warning("Unexpected Finnhub response for %s: %s", ticker, payload)
            return []

        records = []
        for item in payload:
            published = item.get("datetime")
            if published is None:
                continue

            published_at = pd.to_datetime(
                published, unit="s", utc=True, errors="coerce"
            )
            if pd.isna(published_at):
                continue

            records.append({
                "ticker": ticker,
                "published_at": published_at,
                "source": item.get("source"),
                "category": item.get("category"),
                "title": item.get("headline") or "",
                "description": item.get("summary") or "",
                "url": item.get("url"),
                "finnhub_article_id": item.get("id")
            })

        return records

    except requests.exceptions.RequestException as exc:
        logger.error("Finnhub news request failed for %s: %s", ticker, exc)
        return []


def load_sentiment_models(model_name):
    logger.info("Loading FinBERT: %s", model_name)
    finbert = pipeline(
        "text-classification",
        model=model_name,
        tokenizer=model_name,
        device=-1,
        truncation=True
    )
    vader = SentimentIntensityAnalyzer()
    return finbert, vader


def score_finbert(text, finbert):
    if not isinstance(text, str) or not text.strip():
        return "neutral", 0.0

    result = finbert(text[:2000])[0]
    label = str(result["label"]).lower()
    confidence = float(result["score"])

    if "positive" in label:
        return "positive", confidence
    if "negative" in label:
        return "negative", -confidence
    return "neutral", 0.0


def score_vader(text, vader):
    if not isinstance(text, str) or not text.strip():
        return "neutral", 0.0

    compound = float(vader.polarity_scores(text)["compound"])
    if compound >= 0.05:
        label = "positive"
    elif compound <= -0.05:
        label = "negative"
    else:
        label = "neutral"

    return label, compound


def analyze_articles(article_records, finbert, vader):
    scored = []

    for i, article in enumerate(article_records, start=1):
        text = f"{article.get('title', '')}. {article.get('description', '')}".strip()
        if not text or text == ".":
            continue

        fb_label, fb_score = score_finbert(text, finbert)
        vd_label, vd_score = score_vader(text, vader)

        record = article.copy()
        record["article_text"] = text
        record["finbert_label"] = fb_label
        record["finbert_score"] = fb_score
        record["vader_label"] = vd_label
        record["vader_score"] = vd_score
        scored.append(record)

        if i % 50 == 0:
            logger.info("Scored %d/%d articles", i, len(article_records))

    return pd.DataFrame(scored)


def map_news_to_next_trading_session(article_df, trading_dates_by_ticker=None):
    """
    Map news to a session it can affect without look-ahead.

    For US stocks, articles after 16:00 America/New_York are shifted forward.
    Articles before/at close are assigned to that calendar date, then moved
    to the next available trading date if that date is not in the ticker's
    supplied trading calendar.

    If no trading calendar is supplied, weekdays are used as a fallback.
    This fallback does not account for exchange holidays.
    """
    if article_df.empty:
        return article_df

    df = article_df.copy()
    eastern = df["published_at"].dt.tz_convert("America/New_York")
    local_date = pd.to_datetime(eastern.dt.date)

    # News after the US market close cannot be used for that day's close signal.
    after_close = (eastern.dt.hour >= 16)
    local_date.loc[after_close] += pd.Timedelta(days=1)

    # Weekend news is pushed to Monday, then adjusted to actual ticker sessions.
    weekend = local_date.dt.dayofweek >= 5
    local_date.loc[weekend] += pd.to_timedelta(
        7 - local_date.loc[weekend].dt.dayofweek, unit="D"
    )

    df["session_date"] = local_date.dt.normalize()

    if trading_dates_by_ticker:
        aligned = []
        for ticker, group in df.groupby("ticker"):
            valid_dates = trading_dates_by_ticker.get(ticker)
            if valid_dates is None or len(valid_dates) == 0:
                aligned.append(group)
                continue

            valid_dates = pd.DatetimeIndex(pd.to_datetime(valid_dates)).normalize()
            mapped_dates = []
            for date in pd.to_datetime(group["session_date"]).dt.normalize():
                future_dates = valid_dates[valid_dates >= date]
                mapped_dates.append(future_dates[0] if len(future_dates) else pd.NaT)

            group = group.copy()
            group["session_date"] = mapped_dates
            aligned.append(group)

        df = pd.concat(aligned, ignore_index=True)
        df = df.dropna(subset=["session_date"])
    else:
        # Weekday fallback; actual holidays should be handled downstream.
        weekend = df["session_date"].dt.dayofweek >= 5
        df.loc[weekend, "session_date"] += pd.to_timedelta(
            7 - df.loc[weekend, "session_date"].dt.dayofweek, unit="D"
        )

    return df


def aggregate_daily_sentiment(article_df):
    if article_df.empty:
        return pd.DataFrame()

    daily = article_df.groupby(["ticker", "session_date"]).agg(
        finbert_sentiment=("finbert_score", "mean"),
        vader_sentiment=("vader_score", "mean"),
        article_count=("title", "count"),
        positive_articles=("finbert_label", lambda s: (s == "positive").sum()),
        negative_articles=("finbert_label", lambda s: (s == "negative").sum()),
        neutral_articles=("finbert_label", lambda s: (s == "neutral").sum()),
    ).reset_index()

    count = daily["article_count"].replace(0, np.nan)
    daily["positive_ratio"] = daily["positive_articles"] / count
    daily["negative_ratio"] = daily["negative_articles"] / count
    daily["neutral_ratio"] = daily["neutral_articles"] / count

    daily = daily.sort_values(["ticker", "session_date"])
    daily["finbert_sentiment_3d_momentum"] = (
        daily.groupby("ticker")["finbert_sentiment"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )
    daily["news_volume_spike"] = (
        daily.groupby("ticker")["article_count"]
        .transform(lambda s: s > s.rolling(20, min_periods=5).mean() * 2)
    ).astype(int)

    return daily


def main():
    config = load_config()
    tickers = config["data"]["tickers"]
    model_name = config.get("sentiment", {}).get(
        "model_name", "ProsusAI/finbert"
    )

    api_key = os.getenv("FINNHUB_API_KEY")
    if not api_key:
        raise RuntimeError(
            "FINNHUB_API_KEY is not set. In PowerShell run:\n"
            '$env:FINNHUB_API_KEY = "YOUR_FINNHUB_TOKEN"'
        )

    start_date, end_date = get_news_date_range(config)
    logger.info("Finnhub news date range: %s to %s", start_date, end_date)

    all_articles = []
    for ticker in tickers:
        logger.info("Fetching Finnhub company news for %s", ticker)
        items = fetch_company_news(ticker, start_date, end_date, api_key)
        logger.info("%d articles retrieved for %s", len(items), ticker)
        all_articles.extend(items)

    if not all_articles:
        logger.error(
            "No news articles received. Check Finnhub token, API plan, "
            "ticker coverage, date range, and rate limits."
        )
        return

    finbert, vader = load_sentiment_models(model_name)
    article_df = analyze_articles(all_articles, finbert, vader)

    article_df = map_news_to_next_trading_session(article_df)
    daily_df = aggregate_daily_sentiment(article_df)

    article_path = PROCESSED_DIR / "sentiment_articles.parquet"
    daily_path = PROCESSED_DIR / "sentiment_daily.parquet"
    summary_path = REPORT_DIR / "sentiment_summary.csv"

    article_df.to_parquet(article_path, index=False)
    daily_df.to_parquet(daily_path, index=False)

    summary = daily_df.groupby("ticker").agg(
        total_articles=("article_count", "sum"),
        mean_finbert_sentiment=("finbert_sentiment", "mean"),
        mean_vader_sentiment=("vader_sentiment", "mean"),
        mean_articles_per_session=("article_count", "mean"),
        sentiment_sessions=("session_date", "count")
    )
    summary.to_csv(summary_path)

    logger.info("Sentiment pipeline completed.")
    logger.info("Article output: %s", article_path)
    logger.info("Daily output: %s", daily_path)
    logger.info("Summary output: %s", summary_path)


if __name__ == "__main__":
    main()
