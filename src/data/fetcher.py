"""
Data ingestion module.
Fetches OHLCV data from yfinance with caching and validation.
"""
from __future__ import annotations

import os
import hashlib
import pickle
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger


CACHE_DIR = Path(".cache/prices")


def _cache_key(tickers: list[str], start: str, end: str) -> str:
    key = f"{'_'.join(sorted(tickers))}_{start}_{end}"
    return hashlib.md5(key.encode()).hexdigest()


def fetch_prices(
    tickers: list[str],
    start: str,
    end: Optional[str] = None,
    field: str = "Adj Close",
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch adjusted closing prices for a list of tickers.

    Args:
        tickers: List of ticker symbols
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD), defaults to today
        field: OHLCV field to extract
        use_cache: Whether to use local disk cache

    Returns:
        DataFrame with dates as index and tickers as columns
    """
    end = end or datetime.today().strftime("%Y-%m-%d")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{_cache_key(tickers, start, end)}.pkl"

    if use_cache and cache_path.exists():
        logger.debug(f"Loading {len(tickers)} tickers from cache")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    logger.info(f"Downloading {len(tickers)} tickers: {start} → {end}")
    raw = yf.download(tickers, start=start, end=end, progress=False, auto_adjust=True)

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]]
        prices.columns = tickers

    # Drop columns with excessive missing data (>5%)
    threshold = 0.05
    missing = prices.isna().mean()
    dropped = missing[missing > threshold].index.tolist()
    if dropped:
        logger.warning(f"Dropping {len(dropped)} tickers with >5% missing data: {dropped}")
        prices = prices.drop(columns=dropped)

    prices = prices.dropna()

    if use_cache:
        with open(cache_path, "wb") as f:
            pickle.dump(prices, f)

    logger.info(f"Fetched {prices.shape[1]} tickers × {prices.shape[0]} days")
    return prices


def fetch_sp500_tickers() -> list[str]:
    """Scrape current S&P 500 constituents from Wikipedia."""
    try:
        tables = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")
        sp500 = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        logger.info(f"Fetched {len(sp500)} S&P 500 tickers")
        return sp500
    except Exception as e:
        logger.error(f"Failed to fetch S&P 500 tickers: {e}")
        # Fallback: representative sample
        return [
            "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "BRK-B",
            "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD",
            "CVX", "ABBV", "MRK", "PEP", "KO", "COST", "TMO", "AVGO",
            "WMT", "LLY", "BAC", "MCD", "ACN", "DHR", "CSCO",
            "GS", "MS", "C", "WFC", "USB", "AXP", "TFC", "PNC",
            "XOM", "CVX", "COP", "SLB", "OXY", "MPC", "PSX", "VLO",
        ]


def compute_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """Compute log or simple returns."""
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    return prices.pct_change().dropna()


def rolling_vol(returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Annualized rolling volatility."""
    return returns.rolling(window).std() * np.sqrt(252)
