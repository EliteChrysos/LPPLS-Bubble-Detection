"""
data_loader.py
--------------
Responsible for downloading raw market data from Yahoo Finance via yfinance.

Phase 1A — Data Pipeline
"""

import pandas as pd
import yfinance as yf

from config import INTERVAL, PERIOD, TICKER
from utils import get_logger, section_header

logger = get_logger(__name__)


def download_market_data(
    ticker: str = TICKER,
    period: str = PERIOD,
    interval: str = INTERVAL,
) -> pd.DataFrame:
    """
    Download OHLCV data from Yahoo Finance and return a clean raw DataFrame.

    The function fetches approximately 10 years of daily bars for the given
    ticker, flattens any MultiIndex columns produced by yfinance, renames
    columns to a consistent snake_case schema, and resets the index so that
    'Date' becomes a regular column rather than the index.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol.  Defaults to ``^NSEI`` (NIFTY 50).
    period : str
        Lookback period accepted by yfinance (e.g. ``"10y"``).
    interval : str
        Bar frequency accepted by yfinance (e.g. ``"1d"``).

    Returns
    -------
    pd.DataFrame
        Columns: Date, Open, High, Low, Close, Adj_Close, Volume
        'Date' is a plain column (not the index) with dtype datetime64[ns].

    Raises
    ------
    ValueError
        If yfinance returns an empty DataFrame (e.g. bad ticker / no data).
    """
    section_header(f"Downloading data  —  {ticker}")
    logger.info("Fetching %s  |  period=%s  |  interval=%s", ticker, period, interval)

    raw: pd.DataFrame = yf.download(
        tickers=ticker,
        period=period,
        interval=interval,
        auto_adjust=False,   # Keep Adj Close as a separate column
        progress=True,
    )

    if raw.empty:
        raise ValueError(
            f"yfinance returned no data for ticker='{ticker}'. "
            "Check the symbol and your internet connection."
        )

    # yfinance sometimes returns a MultiIndex (ticker, field) — flatten it.
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [col[0] for col in raw.columns]

    # Promote the DatetimeIndex to a plain 'Date' column.
    raw = raw.reset_index()
    raw = raw.rename(columns={"index": "Date", "Adj Close": "Adj_Close"})

    # Ensure the Date column is datetime64 regardless of yfinance version quirks.
    raw["Date"] = pd.to_datetime(raw["Date"])

    # Keep only the columns we care about; handle missing Adj_Close gracefully.
    desired_columns = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    available_columns = [c for c in desired_columns if c in raw.columns]
    raw = raw[available_columns]

    logger.info(
        "Download complete — %d rows, %d columns  (%s to %s)",
        len(raw),
        len(raw.columns),
        raw["Date"].min().date(),
        raw["Date"].max().date(),
    )

    return raw
