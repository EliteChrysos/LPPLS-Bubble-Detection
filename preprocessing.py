"""
preprocessing.py
----------------
Data cleaning, validation, feature engineering, and rolling-window generation.

Phase 1A — Data Pipeline
"""

import random
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

from config import (
    CLEANED_DATA_PATH,
    DEFAULT_WINDOW_SIZE,
    MA_LONG,
    MA_MEDIUM,
    MA_SHORT,
    ROLLING_VOLATILITY_WINDOW,
    SAMPLE_WINDOW_SEED,
    TRADING_DAYS_PER_YEAR,
)
from utils import (
    assert_column_exists,
    get_logger,
    print_table,
    section_header,
)

logger = get_logger(__name__)


# ===========================================================================
# STEP 2 — Clean Data
# ===========================================================================

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate the raw OHLCV DataFrame.

    Operations performed (in order):
    1. Ensure 'Date' column is datetime64.
    2. Sort rows chronologically by Date.
    3. Drop exact duplicate Date entries (keep the first occurrence).
    4. Drop rows where 'Close' is NaN or zero (unusable for log transforms).
    5. Reset the integer index.
    6. Validate monotonic date order, no missing Close values, no duplicates.
    7. Print a concise validation report.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame as returned by ``download_market_data()``.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame ready for feature engineering.

    Raises
    ------
    ValueError
        If post-cleaning validation fails (dates not monotonic, etc.).
    """
    section_header("Step 2 — Cleaning Data")
    assert_column_exists(df, ["Date", "Close"])

    n_raw = len(df)

    # 1. Coerce Date dtype
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # 2. Sort chronologically
    df = df.sort_values("Date")

    # 3. Remove duplicate dates
    n_before_dedup = len(df)
    df = df.drop_duplicates(subset=["Date"], keep="first")
    n_dupes_removed = n_before_dedup - len(df)

    # 4. Remove rows with missing or zero Close
    n_before_na = len(df)
    df = df[df["Close"].notna() & (df["Close"] > 0)]
    n_na_removed = n_before_na - len(df)

    # 5. Reset index
    df = df.reset_index(drop=True)

    # 6. Validate
    _validate_cleaned_data(df)

    # 7. Report
    _print_cleaning_report(n_raw, n_dupes_removed, n_na_removed, len(df))

    return df


def _validate_cleaned_data(df: pd.DataFrame) -> None:
    """
    Assert data-quality invariants on the cleaned DataFrame.

    Raises ValueError if any invariant is violated.
    """
    # Dates must be strictly increasing
    if not df["Date"].is_monotonic_increasing:
        raise ValueError("Validation failed: dates are not strictly increasing.")

    # No missing Close values
    if df["Close"].isna().any():
        raise ValueError("Validation failed: NaN values present in 'Close' column.")

    # No duplicate dates
    if df["Date"].duplicated().any():
        n = df["Date"].duplicated().sum()
        raise ValueError(f"Validation failed: {n} duplicate Date entries remain.")

    logger.info("Data validation passed.")


def _print_cleaning_report(
    n_raw: int,
    n_dupes: int,
    n_na: int,
    n_clean: int,
) -> None:
    """Print a formatted summary of the cleaning pass."""
    rows: list[tuple[str, Any]] = [
        ("Raw rows downloaded",   n_raw),
        ("Duplicate dates removed", n_dupes),
        ("Missing/zero Close removed", n_na),
        ("Clean rows retained",  n_clean),
    ]
    print_table(rows, title="Cleaning Report")


# ===========================================================================
# STEP 3 — Feature Engineering
# ===========================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived columns to the cleaned DataFrame.

    New columns added
    -----------------
    Log_Close         : natural log of Close price
    Daily_Return      : percentage change in Close (Close.pct_change())
    Log_Return        : log(Close_t / Close_{t-1})
    Rolling_Volatility: 20-day rolling std of Log_Return
    MA_50             : 50-day simple moving average of Close
    MA_100            : 100-day simple moving average of Close
    MA_200            : 200-day simple moving average of Close

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from ``clean_data()``.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with the seven new columns appended.
    """
    section_header("Step 3 — Feature Engineering")
    assert_column_exists(df, ["Close"])

    df = df.copy()

    # Log of closing price — foundation for LPPLS fitting
    df["Log_Close"] = np.log(df["Close"])

    # Simple percentage return
    df["Daily_Return"] = df["Close"].pct_change()

    # Log return: more statistically tractable than pct_change for distributions
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))

    # Rolling realised volatility (annualisation happens in stats, not here)
    df["Rolling_Volatility"] = (
        df["Log_Return"]
        .rolling(window=ROLLING_VOLATILITY_WINDOW, min_periods=ROLLING_VOLATILITY_WINDOW)
        .std()
    )

    # Moving averages — trend context for visual analysis
    df[f"MA_{MA_SHORT}"]  = df["Close"].rolling(window=MA_SHORT,  min_periods=MA_SHORT).mean()
    df[f"MA_{MA_MEDIUM}"] = df["Close"].rolling(window=MA_MEDIUM, min_periods=MA_MEDIUM).mean()
    df[f"MA_{MA_LONG}"]   = df["Close"].rolling(window=MA_LONG,   min_periods=MA_LONG).mean()

    n_new = 7
    logger.info("Feature engineering complete — %d new columns added.", n_new)
    print(f"  Columns now in DataFrame: {list(df.columns)}\n")

    return df


# ===========================================================================
# STEP 4 — Exploratory Statistics
# ===========================================================================

def print_statistics(df: pd.DataFrame) -> None:
    """
    Print a concise exploratory-statistics report to stdout.

    Statistics reported
    -------------------
    - Observation count, start/end dates
    - Mean, median, and std of daily log returns
    - Annualised volatility (std * sqrt(252))
    - Min and max Close price across the sample

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered DataFrame from ``engineer_features()``.
    """
    section_header("Step 4 — Exploratory Statistics")
    assert_column_exists(df, ["Date", "Close", "Log_Return"])

    returns = df["Log_Return"].dropna()
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)

    rows: list[tuple[str, Any]] = [
        ("Number of observations", f"{len(df):,}"),
        ("Start date",             df["Date"].min().strftime("%Y-%m-%d")),
        ("End date",               df["Date"].max().strftime("%Y-%m-%d")),
        ("Mean daily log return",  f"{returns.mean():.6f}"),
        ("Median daily log return",f"{returns.median():.6f}"),
        ("Std of daily log return",f"{returns.std():.6f}"),
        ("Annualised volatility",  f"{ann_vol:.4f}  ({ann_vol*100:.2f}%)"),
        ("Minimum Close price",    f"{df['Close'].min():,.2f}"),
        ("Maximum Close price",    f"{df['Close'].max():,.2f}"),
    ]
    print_table(rows, title="Summary Statistics")


# ===========================================================================
# STEP 6 — Rolling Window Generator
# ===========================================================================

def generate_rolling_windows(
    df: pd.DataFrame,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> list[pd.DataFrame]:
    """
    Slice a DataFrame into overlapping rolling windows of fixed size.

    Each window is a contiguous sub-DataFrame of length *window_size*.
    Window *i* contains rows [i, i + window_size).  Indices are reset so
    each returned slice has its own 0-based integer index.

    This is the core primitive that Phase 1B will use to fit LPPLS on
    each rolling segment of the price history.

    Parameters
    ----------
    df : pd.DataFrame
        The full feature-engineered DataFrame.
    window_size : int
        Number of trading days in each window.  Must be >= 2 and <= len(df).

    Returns
    -------
    list[pd.DataFrame]
        Ordered list of overlapping window DataFrames.
        Length = len(df) - window_size + 1

    Raises
    ------
    ValueError
        If *window_size* is invalid (< 2 or > len(df)).

    Examples
    --------
    >>> windows = generate_rolling_windows(df, window_size=100)
    >>> # Window 0 : rows 0–99
    >>> # Window 1 : rows 1–100
    >>> # Window 2 : rows 2–101
    """
    if window_size < 2:
        raise ValueError(f"window_size must be >= 2; got {window_size}.")
    if window_size > len(df):
        raise ValueError(
            f"window_size ({window_size}) exceeds DataFrame length ({len(df)})."
        )

    windows: list[pd.DataFrame] = [
        df.iloc[i : i + window_size].reset_index(drop=True)
        for i in range(len(df) - window_size + 1)
    ]

    return windows


# ===========================================================================
# STEP 7 — Window Validation Report
# ===========================================================================

def print_window_report(
    windows: list[pd.DataFrame],
    window_size: int = DEFAULT_WINDOW_SIZE,
    date_col: str = "Date",
) -> None:
    """
    Print a diagnostic report about the generated rolling windows.

    Reports the total count, the date span of the first and last windows,
    and displays one randomly chosen sample window (head + tail rows).

    Parameters
    ----------
    windows : list[pd.DataFrame]
        Output of ``generate_rolling_windows()``.
    window_size : int
        The window size used when generating *windows* (for display only).
    date_col : str
        Name of the date column in each window DataFrame.
    """
    section_header("Step 7 — Rolling Window Validation")

    if not windows:
        print("  No windows to report.\n")
        return

    n = len(windows)
    first = windows[0]
    last = windows[-1]

    rows: list[tuple[str, Any]] = [
        ("Window size (days)",    window_size),
        ("Total windows generated", f"{n:,}"),
        ("First window start",    first[date_col].iloc[0].strftime("%Y-%m-%d")),
        ("First window end",      first[date_col].iloc[-1].strftime("%Y-%m-%d")),
        ("Last window start",     last[date_col].iloc[0].strftime("%Y-%m-%d")),
        ("Last window end",       last[date_col].iloc[-1].strftime("%Y-%m-%d")),
    ]
    print_table(rows, title="Window Summary")

    # Reproducible random sample
    rng = random.Random(SAMPLE_WINDOW_SEED)
    idx = rng.randint(0, n - 1)
    sample = windows[idx]

    print(f"  Sample window #{idx}  "
          f"({sample[date_col].iloc[0].strftime('%Y-%m-%d')} → "
          f"{sample[date_col].iloc[-1].strftime('%Y-%m-%d')})\n")
    print(sample[["Date", "Close", "Log_Close", "Log_Return"]].to_string(index=True))
    print()


# ===========================================================================
# STEP 8 — Data Export
# ===========================================================================

def export_data(df: pd.DataFrame) -> None:
    """
    Save the cleaned, feature-engineered DataFrame to CSV.

    The file is written to the path defined by ``CLEANED_DATA_PATH`` in
    config.py (i.e. ``<project_root>/data/cleaned_nifty.csv``).

    Parameters
    ----------
    df : pd.DataFrame
        The final processed DataFrame to persist.
    """
    section_header("Step 8 — Exporting Data")

    CLEANED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEANED_DATA_PATH, index=False, date_format="%Y-%m-%d")

    logger.info(
        "Dataset exported  →  %s  (%d rows, %d columns)",
        CLEANED_DATA_PATH,
        len(df),
        len(df.columns),
    )
    print(f"  Saved: {CLEANED_DATA_PATH}\n")
