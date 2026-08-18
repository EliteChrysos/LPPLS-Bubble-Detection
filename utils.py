"""
utils.py
--------
Shared utility helpers used across the pipeline.
Keeps logging, formatting, and small reusable operations in one place.
"""

import logging
import sys
from datetime import datetime
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Return a consistently formatted logger for the given module name.

    Parameters
    ----------
    name : str
        Typically passed as ``__name__`` from the calling module.

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s  [%(levelname)-8s]  %(name)s — %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


# ---------------------------------------------------------------------------
# Pretty-printing helpers
# ---------------------------------------------------------------------------

def section_header(title: str, width: int = 60) -> None:
    """Print a visually distinct section header to stdout."""
    border = "=" * width
    print(f"\n{border}")
    print(f"  {title}")
    print(f"{border}")


def print_table(rows: list[tuple[str, Any]], title: str = "") -> None:
    """
    Print a two-column key/value table to stdout.

    Parameters
    ----------
    rows : list of (label, value) tuples
    title : optional heading printed above the table
    """
    if title:
        print(f"\n{title}")
        print("-" * 45)
    col_w = max(len(r[0]) for r in rows) + 2
    for label, value in rows:
        print(f"  {label:<{col_w}} {value}")
    print()


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def assert_column_exists(df: pd.DataFrame, columns: list[str]) -> None:
    """
    Raise a ValueError if any expected column is missing from *df*.

    Parameters
    ----------
    df : pd.DataFrame
        The DataFrame to inspect.
    columns : list[str]
        Column names that must be present.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required columns: {missing}")


def date_range_summary(df: pd.DataFrame, date_col: str = "Date") -> dict[str, str]:
    """
    Return a dict with start/end date strings for quick reporting.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a datetime-typed column named *date_col*.
    date_col : str
        Name of the date column.

    Returns
    -------
    dict with keys 'start' and 'end' as ISO-format date strings.
    """
    assert_column_exists(df, [date_col])
    return {
        "start": df[date_col].min().strftime("%Y-%m-%d"),
        "end": df[date_col].max().strftime("%Y-%m-%d"),
    }


def now_str() -> str:
    """Return the current timestamp as a compact string (for filenames, logs)."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")
