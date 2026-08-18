"""
visualization.py
----------------
Publication-quality matplotlib charts for the NIFTY 50 data pipeline.

Each public function produces and saves one self-contained figure.

Phase 1A — Data Pipeline
"""

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from config import (
    COLOR_LOG,
    COLOR_MA_LONG,
    COLOR_MA_MEDIUM,
    COLOR_MA_SHORT,
    COLOR_PRICE,
    COLOR_RETURN,
    COLOR_VOLATILITY,
    FIGURE_DPI,
    FIGURE_SIZE,
    MA_LONG,
    MA_MEDIUM,
    MA_SHORT,
    STYLE,
)
from utils import get_logger, section_header

logger = get_logger(__name__)

# Apply the global style once at import time.
plt.style.use(STYLE)

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _base_figure(
    title: str,
    xlabel: str = "Date",
    ylabel: str = "",
) -> tuple[plt.Figure, plt.Axes]:
    """
    Create a consistently styled figure + axes pair.

    Parameters
    ----------
    title : str
        Chart title.
    xlabel : str
        X-axis label.
    ylabel : str
        Y-axis label.

    Returns
    -------
    tuple[Figure, Axes]
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Rotate x-tick labels for readability
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    fig.autofmt_xdate(rotation=30, ha="right")

    return fig, ax


def _save_and_show(fig: plt.Figure, filename: str) -> None:
    """Tight-layout, show, and close the figure."""
    fig.tight_layout()
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Public plot functions
# ---------------------------------------------------------------------------

def plot_close_price(df: pd.DataFrame) -> None:
    """
    Plot 1 — Daily Close Price.

    Displays the raw closing price time series with a labelled line.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date' and 'Close' columns.
    """
    fig, ax = _base_figure(
        title="NIFTY 50 — Daily Close Price",
        ylabel="Price (INR)",
    )
    ax.plot(df["Date"], df["Close"], color=COLOR_PRICE, linewidth=1.2, label="Close")
    ax.legend(fontsize=10)
    _save_and_show(fig, "plot1_close_price.png")


def plot_log_close(df: pd.DataFrame) -> None:
    """
    Plot 2 — Log Close Price.

    Displays ln(Close), which linearises exponential trends and is the
    direct input to the LPPLS model in Phase 1B.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date' and 'Log_Close' columns.
    """
    fig, ax = _base_figure(
        title="NIFTY 50 — Log Close Price  [ln(Close)]",
        ylabel="ln(Price)",
    )
    ax.plot(df["Date"], df["Log_Close"], color=COLOR_LOG, linewidth=1.2, label="ln(Close)")
    ax.legend(fontsize=10)
    _save_and_show(fig, "plot2_log_close.png")


def plot_daily_returns(df: pd.DataFrame) -> None:
    """
    Plot 3 — Daily Returns.

    Displays the percentage change in Close price day-over-day.
    A horizontal zero-line is added for reference.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date' and 'Daily_Return' columns.
    """
    fig, ax = _base_figure(
        title="NIFTY 50 — Daily Returns  [pct_change]",
        ylabel="Return",
    )
    ax.bar(
        df["Date"],
        df["Daily_Return"],
        color=COLOR_RETURN,
        alpha=0.6,
        width=1.0,
        label="Daily Return",
    )
    ax.axhline(0, color="black", linewidth=0.8, linestyle="-")
    ax.legend(fontsize=10)
    _save_and_show(fig, "plot3_daily_returns.png")


def plot_log_returns(df: pd.DataFrame) -> None:
    """
    Plot 4 — Log Returns.

    Displays ln(Close_t / Close_{t-1}), the continuously compounded
    daily return.  Volatility clustering is clearly visible here.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date' and 'Log_Return' columns.
    """
    fig, ax = _base_figure(
        title="NIFTY 50 — Log Returns  [ln(Close_t / Close_{t-1})]",
        ylabel="Log Return",
    )
    ax.bar(
        df["Date"],
        df["Log_Return"],
        color=COLOR_LOG,
        alpha=0.55,
        width=1.0,
        label="Log Return",
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend(fontsize=10)
    _save_and_show(fig, "plot4_log_returns.png")


def plot_rolling_volatility(df: pd.DataFrame) -> None:
    """
    Plot 5 — 20-Day Rolling Volatility.

    Displays the 20-day rolling standard deviation of log returns,
    a proxy for realised short-term volatility.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date' and 'Rolling_Volatility' columns.
    """
    fig, ax = _base_figure(
        title=f"NIFTY 50 — 20-Day Rolling Volatility (Std of Log Returns)",
        ylabel="Volatility (Std Dev)",
    )
    ax.plot(
        df["Date"],
        df["Rolling_Volatility"],
        color=COLOR_VOLATILITY,
        linewidth=1.2,
        label="20-Day Rolling Vol",
    )
    ax.fill_between(
        df["Date"],
        df["Rolling_Volatility"],
        alpha=0.15,
        color=COLOR_VOLATILITY,
    )
    ax.legend(fontsize=10)
    _save_and_show(fig, "plot5_rolling_volatility.png")


def plot_price_with_moving_averages(df: pd.DataFrame) -> None:
    """
    Plot 6 — Close Price with 50 / 100 / 200-Day Moving Averages.

    Overlays three SMAs on the raw close price to show trend structure.
    Useful for identifying regime changes that LPPLS analysis will refine.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'Date', 'Close', 'MA_50', 'MA_100', 'MA_200' columns.
    """
    fig, ax = _base_figure(
        title="NIFTY 50 — Close Price with Moving Averages",
        ylabel="Price (INR)",
    )

    ax.plot(df["Date"], df["Close"],
            color=COLOR_PRICE, linewidth=1.0, alpha=0.7, label="Close")

    ax.plot(df["Date"], df[f"MA_{MA_SHORT}"],
            color=COLOR_MA_SHORT, linewidth=1.4, linestyle="--",
            label=f"{MA_SHORT}-Day MA")

    ax.plot(df["Date"], df[f"MA_{MA_MEDIUM}"],
            color=COLOR_MA_MEDIUM, linewidth=1.4, linestyle="-.",
            label=f"{MA_MEDIUM}-Day MA")

    ax.plot(df["Date"], df[f"MA_{MA_LONG}"],
            color=COLOR_MA_LONG, linewidth=1.6, linestyle=":",
            label=f"{MA_LONG}-Day MA")

    ax.legend(fontsize=10)
    _save_and_show(fig, "plot6_moving_averages.png")


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def plot_all(df: pd.DataFrame) -> None:
    """
    Generate all six diagnostic charts in sequence.

    Parameters
    ----------
    df : pd.DataFrame
        Fully feature-engineered DataFrame from ``engineer_features()``.
    """
    section_header("Step 5 — Visualisation")
    logger.info("Generating 6 charts …")

    plot_close_price(df)
    plot_log_close(df)
    plot_daily_returns(df)
    plot_log_returns(df)
    plot_rolling_volatility(df)
    plot_price_with_moving_averages(df)

    logger.info("All charts rendered.")
