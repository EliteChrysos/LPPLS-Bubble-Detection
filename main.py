"""
main.py
-------
Entry point for the LPPLS Phase 1A data pipeline.

Execution order
---------------
1. Download ~10 years of NIFTY 50 daily OHLCV data from Yahoo Finance.
2. Clean the raw data (dedup, missing-value removal, validation).
3. Engineer features (log price, returns, volatility, moving averages).
4. Print exploratory statistics.
5. Render six diagnostic visualisation charts.
6. Generate and validate rolling windows (preparation for LPPLS fitting).
7. Export the cleaned dataset to data/cleaned_nifty.csv.

Run
---
    python main.py
"""

import sys

from data_loader import download_market_data
from preprocessing import (
    clean_data,
    engineer_features,
    export_data,
    generate_rolling_windows,
    print_statistics,
    print_window_report,
)
from visualization import plot_all
from config import DEFAULT_WINDOW_SIZE
from utils import get_logger, section_header

logger = get_logger(__name__)


def main() -> None:
    """
    Orchestrate the full Phase 1A data pipeline end-to-end.

    Each step is self-contained and logged.  A clean separation between
    steps makes it straightforward to slot in Phase 1B LPPLS logic later.
    """
    section_header("LPPLS Research Pipeline  —  Phase 1A", width=60)
    logger.info("Pipeline starting …")

    # ------------------------------------------------------------------
    # Step 1 — Download
    # ------------------------------------------------------------------
    raw_df = download_market_data()

    # ------------------------------------------------------------------
    # Step 2 — Clean
    # ------------------------------------------------------------------
    clean_df = clean_data(raw_df)

    # ------------------------------------------------------------------
    # Step 3 — Feature engineering
    # ------------------------------------------------------------------
    featured_df = engineer_features(clean_df)

    # ------------------------------------------------------------------
    # Step 4 — Exploratory statistics
    # ------------------------------------------------------------------
    print_statistics(featured_df)

    # ------------------------------------------------------------------
    # Step 5 — Visualisation
    # ------------------------------------------------------------------
    plot_all(featured_df)

    # ------------------------------------------------------------------
    # Step 6 + 7 — Rolling windows & validation
    # ------------------------------------------------------------------
    windows = generate_rolling_windows(featured_df, window_size=DEFAULT_WINDOW_SIZE)
    print_window_report(windows, window_size=DEFAULT_WINDOW_SIZE)

    # ------------------------------------------------------------------
    # Step 8 — Export
    # ------------------------------------------------------------------
    export_data(featured_df)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    section_header("Pipeline complete", width=60)
    logger.info(
        "Phase 1A finished successfully.  "
        "CSV saved, %d rolling windows ready for Phase 1B.",
        len(windows),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Pipeline failed: %s", exc, exc_info=True)
        sys.exit(1)
