"""
run_phase1b1.py
---------------
Entry point for Phase 1B.1 — LPPLS Mathematical Foundation.

This script:
1. Loads the cleaned dataset produced by Phase 1A (cleaned_nifty.csv).
2. Re-generates rolling windows from it (no re-download needed).
3. Runs the Phase 1B.1 test:  hard-coded {tc=130, m=0.5, ω=8} → OLS → plot.

Usage
-----
    python run_phase1b1.py

Dependencies
------------
Phase 1A must have been executed at least once so that
``data/cleaned_nifty.csv`` exists.  If not, run ``python main.py`` first.
"""

import sys
from pathlib import Path

import pandas as pd

# Ensure the project root is on sys.path so both Phase-1A modules and
# the src/ package are importable regardless of where the script is launched.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CLEANED_DATA_PATH, DEFAULT_WINDOW_SIZE
from preprocessing import generate_rolling_windows
from src.lppls import run_phase1b1_test
from utils import get_logger, section_header

logger = get_logger(__name__)


def main() -> None:
    """Load Phase-1A output and run the Phase-1B.1 LPPLS linear-solver demo."""

    section_header("LPPLS Research Pipeline  —  Phase 1B.1", width=65)

    # ------------------------------------------------------------------
    # Load cleaned data (Phase 1A output)
    # ------------------------------------------------------------------
    if not CLEANED_DATA_PATH.exists():
        logger.error(
            "Cleaned data not found at %s.  "
            "Run 'python main.py' first to execute Phase 1A.",
            CLEANED_DATA_PATH,
        )
        sys.exit(1)

    logger.info("Loading cleaned dataset from  %s", CLEANED_DATA_PATH)
    df: pd.DataFrame = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    logger.info("Loaded %d rows  (%s → %s)",
                len(df),
                df["Date"].iloc[0].strftime("%Y-%m-%d"),
                df["Date"].iloc[-1].strftime("%Y-%m-%d"))

    # ------------------------------------------------------------------
    # Re-generate rolling windows
    # ------------------------------------------------------------------
    logger.info("Generating rolling windows  (window_size=%d) …", DEFAULT_WINDOW_SIZE)
    windows = generate_rolling_windows(df, window_size=DEFAULT_WINDOW_SIZE)
    logger.info("%d windows generated.", len(windows))

    # ------------------------------------------------------------------
    # Phase 1B.1 — LPPLS linear solver demo
    # ------------------------------------------------------------------
    run_phase1b1_test(windows)

    section_header("Phase 1B.1 complete", width=65)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Phase 1B.1 failed: %s", exc, exc_info=True)
        sys.exit(1)
