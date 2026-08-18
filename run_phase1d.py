"""
run_phase1d.py
--------------
Entry point for Phase 1D — Rolling LPPLS Engine.

Fits the LPPLS model to every rolling window in the NIFTY 50 dataset and
assembles a master database of LPPLS parameters spanning the full price
history.  The resulting CSV (rolling_lppls_results.csv) becomes the
foundation for all future phases.

Execution order
---------------
1.  Load Phase-1A cleaned dataset.
2.  Instantiate RollingLPPLSRunner with the reduced 18-start grid.
3.  Run fit_all() — sequential by default; pass --workers N for parallel.
4.  Print summary statistics.
5.  Save results to CSV + TXT.
6.  Render all 8 rolling visualisations.

Usage
-----
Sequential (safe on all platforms):
    python run_phase1d.py

Parallel (recommended on Linux/macOS):
    python run_phase1d.py --workers 4

Load and re-plot without re-fitting:
    python run_phase1d.py --load-only

IMPORTANT for Windows parallel mode
------------------------------------
When using --workers > 1 on Windows, Python's "spawn" multiprocessing
context is used.  The  ``if __name__ == "__main__":``  guard at the bottom
of this file is MANDATORY to prevent recursive worker spawning.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CLEANED_DATA_PATH,
    ROLLING_DEFAULT_WORKERS,
    ROLLING_RESULTS_CSV,
    ROLLING_START_M,
    ROLLING_START_OMEGA,
    ROLLING_START_TC_OFFSETS,
    ROLLING_SUMMARY_TXT,
)
from utils import get_logger, print_table, section_header
from src.rolling_engine import RollingLPPLSRunner

logger = get_logger(__name__)


# ===========================================================================
# CLI argument parsing
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 1D — Rolling LPPLS Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--workers", "-w",
        type=int, default=ROLLING_DEFAULT_WORKERS,
        help=(
            f"Number of parallel worker processes (default: {ROLLING_DEFAULT_WORKERS}). "
            "1 = sequential.  Use --workers 0 to auto-detect (os.cpu_count()-1)."
        ),
    )
    p.add_argument(
        "--load-only", action="store_true",
        help=(
            "Skip fitting; load existing rolling_lppls_results.csv and "
            "re-run summary + plots only."
        ),
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Suppress all matplotlib windows (useful in headless environments).",
    )
    p.add_argument(
        "--window-limit", type=int, default=0,
        help=(
            "Limit processing to the first N windows (0 = all). "
            "Use for quick smoke-tests, e.g. --window-limit 50."
        ),
    )
    return p.parse_args()


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    args = _parse_args()

    # Resolve worker count
    n_workers = args.workers
    if n_workers == 0:
        n_workers = max(1, (os.cpu_count() or 2) - 1)

    section_header("LPPLS Research Pipeline  —  Phase 1D", width=65)

    # ------------------------------------------------------------------
    # Load-only mode: skip fitting, use saved CSV
    # ------------------------------------------------------------------
    if args.load_only:
        section_header("Load-only mode — reading existing CSV", width=65)
        runner = RollingLPPLSRunner.load_results(ROLLING_RESULTS_CSV)
        runner.summary()
        if not args.no_plots:
            runner.plot()
        return

    # ------------------------------------------------------------------
    # Load Phase-1A data
    # ------------------------------------------------------------------
    section_header("Loading Phase-1A cleaned dataset", width=65)
    if not CLEANED_DATA_PATH.exists():
        logger.error(
            "Cleaned data not found at %s.  Run 'python main.py' first.",
            CLEANED_DATA_PATH,
        )
        sys.exit(1)

    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    logger.info(
        "Loaded %d rows  (%s → %s)",
        len(df),
        df["Date"].iloc[0].strftime("%Y-%m-%d"),
        df["Date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    # Optional window limit for smoke-testing
    if args.window_limit > 0:
        # Slice the price series so only window_limit windows exist
        n_keep = args.window_limit + 99  # 100-row windows → need 99 extra rows
        df = df.iloc[:n_keep].reset_index(drop=True)
        logger.info(
            "Window limit active: using first %d rows → ≤ %d windows",
            len(df), args.window_limit,
        )

    # ------------------------------------------------------------------
    # Configuration summary
    # ------------------------------------------------------------------
    section_header("Rolling Engine Configuration", width=65)
    n_starts = (len(ROLLING_START_TC_OFFSETS) *
                len(ROLLING_START_M) *
                len(ROLLING_START_OMEGA))
    config_rows: list[tuple[str, Any]] = [
        ("tc offsets",        ROLLING_START_TC_OFFSETS),
        ("m starts",          ROLLING_START_M),
        ("ω starts",          ROLLING_START_OMEGA),
        ("Starts per window", n_starts),
        ("Workers",           n_workers),
        ("Mode",              "parallel" if n_workers > 1 else "sequential"),
    ]
    print_table(config_rows, title="Phase 1D Settings")

    # ------------------------------------------------------------------
    # Fit all rolling windows
    # ------------------------------------------------------------------
    runner = RollingLPPLSRunner(df=df)
    runner.fit_all(n_workers=n_workers)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    runner.summary()

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    section_header("Saving Results", width=65)
    runner.save_results(csv_path=ROLLING_RESULTS_CSV, txt_path=ROLLING_SUMMARY_TXT)
    logger.info("Master CSV  →  %s", ROLLING_RESULTS_CSV)
    logger.info("Summary TXT →  %s", ROLLING_SUMMARY_TXT)

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    if not args.no_plots:
        section_header("Rolling Visualisations  (8 charts)", width=65)
        runner.plot()

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    section_header("Phase 1D complete", width=65)
    res = runner.results
    logger.info(
        "Master dataset: %d rows  |  %d valid fits  |  "
        "saved to %s",
        len(res),
        int(res["Overall_valid"].sum()),
        ROLLING_RESULTS_CSV,
    )


# ===========================================================================
# IMPORTANT: __name__ guard is mandatory for Windows multiprocessing.
# Without this, spawned worker processes would re-execute main() recursively.
# ===========================================================================
if __name__ == "__main__":
    main()
