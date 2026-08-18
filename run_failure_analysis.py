"""
run_failure_analysis.py
-----------------------
Entry point for Phase 4 — LPPLS Failure Analysis Framework.

Systematically investigates WHY the LPPLS model underperforms on NIFTY 50
and produces a research-grade PDF report.

Steps
-----
1  Window Length Study          — 7 window sizes compared
2  Parameter Constraint Study   — 9 m × omega bound combinations
3  Optimizer Comparison         — L-BFGS-B vs DE vs DA vs BH
4  Bubble Event Inspection      — top-20 events with LPPLS fit overlay
5  Failure Categorization       — rule-based taxonomy of all windows
6  Sensitivity Study            — one-at-a-time parameter sweep
7  Cross-Market Validation      — 7 Indian indices
8  Research Report              — compiled PDF (included automatically)

Caching
-------
Each step saves its results to results/failure_analysis/*.csv.
If the CSV already exists the step is skipped on the next run.
Use --force to re-run all selected steps regardless of cache.

Usage
-----
Full run (all 7 computation steps + report):
    python run_failure_analysis.py

Run only steps 1, 5, 7:
    python run_failure_analysis.py --steps 1 5 7

Quick smoke-test with 50 sampled windows:
    python run_failure_analysis.py --fast

Force re-run steps 1 and 2:
    python run_failure_analysis.py --steps 1 2 --force

Skip plots:
    python run_failure_analysis.py --no-plots

Load cached results and generate report only:
    python run_failure_analysis.py --steps 8 --no-recompute
"""

from __future__ import annotations

import argparse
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
    BUBBLE_EVENTS_CSV,
    BUBBLE_INDICATOR_CSV,
    CLEANED_DATA_PATH,
    FA_FAILURE_CSV,
    FA_CROSS_MARKET_CSV,
    FA_WINDOW_LENGTH_CSV,
    FA_PARAM_CONSTRAINT_CSV,
    FA_OPTIMIZER_CSV,
    FA_REPORT_PDF,
    FA_WINDOW_SAMPLE_N,
    FA_OPT_N_WINDOWS,
    ROLLING_RESULTS_CSV,
    VALIDATION_CSV,
)
from utils import get_logger, print_table, section_header
from src.failure_analysis import FailureAnalysisFramework

logger = get_logger(__name__)


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 4 — LPPLS Failure Analysis Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--steps", nargs="+", type=int, default=list(range(1, 9)),
        metavar="N",
        help="Which steps to run (default: 1 2 3 4 5 6 7 8).  "
             "Step 8 (report) is always generated if plots are enabled.",
    )
    p.add_argument(
        "--fast", action="store_true",
        help="Use n_sample=50 windows per configuration (quick smoke-test).",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Re-run selected steps even if cached CSV exists.",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip all matplotlib visualisations and PDF generation.",
    )
    p.add_argument(
        "--no-recompute", action="store_true",
        help="Load existing CSVs only; do not run any computation.",
    )
    return p.parse_args()


# ===========================================================================
# Loaders
# ===========================================================================

def _load_price() -> pd.DataFrame:
    if not CLEANED_DATA_PATH.exists():
        logger.error("cleaned_nifty.csv not found — run 'python main.py' first")
        sys.exit(1)
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    logger.info("Loaded cleaned_nifty.csv: %d rows", len(df))
    return df


def _load_indicator() -> pd.DataFrame:
    if not BUBBLE_INDICATOR_CSV.exists():
        logger.error("bubble_indicator.csv not found — run 'python run_phase2.py' first")
        sys.exit(1)
    df = pd.read_csv(BUBBLE_INDICATOR_CSV)
    logger.info("Loaded bubble_indicator.csv: %d rows", len(df))
    return df


def _load_rolling() -> pd.DataFrame:
    if not ROLLING_RESULTS_CSV.exists():
        logger.error("rolling_lppls_results.csv not found — run 'python run_rolling.py' first")
        sys.exit(1)
    df = pd.read_csv(ROLLING_RESULTS_CSV)
    logger.info("Loaded rolling_lppls_results.csv: %d rows", len(df))
    return df


def _load_validated() -> pd.DataFrame:
    if not VALIDATION_CSV.exists():
        logger.error("historical_validation.csv not found — run 'python run_phase3.py' first")
        sys.exit(1)
    df = pd.read_csv(VALIDATION_CSV)
    logger.info("Loaded historical_validation.csv: %d rows", len(df))
    return df


def _load_events() -> pd.DataFrame:
    if not BUBBLE_EVENTS_CSV.exists():
        logger.warning("bubble_events.csv not found — event inspection will be skipped")
        return pd.DataFrame()
    df = pd.read_csv(BUBBLE_EVENTS_CSV)
    logger.info("Loaded bubble_events.csv: %d events", len(df))
    return df


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    args = _parse_args()

    section_header("LPPLS Research Pipeline  —  Phase 4", width=68)

    config_rows: list[tuple[str, Any]] = [
        ("Steps",          str(args.steps)),
        ("Fast mode",      str(args.fast)),
        ("Force rerun",    str(args.force)),
        ("Plots",          "disabled" if args.no_plots else "enabled"),
        ("Output dir",     str(FA_WINDOW_LENGTH_CSV.parent)),
    ]
    section_header("Phase 4 Configuration", width=68)
    print_table(config_rows, title="Settings")

    # ── Load data ────────────────────────────────────────────────────────
    section_header("Loading Input Data", width=68)
    price_df     = _load_price()
    indicator_df = _load_indicator()
    rolling_df   = _load_rolling()
    validated_df = _load_validated()
    events_df    = _load_events()

    # ── Fast mode: smaller sample sizes ──────────────────────────────────
    n_sample      = 50  if args.fast else FA_WINDOW_SAMPLE_N
    n_opt_windows = 10  if args.fast else FA_OPT_N_WINDOWS
    if args.fast:
        logger.info("Fast mode: n_sample=%d windows, n_opt_windows=%d", n_sample, n_opt_windows)

    # ── Build framework ──────────────────────────────────────────────────
    fa = FailureAnalysisFramework(
        price_df=price_df,
        indicator_df=indicator_df,
        rolling_df=rolling_df,
        validated_df=validated_df,
        events_df=events_df,
        n_sample=n_sample,
        n_opt_windows=n_opt_windows,
    )

    # ── Load-only mode ───────────────────────────────────────────────────
    if args.no_recompute:
        section_header("Load-only mode — reading cached CSVs", width=68)
        if FA_WINDOW_LENGTH_CSV.exists():
            fa._window_study  = pd.read_csv(FA_WINDOW_LENGTH_CSV)
        if FA_PARAM_CONSTRAINT_CSV.exists():
            fa._param_study   = pd.read_csv(FA_PARAM_CONSTRAINT_CSV)
        if FA_OPTIMIZER_CSV.exists():
            fa._optimizer_cmp = pd.read_csv(FA_OPTIMIZER_CSV)
        if FA_FAILURE_CSV.exists():
            fa._failure_cats  = pd.read_csv(FA_FAILURE_CSV)
        if FA_CROSS_MARKET_CSV.exists():
            fa._cross_market  = pd.read_csv(FA_CROSS_MARKET_CSV)
        fa.run_step4()   # Step 4 is always regenerated (no CSV cache for events)
        fa.summary()
        if not args.no_plots:
            section_header("Generating Report PDF", width=68)
            fa.plot_all()
        return

    # ── Computation steps ────────────────────────────────────────────────
    computation_steps = [s for s in args.steps if s != 8]
    if computation_steps:
        section_header("Running Computation Steps", width=68)
        fa.run(steps=computation_steps, force=args.force)

    # ── Summary ──────────────────────────────────────────────────────────
    section_header("Failure Analysis Summary", width=68)
    fa.summary()

    # ── Report / Plots ───────────────────────────────────────────────────
    if not args.no_plots and (8 in args.steps or args.steps == list(range(1, 9))):
        section_header("Generating Report PDF  (Step 8)", width=68)
        fa.run_step4()   # always refresh event profiles before plotting
        fa.plot_all()
        logger.info("Report: %s", FA_REPORT_PDF)

    # ── Done ─────────────────────────────────────────────────────────────
    section_header("Phase 4 complete", width=68)
    logger.info(
        "Output directory: %s",
        FA_WINDOW_LENGTH_CSV.parent,
    )
    step_files = [
        ("window_length_results.csv",      FA_WINDOW_LENGTH_CSV),
        ("parameter_constraint_results.csv", FA_PARAM_CONSTRAINT_CSV),
        ("optimizer_comparison.csv",        FA_OPTIMIZER_CSV),
        ("failure_analysis.csv",            FA_FAILURE_CSV),
        ("cross_market_results.csv",        FA_CROSS_MARKET_CSV),
        ("LPPLS_failure_report.pdf",        FA_REPORT_PDF),
    ]
    for label, path in step_files:
        status = "OK" if path.exists() else "missing"
        size   = f"{path.stat().st_size // 1024} KB" if path.exists() else "--"
        logger.info("  %-42s %s  %s", label, status, size)


if __name__ == "__main__":
    main()
