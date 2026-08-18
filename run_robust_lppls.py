"""
run_robust_lppls.py
-------------------
Phase 6 — Robust LPPLS Fitting Framework CLI.

Usage
-----
  python run_robust_lppls.py                        # all steps
  python run_robust_lppls.py --steps 1              # boundary analysis only
  python run_robust_lppls.py --steps 1 5            # boundary + neighbourhood
  python run_robust_lppls.py --fast                 # reduced sample (quick test)
  python run_robust_lppls.py --no-plots             # skip PDF report
  python run_robust_lppls.py --no-recompute         # load cached CSVs
  python run_robust_lppls.py --n-compare 50         # override sample size
  python run_robust_lppls.py --n-bootstrap 20       # override bootstrap windows
  python run_robust_lppls.py --n-boot-reps 50       # override bootstrap reps

Steps
-----
  1  Boundary Analysis
  2  New 3-Stage Optimizer (DE + L-BFGS-B + Trust-Constr)
  5  Neighbourhood Consistency
  6  Bootstrap Stability
  7  Parameter Confidence
  8  Robust Fit Score
  9  Comparison Report
  10 PDF Report
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from config import (
    DATA_DIR,
    RESULTS_DIR,
    ROBUST_DIR,
    ROBUST_RESULTS_CSV,
    ROBUST_COMPARISON_CSV,
    ROBUST_BOOTSTRAP_CSV,
    ROBUST_PARAM_CONF_CSV,
    ROBUST_REPORT_PDF,
    ROBUST_N_COMPARE_WINDOWS,
    ROBUST_BOOTSTRAP_N_WINDOWS,
    ROBUST_BOOTSTRAP_N_REPS,
)
from utils import get_logger

logger = get_logger("run_robust_lppls")

ALL_STEPS = [1, 2, 5, 6, 7, 8, 9, 10]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 6 — Robust LPPLS Fitting Framework",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--steps", nargs="*", type=int, default=None,
        metavar="N",
        help="Steps to run (1 2 5 6 7 8 9 10). Default: all steps.",
    )
    p.add_argument(
        "--fast", action="store_true",
        help="Fast mode: n_compare=20, n_bootstrap=10, n_boot_reps=20",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip PDF report generation (step 10)",
    )
    p.add_argument(
        "--no-recompute", action="store_true",
        help="Skip steps whose output CSVs already exist",
    )
    p.add_argument(
        "--n-compare", type=int, default=None,
        help=f"Number of windows for optimizer comparison (default: {ROBUST_N_COMPARE_WINDOWS})",
    )
    p.add_argument(
        "--n-bootstrap", type=int, default=None,
        help=f"Number of windows for bootstrap study (default: {ROBUST_BOOTSTRAP_N_WINDOWS})",
    )
    p.add_argument(
        "--n-boot-reps", type=int, default=None,
        help=f"Bootstrap replications per window (default: {ROBUST_BOOTSTRAP_N_REPS})",
    )
    p.add_argument(
        "--window-size", type=int, default=100,
        help="Rolling window size (default: 100)",
    )
    return p.parse_args()


def _load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        logger.error("Required file not found: %s", path)
        sys.exit(1)
    df = pd.read_csv(path)
    logger.info("Loaded %-40s  %d rows  %d cols", name, len(df), len(df.columns))
    return df


def _cache_hit(path: Path, step: int, no_recompute: bool) -> bool:
    if no_recompute and path.exists():
        logger.info("Step %d: cache hit (%s) - skipping", step, path.name)
        return True
    return False


def main() -> None:
    args = _parse_args()
    t0_total = time.time()

    ROBUST_DIR.mkdir(parents=True, exist_ok=True)

    steps = set(args.steps if args.steps is not None else ALL_STEPS)
    if args.no_plots and 10 in steps:
        steps.discard(10)

    # Resolve sample sizes
    n_compare   = args.n_compare   or (20  if args.fast else ROBUST_N_COMPARE_WINDOWS)
    n_bootstrap = args.n_bootstrap or (10  if args.fast else ROBUST_BOOTSTRAP_N_WINDOWS)
    n_boot_reps = args.n_boot_reps or (20  if args.fast else ROBUST_BOOTSTRAP_N_REPS)

    logger.info("=" * 64)
    logger.info("Phase 6 — Robust LPPLS Fitting Framework")
    logger.info("  Steps:      %s", sorted(steps))
    logger.info("  n_compare:  %d", n_compare)
    logger.info("  n_bootstrap:%d  reps=%d", n_bootstrap, n_boot_reps)
    logger.info("  window_size:%d", args.window_size)
    logger.info("  fast mode:  %s", args.fast)
    logger.info("=" * 64)

    # ── Load base data ────────────────────────────────────────────────────
    price_df       = _load_csv(DATA_DIR / "cleaned_nifty.csv",           "cleaned_nifty.csv")
    old_results_df = _load_csv(RESULTS_DIR / "rolling_lppls_results.csv","rolling_lppls_results.csv")

    # ── Instantiate framework ─────────────────────────────────────────────
    from src.robust_analysis import RobustLPPLSFramework
    framework = RobustLPPLSFramework(
        price_df       = price_df,
        old_results_df = old_results_df,
        log_price_col  = "Log_Close",
        window_size    = args.window_size,
        n_compare      = n_compare,
        n_bootstrap    = n_bootstrap,
        n_boot_reps    = n_boot_reps,
    )

    # ── Step 1: Boundary Analysis ─────────────────────────────────────────
    if 1 in steps:
        t0 = time.time()
        logger.info("Step 1: Boundary Analysis ...")
        framework.run_step1_boundary()
        logger.info("Step 1 done in %.1fs", time.time() - t0)

    # ── Step 2: New optimizer ─────────────────────────────────────────────
    if 2 in steps:
        if _cache_hit(ROBUST_RESULTS_CSV, 2, args.no_recompute):
            framework.new_results_df = pd.read_csv(ROBUST_RESULTS_CSV)
            # Re-add boundary analysis to cached new results
            from src.robust_analysis import analyze_boundaries
            framework.new_results_df = analyze_boundaries(framework.new_results_df)
        else:
            t0 = time.time()
            logger.info("Step 2: New 3-Stage Optimizer (%d windows) ...", n_compare)
            framework.run_step2_new_optimizer()
            framework.new_results_df.to_csv(ROBUST_RESULTS_CSV, index=False)
            logger.info("Step 2 done in %.1fs  -> %s", time.time() - t0, ROBUST_RESULTS_CSV.name)

    # ── Step 5: Neighbourhood ─────────────────────────────────────────────
    if 5 in steps:
        t0 = time.time()
        logger.info("Step 5: Neighbourhood Consistency ...")
        # Ensure boundary_df is populated
        if framework.boundary_df is None:
            from src.robust_analysis import analyze_boundaries
            framework.boundary_df = analyze_boundaries(old_results_df)
        framework.run_step5_neighbourhood()
        logger.info("Step 5 done in %.1fs", time.time() - t0)

    # ── Step 6: Bootstrap ─────────────────────────────────────────────────
    if 6 in steps:
        if _cache_hit(ROBUST_BOOTSTRAP_CSV, 6, args.no_recompute):
            framework.bootstrap_df = pd.read_csv(ROBUST_BOOTSTRAP_CSV)
        else:
            t0 = time.time()
            logger.info("Step 6: Bootstrap Stability (%d windows x %d reps) ...",
                        n_bootstrap, n_boot_reps)
            framework.run_step6_bootstrap()
            if framework.bootstrap_df is not None:
                framework.bootstrap_df.to_csv(ROBUST_BOOTSTRAP_CSV, index=False)
            logger.info("Step 6 done in %.1fs  -> %s", time.time() - t0, ROBUST_BOOTSTRAP_CSV.name)

    # ── Step 7: Parameter Confidence ─────────────────────────────────────
    if 7 in steps:
        if _cache_hit(ROBUST_PARAM_CONF_CSV, 7, args.no_recompute):
            framework.confidence_df = pd.read_csv(ROBUST_PARAM_CONF_CSV)
        else:
            t0 = time.time()
            logger.info("Step 7: Parameter Confidence (SE/CI/CV) ...")
            framework.run_step7_confidence()
            if framework.confidence_df is not None:
                framework.confidence_df.to_csv(ROBUST_PARAM_CONF_CSV, index=False)
            logger.info("Step 7 done in %.1fs  -> %s", time.time() - t0, ROBUST_PARAM_CONF_CSV.name)

    # ── Step 8: Robust Scores ─────────────────────────────────────────────
    if 8 in steps and framework.new_results_df is not None:
        t0 = time.time()
        logger.info("Step 8: Computing Robust Fit Scores ...")
        framework.run_step8_scores()
        # Overwrite results CSV with scores
        framework.new_results_df.to_csv(ROBUST_RESULTS_CSV, index=False)
        logger.info("Step 8 done in %.1fs", time.time() - t0)

    # ── Step 9: Comparison Report ─────────────────────────────────────────
    if 9 in steps:
        t0 = time.time()
        logger.info("Step 9: Generating Comparison Report ...")
        framework.run_step9_comparison()
        framework.save(
            comparison_csv=ROBUST_COMPARISON_CSV,
        )
        logger.info("Step 9 done in %.1fs  -> %s", time.time() - t0, ROBUST_COMPARISON_CSV.name)

    # ── Step 10: PDF report ───────────────────────────────────────────────
    if 10 in steps and not args.no_plots:
        t0 = time.time()
        logger.info("Step 10: Generating PDF report ...")
        try:
            from src.robust_plots import plot_all_robust
            # Ensure boundary_df is populated for cover page
            if framework.boundary_df is None:
                from src.robust_analysis import analyze_boundaries
                framework.boundary_df = analyze_boundaries(old_results_df)
            plot_all_robust(framework, ROBUST_REPORT_PDF)
            logger.info("Step 10 done in %.1fs  -> %s", time.time() - t0, ROBUST_REPORT_PDF.name)
        except Exception as exc:
            logger.error("PDF generation failed: %s", exc)

    # ── Print summary ──────────────────────────────────────────────────────
    framework.summary()

    logger.info("=" * 64)
    logger.info("Phase 6 complete in %.1fs", time.time() - t0_total)
    logger.info("Outputs:")
    for path in [ROBUST_RESULTS_CSV, ROBUST_COMPARISON_CSV, ROBUST_BOOTSTRAP_CSV,
                 ROBUST_PARAM_CONF_CSV, ROBUST_REPORT_PDF]:
        status = "OK" if path.exists() else "MISSING"
        logger.info("  [%s]  %s", status, path)


if __name__ == "__main__":
    main()
