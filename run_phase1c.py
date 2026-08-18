"""
run_phase1c.py
--------------
Entry point for Phase 1C — LPPLS Nonlinear Optimisation.

Execution order
---------------
1.  Load the Phase-1A cleaned dataset.
2.  Re-generate rolling windows.
3.  Select the first window for this single-window demonstration.
4.  Instantiate LPPLSFitter and run multi-start L-BFGS-B.
5.  Print the optimisation report (Step 7).
6.  Render all diagnostic plots (Step 6).
7.  Export optimized_lppls.csv and optimization_report.txt (Step 8).

Usage
-----
    python run_phase1c.py

Prerequisites
-------------
Phase 1A must have produced data/cleaned_nifty.csv.
Run ``python main.py`` if it is absent.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    CLEANED_DATA_PATH,
    DEFAULT_WINDOW_SIZE,
    OPTIM_M_BOUNDS,
    OPTIM_OMEGA_BOUNDS,
    OPTIM_REPORT_TXT,
    OPTIM_RESULTS_CSV,
    OPTIM_START_M,
    OPTIM_START_OMEGA,
    OPTIM_START_TC_OFFSETS,
    OPTIM_TC_MARGIN_HIGH,
    OPTIM_TC_MARGIN_LOW,
)
from preprocessing import generate_rolling_windows
from utils import get_logger, print_table, section_header

from src.optimizer import (
    LPPLSFitter,
    export_optimization_results,
    get_best_result,
    results_to_dataframe,
)

logger = get_logger(__name__)


# ===========================================================================
# Helpers
# ===========================================================================

def _print_opt_report(fitter: LPPLSFitter) -> None:
    """Print the Step-7 optimisation report to stdout."""
    best = fitter.best_result

    section_header("Step 7 — Optimisation Report", width=65)

    param_rows: list[tuple[str, Any]] = [
        ("── Nonlinear Parameters (optimised) ──", ""),
        ("tc",                f"{best.tc:.6f}"),
        ("m",                 f"{best.m:.6f}"),
        ("omega (ω)",         f"{best.omega:.6f}"),
        ("", ""),
        ("── Linear Parameters (OLS at best point) ──", ""),
        ("A",                 f"{best.A:+.8f}"),
        ("B",                 f"{best.B:+.8f}"),
        ("C1",                f"{best.C1:+.8f}"),
        ("C2",                f"{best.C2:+.8f}"),
        ("C  = √(C1²+C2²)",  f"{best.C:.8f}"),
        ("φ  = atan2(C2,C1)", f"{best.phi:.8f} rad"),
        ("", ""),
        ("── Fit Metrics ──", ""),
        ("SSE",               f"{best.SSE:.8e}"),
        ("RMSE",              f"{best.RMSE:.8f}"),
        ("MAE",               f"{best.MAE:.8f}"),
        ("R²",                f"{best.R2:.8f}"),
        ("Adjusted R²",       f"{best.Adj_R2:.8f}"),
        ("Max |residual|",    f"{best.Max_Abs_Residual:.8f}"),
        ("Mean residual",     f"{best.Mean_Residual:.8e}"),
        ("Residual std",      f"{best.Residual_Std:.8f}"),
        ("", ""),
        ("── Optimiser Diagnostics ──", ""),
        ("Converged",         str(best.converged)),
        ("Termination",       best.termination_msg),
        ("Outer iterations",  best.n_iterations),
        ("Function evals",    best.n_fevals),
        ("Elapsed time",      f"{best.elapsed_seconds:.4f} s"),
        ("", ""),
        ("── Starting Point of Best Run ──", ""),
        ("start_tc",          f"{best.start_tc:.4f}"),
        ("start_m",           f"{best.start_m:.4f}"),
        ("start_omega",       f"{best.start_omega:.4f}"),
    ]
    print_table(param_rows)

    # Multi-start summary
    all_r = fitter.all_results
    n_total     = len(all_r)
    n_converged = sum(1 for r in all_r if r.converged)
    n_finite    = sum(1 for r in all_r if np.isfinite(r.SSE))
    total_t     = sum(r.elapsed_seconds for r in all_r
                      if np.isfinite(r.elapsed_seconds))

    summary: list[tuple[str, Any]] = [
        ("Total starts",         n_total),
        ("Converged",            f"{n_converged}  ({100*n_converged/n_total:.1f}%)"),
        ("Finite SSE",           f"{n_finite}  ({100*n_finite/n_total:.1f}%)"),
        ("Total function evals", f"{sum(r.n_fevals for r in all_r):,}"),
        ("Total wall-clock time",f"{total_t:.3f} s"),
        ("Avg time / start",     f"{total_t/n_total:.4f} s"),
    ]
    print_table(summary, title="Multi-Start Summary")

    # Top-5 by SSE
    df = results_to_dataframe(all_r)
    top5_cols = ["start_tc", "start_m", "start_omega", "tc", "m", "omega",
                 "SSE", "R2", "converged", "n_iterations", "elapsed_seconds"]
    top5 = df[top5_cols].head(5)
    print("  Top-5 results by SSE:")
    print(top5.to_string(index=True, float_format=lambda x: f"{x:.5g}"))
    print()


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    """End-to-end Phase 1C pipeline: optimise one rolling window."""
    section_header("LPPLS Research Pipeline  —  Phase 1C", width=65)

    # ------------------------------------------------------------------
    # Load Phase-1A data
    # ------------------------------------------------------------------
    section_header("Step 1 — Load Data", width=65)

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

    windows = generate_rolling_windows(df, window_size=DEFAULT_WINDOW_SIZE)
    logger.info("%d rolling windows generated.", len(windows))

    # Use the first window for this single-window demonstration.
    # Phase 1C rolling-window detection will generalise across all windows.
    window = windows[0]
    n = len(window)
    logger.info(
        "Using window 0:  %d rows  (%s → %s)",
        n,
        window["Date"].iloc[0].strftime("%Y-%m-%d"),
        window["Date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    # ------------------------------------------------------------------
    # Step 2 — Bounds summary
    # ------------------------------------------------------------------
    section_header("Step 2 — Parameter Bounds", width=65)
    t_max = float(n - 1)
    tc_lo = t_max + OPTIM_TC_MARGIN_LOW
    tc_hi = t_max + OPTIM_TC_MARGIN_HIGH

    bounds_rows: list[tuple[str, Any]] = [
        ("Window length N",     n),
        ("t_max = N − 1",       t_max),
        ("tc  ∈",               f"[{tc_lo:.1f},  {tc_hi:.1f}]  "
                                f"(N−1 + [{OPTIM_TC_MARGIN_LOW}, {OPTIM_TC_MARGIN_HIGH}])"),
        ("m   ∈",               f"[{OPTIM_M_BOUNDS[0]}, {OPTIM_M_BOUNDS[1]}]"),
        ("ω   ∈",               f"[{OPTIM_OMEGA_BOUNDS[0]}, {OPTIM_OMEGA_BOUNDS[1]}]"),
        ("Starting tc offsets", OPTIM_START_TC_OFFSETS),
        ("Starting m values",   OPTIM_START_M),
        ("Starting ω values",   OPTIM_START_OMEGA),
        ("Total starts",
         f"{len(OPTIM_START_TC_OFFSETS)} × {len(OPTIM_START_M)} × "
         f"{len(OPTIM_START_OMEGA)} = "
         f"{len(OPTIM_START_TC_OFFSETS)*len(OPTIM_START_M)*len(OPTIM_START_OMEGA)}"),
    ]
    print_table(bounds_rows, title="Optimisation Bounds")

    # ------------------------------------------------------------------
    # Steps 3 + 4 — Multi-start optimisation
    # ------------------------------------------------------------------
    section_header("Steps 3+4 — Multi-Start L-BFGS-B Optimisation", width=65)
    logger.info("Starting multi-start optimisation …")

    fitter = LPPLSFitter(window=window, verbose=True)
    fitter.fit()

    # ------------------------------------------------------------------
    # Step 7 — Report
    # ------------------------------------------------------------------
    _print_opt_report(fitter)

    # ------------------------------------------------------------------
    # Step 6 — Plots
    # ------------------------------------------------------------------
    section_header("Step 6 — Diagnostic Plots", width=65)
    fitter.plot()

    # ------------------------------------------------------------------
    # Step 8 — Export
    # ------------------------------------------------------------------
    section_header("Step 8 — Export Results", width=65)
    export_optimization_results(
        results=fitter.all_results,
        best=fitter.best_result,
        window=window,
        output_csv=OPTIM_RESULTS_CSV,
        output_txt=OPTIM_REPORT_TXT,
    )
    logger.info("CSV  →  %s", OPTIM_RESULTS_CSV)
    logger.info("TXT  →  %s", OPTIM_REPORT_TXT)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    section_header("Phase 1C complete", width=65)
    best = fitter.best_result
    logger.info(
        "Global optimum:  tc=%.4f  m=%.4f  ω=%.4f  "
        "SSE=%.6e  R²=%.6f",
        best.tc, best.m, best.omega, best.SSE, best.R2,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Phase 1C failed: %s", exc, exc_info=True)
        sys.exit(1)
