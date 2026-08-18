"""
run_phase1b2.py
---------------
Entry point for Phase 1B.2 — LPPLS Validation & Diagnostic Framework.

Execution order
---------------
Step 1+2  Download / load Phase-1A output, rebuild rolling windows.
Step 3    Run parameter sweep (6 tc × 5 m × 5 ω = 150 evaluations).
Step 4    Rank models, display Top-20 table.
Step 5    Residual analysis on the best model (4-panel plot).
Step 6    Actual vs predicted plot (2-panel).
Step 7    Heatmaps: R² and SSE over (m, tc) for each ω.
Step 8    Sensitivity analysis: perturb tc, m, ω around baseline.
Step 9    Export validation_results.csv + best_model_summary.txt.

Usage
-----
    python run_phase1b2.py

Prerequisites
-------------
Phase 1A must have been executed first so that data/cleaned_nifty.csv exists.
If not present, run:  python main.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path bootstrap so both Phase-1A modules and src/ are importable.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Phase-1A imports (untouched)
from config import (
    BEST_MODEL_SUMMARY_PATH,
    CLEANED_DATA_PATH,
    DEFAULT_WINDOW_SIZE,
    SENSITIVITY_BASELINE,
    SENSITIVITY_M_DELTAS,
    SENSITIVITY_OMEGA_DELTAS,
    SENSITIVITY_TC_DELTAS,
    SWEEP_M,
    SWEEP_OMEGA,
    SWEEP_TC,
    TOP_N_MODELS,
    VALIDATION_RESULTS_PATH,
)
from preprocessing import generate_rolling_windows
from utils import get_logger, print_table, section_header

# Phase-1B.1 imports (untouched)
from src.lppls import (
    build_design_matrix,
    predict_lppls,
)
from src.math_utils import FloatArray, create_time_index
from src.linear_solver import extract_linear_params, solve_ols

# Phase-1B.2 imports (new)
from src.diagnostics import (
    compute_all_metrics,
    recover_amplitude_and_phase,
)
from src.validation import (
    export_results,
    get_best_model,
    get_top_n_models,
    run_parameter_sweep,
    run_sensitivity_analysis,
)
from src.validation_plots import (
    plot_actual_vs_predicted,
    plot_heatmaps,
    plot_residual_analysis,
    plot_sensitivity,
)

logger = get_logger(__name__)


# ===========================================================================
# Helpers
# ===========================================================================

def _load_data_and_windows() -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Load cleaned CSV and regenerate rolling windows."""
    if not CLEANED_DATA_PATH.exists():
        logger.error(
            "Cleaned data not found at %s.  Run 'python main.py' first.",
            CLEANED_DATA_PATH,
        )
        sys.exit(1)

    logger.info("Loading %s …", CLEANED_DATA_PATH)
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    logger.info(
        "Loaded %d rows  (%s → %s)",
        len(df),
        df["Date"].iloc[0].strftime("%Y-%m-%d"),
        df["Date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    windows = generate_rolling_windows(df, window_size=DEFAULT_WINDOW_SIZE)
    logger.info("%d rolling windows available.", len(windows))
    return df, windows


def _print_top_models(top: pd.DataFrame) -> None:
    """Pretty-print the top-N ranking table."""
    float_cols = ["A", "B", "C", "phi", "SSE", "RMSE", "R2"]
    fmt = top.copy()
    for col in float_cols:
        if col in fmt.columns:
            if col == "SSE":
                fmt[col] = fmt[col].apply(lambda x: f"{x:.4e}")
            elif col in ("RMSE",):
                fmt[col] = fmt[col].apply(lambda x: f"{x:.6f}")
            elif col == "R2":
                fmt[col] = fmt[col].apply(lambda x: f"{x:.6f}")
            else:
                fmt[col] = fmt[col].apply(lambda x: f"{x:+.4f}")
    print(fmt.to_string(index=True))
    print()


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    """Run the complete Phase 1B.2 validation pipeline."""
    section_header("LPPLS Research Pipeline  —  Phase 1B.2", width=65)

    # ------------------------------------------------------------------
    # Step 1 — Load data and windows
    # ------------------------------------------------------------------
    section_header("Step 1 — Load Data & Generate Windows", width=65)
    _, windows = _load_data_and_windows()

    # Use the first rolling window for all diagnostics in this phase.
    # Phase 1C will generalise this across all windows.
    window: pd.DataFrame = windows[0]
    n: int = len(window)
    logger.info(
        "Using window 0:  %d rows  (%s → %s)",
        n,
        window["Date"].iloc[0].strftime("%Y-%m-%d"),
        window["Date"].iloc[-1].strftime("%Y-%m-%d"),
    )

    # ------------------------------------------------------------------
    # Steps 2+3 — Parameter Sweep  (6 tc × 5 m × 5 ω = 150 evaluations)
    # ------------------------------------------------------------------
    section_header("Steps 2+3 — Parameter Sweep  (150 evaluations)", width=65)
    logger.info(
        "tc values   : %s", SWEEP_TC,
    )
    logger.info(
        "m values    : %s", SWEEP_M,
    )
    logger.info(
        "omega values: %s", SWEEP_OMEGA,
    )

    results: pd.DataFrame = run_parameter_sweep(
        window=window,
        tc_values=SWEEP_TC,
        m_values=SWEEP_M,
        omega_values=SWEEP_OMEGA,
    )

    n_total   = len(results)
    n_success = int((~results["OLS_Failed"].astype(bool)).sum())
    n_failed  = n_total - n_success

    sweep_summary: list[tuple[str, Any]] = [
        ("Total evaluations",     n_total),
        ("Successful OLS solves", n_success),
        ("Failed / skipped",      n_failed),
        ("R² range (valid fits)",
         f"[{results['R2'].min():.4f},  {results['R2'].max():.4f}]"),
        ("SSE range (valid fits)",
         f"[{results['SSE'].min():.4e},  {results['SSE'].max():.4e}]"),
        ("Cond# range (valid)",
         f"[{results['Condition_Number'].min():.3e},  "
         f"{results['Condition_Number'].max():.3e}]"),
    ]
    print_table(sweep_summary, title="Sweep Summary")

    # ------------------------------------------------------------------
    # Step 4  (mapping) — Numerical stability overview per parameter
    # ------------------------------------------------------------------
    section_header("Step 7 — Numerical Stability Overview", width=65)
    stability_cols = ["tc", "m", "omega", "Condition_Number", "Rank_X",
                      "Has_NaN", "Has_Inf", "OLS_Failed"]
    print(results[stability_cols].to_string(index=False, max_rows=30))
    print()

    # ------------------------------------------------------------------
    # Step 5 — Rankings
    # ------------------------------------------------------------------
    section_header("Step 5 — Top 20 Models  (ranked by SSE ↑)", width=65)
    top_sse = get_top_n_models(results, n=TOP_N_MODELS, sort_by="SSE", ascending=True)
    _print_top_models(top_sse)

    section_header("Step 5 — Top 20 Models  (ranked by R² ↓)", width=65)
    top_r2 = get_top_n_models(results, n=TOP_N_MODELS, sort_by="R2", ascending=False)
    _print_top_models(top_r2)

    # ------------------------------------------------------------------
    # Identify best model
    # ------------------------------------------------------------------
    best = get_best_model(results)
    best_tc    = float(best["tc"])
    best_m     = float(best["m"])
    best_omega = float(best["omega"])
    best_A     = float(best["A"])
    best_B     = float(best["B"])
    best_C1    = float(best["C1"])
    best_C2    = float(best["C2"])
    best_C     = float(best["C"])
    best_phi   = float(best["phi"])

    best_params: list[tuple[str, Any]] = [
        ("tc",          f"{best_tc:.4f}"),
        ("m",           f"{best_m:.4f}"),
        ("omega (ω)",   f"{best_omega:.4f}"),
        ("A",           f"{best_A:+.6f}"),
        ("B",           f"{best_B:+.6f}"),
        ("C1",          f"{best_C1:+.6f}"),
        ("C2",          f"{best_C2:+.6f}"),
        ("C",           f"{best_C:.6f}"),
        ("phi (φ)",     f"{best_phi:.6f} rad"),
        ("SSE",         f"{best['SSE']:.6e}"),
        ("RMSE",        f"{best['RMSE']:.6f}"),
        ("MAE",         f"{best['MAE']:.6f}"),
        ("R²",          f"{best['R2']:.6f}"),
        ("Adj R²",      f"{best['Adj_R2']:.6f}"),
        ("Max|resid|",  f"{best['Max_Abs_Residual']:.6f}"),
        ("Cond#(XᵀX)",  f"{best['Condition_Number']:.4e}"),
        ("Rank(X)",     int(best["Rank_X"])),
    ]
    print_table(best_params, title="Best Model  (lowest SSE)")

    # Re-compute the best prediction + residuals for plotting
    t_best: FloatArray   = create_time_index(window)
    y_best: FloatArray   = window["Log_Close"].to_numpy(dtype=np.float64)
    y_pred_best: FloatArray = predict_lppls(
        t_best, best_A, best_B, best_C1, best_C2,
        best_tc, best_m, best_omega,
    )
    residuals_best: FloatArray = y_best - y_pred_best

    # ------------------------------------------------------------------
    # Step 3 — Residual Analysis (best model)
    # ------------------------------------------------------------------
    section_header("Step 3 — Residual Analysis  (best model)", width=65)
    plot_residual_analysis(
        window=window,
        residuals=residuals_best,
        tc=best_tc, m=best_m, omega=best_omega,
    )

    # ------------------------------------------------------------------
    # Step 4 — Actual vs Predicted (best model)
    # ------------------------------------------------------------------
    section_header("Step 4 — Prediction Quality  (best model)", width=65)
    plot_actual_vs_predicted(
        window=window,
        y_actual=y_best,
        y_pred=y_pred_best,
        tc=best_tc, m=best_m, omega=best_omega,
        A=best_A, B=best_B, C=best_C, phi=best_phi,
    )

    # ------------------------------------------------------------------
    # Step 6 — Heatmaps (one pair per ω value)
    # ------------------------------------------------------------------
    section_header("Step 6 — Heatmaps  (R² and SSE per ω)", width=65)
    plot_heatmaps(results, omega_values=SWEEP_OMEGA)

    # ------------------------------------------------------------------
    # Step 8 — Sensitivity Analysis
    # ------------------------------------------------------------------
    section_header("Step 8 — Sensitivity Analysis", width=65)
    logger.info(
        "Baseline:  tc=%s  m=%s  omega=%s",
        SENSITIVITY_BASELINE["tc"],
        SENSITIVITY_BASELINE["m"],
        SENSITIVITY_BASELINE["omega"],
    )
    sensitivity = run_sensitivity_analysis(
        window=window,
        baseline=SENSITIVITY_BASELINE,
        tc_deltas=SENSITIVITY_TC_DELTAS,
        m_deltas=SENSITIVITY_M_DELTAS,
        omega_deltas=SENSITIVITY_OMEGA_DELTAS,
    )
    # Print numerical tables before the plots
    for param, df_sens in sensitivity.items():
        print(f"\n  {param} sensitivity:")
        print(df_sens.to_string(index=False, float_format=lambda x: f"{x:.6e}"
                                if abs(x) < 1e-3 or abs(x) > 1e4 else f"{x:.6f}"))
    print()
    plot_sensitivity(sensitivity, baseline=SENSITIVITY_BASELINE)

    # ------------------------------------------------------------------
    # Step 9 — Export
    # ------------------------------------------------------------------
    section_header("Step 9 — Export Results", width=65)
    export_results(
        results=results,
        best=best,
        window=window,
        output_csv=VALIDATION_RESULTS_PATH,
        output_txt=BEST_MODEL_SUMMARY_PATH,
    )
    logger.info("CSV saved  →  %s", VALIDATION_RESULTS_PATH)
    logger.info("TXT saved  →  %s", BEST_MODEL_SUMMARY_PATH)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    section_header("Phase 1B.2 complete", width=65)
    logger.info(
        "Validation framework finished.  "
        "Best model:  tc=%.1f  m=%.3f  ω=%.3f  R²=%.4f",
        best_tc, best_m, best_omega, best["R2"],
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        logger.error("Phase 1B.2 failed: %s", exc, exc_info=True)
        sys.exit(1)
