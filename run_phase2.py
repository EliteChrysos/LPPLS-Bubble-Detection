"""
run_phase2.py
-------------
Entry point for Phase 2 — Bubble Confidence Engine.

Reads the Phase 1D rolling LPPLS results, computes four orthogonal sub-scores,
fuses them into a composite Bubble Score (0–100), classifies each window into
a regime and confidence band, detects historical bubble episodes, and exports
a complete indicator dataset together with visualisations.

This script never generates buy or sell signals.
The output is a probabilistic risk indicator intended to be combined in later
phases with India VIX, PCR, FII/DII flows, breadth, and sector momentum.

Usage
-----
Full run (compute + classify + plot + save):
    python run_phase2.py

Load from previously saved CSV (re-plot / re-analyse):
    python run_phase2.py --load-only

Suppress plots (headless / CI environment):
    python run_phase2.py --no-plots

Override composite weights:
    python run_phase2.py --weights 0.4 0.3 0.2 0.1
    (order: quality  physics  proximity  stability)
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
    BUBBLE_DASHBOARD_TXT,
    BUBBLE_EVENTS_CSV,
    BUBBLE_INDICATOR_CSV,
    BUBBLE_WEIGHT_PHYSICS,
    BUBBLE_WEIGHT_PROXIMITY,
    BUBBLE_WEIGHT_QUALITY,
    BUBBLE_WEIGHT_STABILITY,
    ROLLING_RESULTS_CSV,
)
from utils import get_logger, print_table, section_header
from src.bubble_indicator import BubbleIndicator

logger = get_logger(__name__)


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 2 — LPPLS Bubble Confidence Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--load-only", action="store_true",
        help="Skip re-computation; load existing bubble_indicator.csv and re-plot.",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Suppress all matplotlib windows (headless / CI).",
    )
    p.add_argument(
        "--weights", nargs=4, type=float, default=None,
        metavar=("QUALITY", "PHYSICS", "PROXIMITY", "STABILITY"),
        help=(
            "Override default composite weights (must sum to 1.0).  "
            f"Defaults: {BUBBLE_WEIGHT_QUALITY} {BUBBLE_WEIGHT_PHYSICS} "
            f"{BUBBLE_WEIGHT_PROXIMITY} {BUBBLE_WEIGHT_STABILITY}"
        ),
    )
    return p.parse_args()


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    args = _parse_args()

    section_header("LPPLS Research Pipeline  —  Phase 2", width=65)

    # ------------------------------------------------------------------
    # Resolve weights
    # ------------------------------------------------------------------
    if args.weights is not None:
        w_q, w_ph, w_pr, w_st = args.weights
        total = w_q + w_ph + w_pr + w_st
        if abs(total - 1.0) > 1e-6:
            logger.error(
                "Weights must sum to 1.0, got %.4f.  "
                "Received: %s", total, args.weights
            )
            sys.exit(1)
        weights = {
            "quality":   w_q,
            "physics":   w_ph,
            "proximity": w_pr,
            "stability": w_st,
        }
    else:
        weights = {
            "quality":   BUBBLE_WEIGHT_QUALITY,
            "physics":   BUBBLE_WEIGHT_PHYSICS,
            "proximity": BUBBLE_WEIGHT_PROXIMITY,
            "stability": BUBBLE_WEIGHT_STABILITY,
        }

    weight_rows: list[tuple[str, Any]] = [
        ("Quality   (R², RMSE, convergence, cond#)", f"{weights['quality']:.2f}"),
        ("Physics   (m, ω interior distance)",        f"{weights['physics']:.2f}"),
        ("Proximity (days until predicted tc)",        f"{weights['proximity']:.2f}"),
        ("Stability (rolling parameter consistency)",  f"{weights['stability']:.2f}"),
        ("Total",                                      f"{sum(weights.values()):.2f}"),
    ]
    section_header("Composite Score Weights", width=65)
    print_table(weight_rows, title="Bubble Score Weights")

    # ------------------------------------------------------------------
    # Load-only path
    # ------------------------------------------------------------------
    if args.load_only:
        section_header("Load-only mode — reading bubble_indicator.csv", width=65)
        if not BUBBLE_INDICATOR_CSV.exists():
            logger.error(
                "bubble_indicator.csv not found at %s.  "
                "Run without --load-only first.", BUBBLE_INDICATOR_CSV
            )
            sys.exit(1)

        bi = BubbleIndicator.load(BUBBLE_INDICATOR_CSV)
        bi.summary()
        if not args.no_plots:
            bi.plot_dashboard()
        return

    # ------------------------------------------------------------------
    # Load Phase 1D rolling results
    # ------------------------------------------------------------------
    section_header("Loading Phase 1D rolling LPPLS results", width=65)
    if not ROLLING_RESULTS_CSV.exists():
        logger.error(
            "rolling_lppls_results.csv not found at %s.  "
            "Run 'python run_phase1d.py' first.", ROLLING_RESULTS_CSV
        )
        sys.exit(1)

    rolling_df = pd.read_csv(ROLLING_RESULTS_CSV)
    logger.info(
        "Loaded %d rows  (%s → %s)",
        len(rolling_df),
        rolling_df["window_end_date"].min(),
        rolling_df["window_end_date"].max(),
    )

    # ------------------------------------------------------------------
    # Step 1–4: Compute sub-scores
    # ------------------------------------------------------------------
    section_header("Computing Sub-Scores", width=65)
    logger.info("Step 1 — Quality Score   (R², RMSE, convergence, condition number)")
    logger.info("Step 2 — Physics Score   (m and ω interior distance)")
    logger.info("Step 3 — Crash Proximity (tc_horizon → score)")
    logger.info("Step 4 — Stability Score (rolling parameter consistency)")

    bi = BubbleIndicator(rolling_df)
    bi.compute_scores(weights=weights)
    logger.info("Sub-scores computed.")

    # ------------------------------------------------------------------
    # Step 5–7: Composite score + classify
    # ------------------------------------------------------------------
    section_header("Classifying Regimes and Confidence", width=65)
    bi.classify()
    logger.info("Bubble Score, regime, confidence, and bubble events ready.")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    section_header("Bubble Indicator Summary", width=65)
    bi.summary()

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    if not args.no_plots:
        section_header("Phase 2 Visualisations  (8 charts)", width=65)
        bi.plot_dashboard()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    section_header("Saving Results", width=65)
    bi.save(
        indicator_csv=BUBBLE_INDICATOR_CSV,
        events_csv=BUBBLE_EVENTS_CSV,
        dashboard_txt=BUBBLE_DASHBOARD_TXT,
    )
    logger.info("Indicator CSV  →  %s", BUBBLE_INDICATOR_CSV)
    logger.info("Events CSV     →  %s", BUBBLE_EVENTS_CSV)
    logger.info("Dashboard TXT  →  %s", BUBBLE_DASHBOARD_TXT)

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    section_header("Phase 2 complete", width=65)
    res = bi.results
    ev  = bi.bubble_events
    logger.info(
        "Bubble Score: mean=%.1f  max=%.1f  |  "
        "%d episode(s) detected  |  saved to %s",
        res["Bubble_Score"].mean(),
        res["Bubble_Score"].max(),
        len(ev),
        BUBBLE_INDICATOR_CSV,
    )


if __name__ == "__main__":
    main()
