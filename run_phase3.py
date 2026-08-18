"""
run_phase3.py
-------------
Entry point for Phase 3 — Historical Validation Framework.

Answers the central research question:
    Does the LPPLS Bubble Score have statistically significant predictive
    power for future market corrections in the NIFTY 50?

Execution order
---------------
1.  Load bubble_indicator.csv  (Phase 2 output).
2.  Load cleaned_nifty.csv     (Phase 1A output — price series).
3.  Load bubble_events.csv     (Phase 2 output).
4.  Run the full 10-step ValidationStudy pipeline.
5.  Print summary to stdout.
6.  Render all 6 charts (unless --no-plots).
7.  Save historical_validation.csv, validation_summary.txt, validation_report.pdf.

This script generates NO buy or sell signals.
It is a quantitative research study only.

Usage
-----
Full run:
    python run_phase3.py

Load from saved CSV, re-plot and re-report:
    python run_phase3.py --load-only

Suppress plots:
    python run_phase3.py --no-plots

Override signal threshold (default 60):
    python run_phase3.py --signal-threshold 70

Override correction threshold (default -10 %):
    python run_phase3.py --correction-threshold -0.05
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
    CORRECTION_HORIZON,
    CORRECTION_THRESHOLD,
    SIGNAL_THRESHOLD,
    VALIDATION_CSV,
    VALIDATION_REPORT_PDF,
    VALIDATION_SUMMARY_TXT,
)
from utils import get_logger, print_table, section_header
from src.phase3_engine import ValidationStudy

logger = get_logger(__name__)


# ===========================================================================
# CLI
# ===========================================================================

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 3 — LPPLS Historical Validation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--load-only", action="store_true",
        help="Skip re-computation; load existing historical_validation.csv and re-report.",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Suppress all matplotlib windows and omit PDF generation.",
    )
    p.add_argument(
        "--signal-threshold", type=float, default=SIGNAL_THRESHOLD,
        metavar="SCORE",
        help=(f"Bubble Score threshold for binary classification "
              f"(default: {SIGNAL_THRESHOLD})."),
    )
    p.add_argument(
        "--correction-threshold", type=float, default=CORRECTION_THRESHOLD,
        metavar="FRAC",
        help=(f"Max-drawdown threshold defining a 'correction' "
              f"(negative fraction, default: {CORRECTION_THRESHOLD})."),
    )
    p.add_argument(
        "--correction-horizon", type=int, default=CORRECTION_HORIZON,
        metavar="DAYS",
        help=f"Trading-day horizon for measuring drawdown (default: {CORRECTION_HORIZON}).",
    )
    return p.parse_args()


# ===========================================================================
# Loaders
# ===========================================================================

def _load_indicator() -> pd.DataFrame:
    if not BUBBLE_INDICATOR_CSV.exists():
        logger.error(
            "bubble_indicator.csv not found at %s.  "
            "Run 'python run_phase2.py' first.", BUBBLE_INDICATOR_CSV
        )
        sys.exit(1)
    df = pd.read_csv(BUBBLE_INDICATOR_CSV)
    logger.info("Loaded bubble_indicator.csv: %d rows", len(df))
    return df


def _load_price() -> pd.DataFrame:
    if not CLEANED_DATA_PATH.exists():
        logger.error(
            "cleaned_nifty.csv not found at %s.  "
            "Run 'python main.py' first.", CLEANED_DATA_PATH
        )
        sys.exit(1)
    df = pd.read_csv(CLEANED_DATA_PATH, parse_dates=["Date"])
    logger.info("Loaded cleaned_nifty.csv: %d rows  (%s to %s)",
                len(df),
                df["Date"].iloc[0].strftime("%Y-%m-%d"),
                df["Date"].iloc[-1].strftime("%Y-%m-%d"))
    return df


def _load_events() -> pd.DataFrame:
    if not BUBBLE_EVENTS_CSV.exists():
        logger.error(
            "bubble_events.csv not found at %s.  "
            "Run 'python run_phase2.py' first.", BUBBLE_EVENTS_CSV
        )
        sys.exit(1)
    df = pd.read_csv(BUBBLE_EVENTS_CSV)
    logger.info("Loaded bubble_events.csv: %d events", len(df))
    return df


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    args = _parse_args()

    section_header("LPPLS Research Pipeline  —  Phase 3", width=65)

    # ── Configuration summary ───────────────────────────────────────────
    config_rows: list[tuple[str, Any]] = [
        ("Signal threshold",        f"Bubble Score >= {args.signal_threshold:.1f}"),
        ("Correction threshold",    f"max drawdown <= {args.correction_threshold*100:.0f}%"),
        ("Correction horizon",      f"{args.correction_horizon} trading days"),
        ("Mode",                    "load-only" if args.load_only else "full compute"),
    ]
    section_header("Phase 3 Configuration", width=65)
    print_table(config_rows, title="Settings")

    # ── Load-only path ──────────────────────────────────────────────────
    if args.load_only:
        section_header("Load-only — reading historical_validation.csv", width=65)
        if not VALIDATION_CSV.exists():
            logger.error(
                "historical_validation.csv not found.  "
                "Run without --load-only first."
            )
            sys.exit(1)

        vs = ValidationStudy.load(VALIDATION_CSV)
        vs.summary()
        if not args.no_plots:
            section_header("Phase 3 Visualisations  (6 charts)", width=65)
            vs.plot_all()
        return

    # ── Full pipeline ───────────────────────────────────────────────────
    section_header("Loading Input Data", width=65)
    indicator_df = _load_indicator()
    price_df     = _load_price()
    events_df    = _load_events()

    section_header("Steps 1-2  Forward Returns and Drawdowns", width=65)
    logger.info("Computing 5/10/20/30/60-day forward returns and maximum drawdowns ...")

    section_header("Steps 3-10  Validation Analytics", width=65)
    logger.info("Running full validation pipeline ...")

    vs = ValidationStudy(indicator_df, price_df, events_df)
    vs.run(
        signal_threshold  = args.signal_threshold,
        correction_thresh = args.correction_threshold,
        horizon           = args.correction_horizon,
    )

    # ── Summary ─────────────────────────────────────────────────────────
    section_header("Validation Summary", width=65)
    vs.summary()

    # ── Plots ───────────────────────────────────────────────────────────
    if not args.no_plots:
        section_header("Phase 3 Visualisations  (6 charts)", width=65)
        vs.plot_all()

    # ── Save ────────────────────────────────────────────────────────────
    section_header("Saving Results", width=65)
    if args.no_plots:
        # Save CSV + TXT only; skip PDF so matplotlib is not invoked headlessly
        vdf = vs.validated_df
        vdf.to_csv(VALIDATION_CSV, index=False)
        logger.info("CSV saved: %s", VALIDATION_CSV)

        from src.phase3_engine import (
            build_summary_text,
            compute_confusion_matrix,
            compute_class_metrics,
        )
        cm      = compute_confusion_matrix(vdf, args.signal_threshold,
                                           args.correction_threshold,
                                           args.correction_horizon)
        metrics = compute_class_metrics(cm)
        from src.phase3_engine import (
            compute_bin_analysis, compute_event_study, compute_roc_analysis,
            compute_calibration, compute_statistical_tests,
            _ALL_CORRECTION_THRESHOLDS,
        )
        bin_r  = compute_bin_analysis(vdf)
        ev_tab = compute_event_study(vdf, events_df, price_df)
        roc    = compute_roc_analysis(vdf, args.correction_threshold, args.correction_horizon)
        cal    = compute_calibration(vdf)
        st     = compute_statistical_tests(vdf)
        multi  = [
            dict(cm=compute_confusion_matrix(vdf, args.signal_threshold, ct,
                                              args.correction_horizon),
                 metrics=compute_class_metrics(
                     compute_confusion_matrix(vdf, args.signal_threshold, ct,
                                              args.correction_horizon)))
            for ct in _ALL_CORRECTION_THRESHOLDS
        ]
        txt = build_summary_text(vdf, bin_r, ev_tab, cm, metrics, roc, cal, st,
                                 args.signal_threshold, multi)
        VALIDATION_SUMMARY_TXT.write_text(txt, encoding="utf-8")
        logger.info("TXT saved: %s", VALIDATION_SUMMARY_TXT)
    else:
        vs.save(
            csv_path=VALIDATION_CSV,
            txt_path=VALIDATION_SUMMARY_TXT,
            pdf_path=VALIDATION_REPORT_PDF,
        )
        logger.info("CSV saved : %s", VALIDATION_CSV)
        logger.info("TXT saved : %s", VALIDATION_SUMMARY_TXT)
        logger.info("PDF saved : %s", VALIDATION_REPORT_PDF)

    # ── Done ────────────────────────────────────────────────────────────
    section_header("Phase 3 complete", width=65)
    roc   = vs.roc
    ev_df = vs.event_table
    logger.info(
        "AUC = %.4f  |  Optimal threshold = %.1f  |  "
        "Events = %d  |  Files saved to %s",
        roc["auc"],
        roc["optimal_threshold"],
        len(ev_df),
        VALIDATION_SUMMARY_TXT.parent,
    )


if __name__ == "__main__":
    main()
