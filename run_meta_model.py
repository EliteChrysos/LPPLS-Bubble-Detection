"""
run_meta_model.py
-----------------
Phase 5 — Meta-Model CLI entry point.

Usage examples
--------------
  python run_meta_model.py                          # build dataset + train + report
  python run_meta_model.py --no-plots               # skip PDF report
  python run_meta_model.py --fast                   # fewer folds for quick smoke-test
  python run_meta_model.py --signal-threshold 60    # require stronger signal
  python run_meta_model.py --correction-threshold -10  # require larger correction (%)
  python run_meta_model.py --no-recompute           # skip dataset rebuild, use cached CSV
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
    META_MODEL_DIR,
    META_DATASET_CSV,
    META_COMPARISON_CSV,
    META_IMPORTANCE_CSV,
    META_REPORT_PDF,
    META_SIGNAL_THRESHOLD,
    META_CORRECTION_THRESHOLD,
    META_CORRECTION_HORIZON,
    META_N_FOLDS,
)
from utils import get_logger

logger = get_logger("run_meta_model")


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 5 — LPPLS Meta-Model: When Should Signals Be Trusted?",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument(
        "--signal-threshold", type=float, default=META_SIGNAL_THRESHOLD,
        help=f"Bubble_Score >= threshold => 'signal active'  (default: {META_SIGNAL_THRESHOLD})",
    )
    p.add_argument(
        "--correction-threshold", type=float, default=META_CORRECTION_THRESHOLD * 100,
        help=f"Max drawdown (%%) within horizon <= this value => 'correction'  (default: {META_CORRECTION_THRESHOLD*100:.0f}%%)",
    )
    p.add_argument(
        "--horizon", type=int, default=META_CORRECTION_HORIZON,
        help=f"Trading-day horizon for forward drawdown  (default: {META_CORRECTION_HORIZON})",
    )
    p.add_argument(
        "--fast", action="store_true",
        help="Reduce folds to 3 for a quick smoke-test run",
    )
    p.add_argument(
        "--no-plots", action="store_true",
        help="Skip PDF report generation",
    )
    p.add_argument(
        "--no-recompute", action="store_true",
        help="Skip dataset rebuild and load meta_dataset.csv from disk",
    )
    p.add_argument(
        "--no-vix", action="store_true",
        help="Skip India VIX download (useful when offline)",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def _load_csv(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        logger.error("Required file not found: %s", path)
        sys.exit(1)
    df = pd.read_csv(path)
    logger.info("Loaded %-30s  %d rows  %d cols", name, len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()
    t0_total = time.time()

    META_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Resolve thresholds (correction_threshold is passed as a percent, e.g. -7)
    signal_thr    = args.signal_threshold
    corr_thr      = args.correction_threshold / 100.0   # store as fraction
    horizon       = args.horizon
    n_folds       = 3 if args.fast else META_N_FOLDS
    include_vix   = not args.no_vix

    logger.info("=" * 64)
    logger.info("Phase 5 — LPPLS Meta-Model")
    logger.info("  signal_threshold    = %.1f", signal_thr)
    logger.info("  correction_threshold= %.1f%%", corr_thr * 100)
    logger.info("  horizon             = %d days", horizon)
    logger.info("  n_folds             = %d", n_folds)
    logger.info("  include_vix         = %s", include_vix)
    logger.info("  fast mode           = %s", args.fast)
    logger.info("=" * 64)

    # ── Step 1 — Load or rebuild meta-dataset ────────────────────────────
    if args.no_recompute and META_DATASET_CSV.exists():
        logger.info("Loading cached meta-dataset from %s", META_DATASET_CSV.name)
        meta_df = _load_csv(META_DATASET_CSV, "meta_dataset.csv")
    else:
        logger.info("Building meta-dataset ...")
        from src.meta_features import build_meta_dataset, get_feature_columns

        validated_df = _load_csv(
            RESULTS_DIR / "historical_validation.csv",
            "historical_validation.csv",
        )
        price_df = _load_csv(
            DATA_DIR / "cleaned_nifty.csv",
            "cleaned_nifty.csv",
        )

        t0 = time.time()
        meta_df = build_meta_dataset(
            validated_df  = validated_df,
            price_df      = price_df,
            signal_threshold    = signal_thr,
            correction_threshold = corr_thr,
            correction_horizon  = horizon,
            market_name   = "NIFTY50",
            include_vix   = include_vix,
        )
        logger.info("Dataset built in %.1fs", time.time() - t0)

    # ── Feature columns ───────────────────────────────────────────────────
    from src.meta_features import get_feature_columns
    feature_cols = get_feature_columns(meta_df, include_vix=include_vix)
    logger.info("Feature columns (%d): %s", len(feature_cols), feature_cols[:5])

    # Check target presence
    if "target" not in meta_df.columns:
        logger.error("'target' column missing from meta-dataset")
        sys.exit(1)

    n_pos = int(meta_df["target"].sum())
    n_tot = len(meta_df)
    if n_pos < 20:
        logger.warning(
            "Very few positives: %d/%d (%.1f%%). "
            "Try lowering --signal-threshold or --correction-threshold.",
            n_pos, n_tot, n_pos / n_tot * 100,
        )

    # ── Step 2 — Train & evaluate ─────────────────────────────────────────
    logger.info("Training meta-models (walk-forward, %d folds) ...", n_folds)
    from src.meta_model import MetaModelFramework

    framework = MetaModelFramework(
        meta_df      = meta_df,
        feature_cols = feature_cols,
        n_splits     = n_folds,
    )
    framework.run()

    # ── Step 3 — Save CSVs ────────────────────────────────────────────────
    logger.info("Saving results ...")
    framework.save(
        dataset_csv    = META_DATASET_CSV,
        comparison_csv = META_COMPARISON_CSV,
        importance_csv = META_IMPORTANCE_CSV,
    )

    # ── Step 4 — Print summary ───────────────────────────────────────────
    framework.summary()

    # ── Step 5 — PDF report ───────────────────────────────────────────────
    if not args.no_plots:
        logger.info("Generating PDF report ...")
        t0 = time.time()
        try:
            framework.plot_all(META_REPORT_PDF)
            logger.info("Report written to %s  (%.1fs)", META_REPORT_PDF, time.time() - t0)
        except Exception as exc:
            logger.error("PDF generation failed: %s", exc)
    else:
        logger.info("Skipping PDF (--no-plots)")

    logger.info("=" * 64)
    logger.info("Phase 5 complete in %.1fs", time.time() - t0_total)
    logger.info("Outputs:")
    for path in [META_DATASET_CSV, META_COMPARISON_CSV, META_IMPORTANCE_CSV, META_REPORT_PDF]:
        status = "OK" if path.exists() else "MISSING"
        logger.info("  [%s] %s", status, path)


if __name__ == "__main__":
    main()
