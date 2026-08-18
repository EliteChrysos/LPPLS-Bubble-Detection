"""
run_multi_timeframe.py
----------------------
Phase 8.5 — Multi-Timeframe LPPLS Consensus + Scientific Validation.

Usage examples
--------------
# Run all 7 timeframes on the most recent date (fast mode):
    python run_multi_timeframe.py --fast

# Full quality run on a specific date:
    python run_multi_timeframe.py --end-date 2022-05-31

# Skip MCMC (default) / enable MCMC:
    python run_multi_timeframe.py --mcmc

# Only run selected timeframes:
    python run_multi_timeframe.py --window-sizes 60 120 200 --fast

# Skip the PDF report:
    python run_multi_timeframe.py --no-plots --fast

# Skip OOS validation (saves time):
    python run_multi_timeframe.py --no-oos --fast

Outputs
-------
results/multi_timeframe/
    Phase8_Research_Report.pdf
    multi_timeframe_results.csv
    consensus_prediction.csv
    validation_report.csv
    entropy_analysis.csv
    confidence_calibration.csv
    variance_decomposition.csv
    cluster_diagnostics.csv
    parameter_dependency.csv
    dashboard_summary.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from config import (
    DATA_DIR,
    MTF_DIR,
    MTF_RESULTS_CSV,
    MTF_CONSENSUS_CSV,
    MTF_VALIDATION_CSV,
    MTF_ENTROPY_CSV,
    MTF_CONFIDENCE_CAL_CSV,
    MTF_VARIANCE_DECOMP_CSV,
    MTF_CLUSTER_DIAG_CSV,
    MTF_PARAM_DEP_CSV,
    MTF_DASHBOARD_CSV,
    MTF_REPORT_PDF,
    MTF_WINDOW_SIZES,
    ENSEMBLE_N_STARTS,
    ENSEMBLE_SEED,
    ENSEMBLE_TEMPERATURE,
)
from utils import get_logger

logger = get_logger("run_multi_timeframe")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_price_data() -> pd.DataFrame:
    path = DATA_DIR / "cleaned_nifty.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    if "Log_Close" not in df.columns:
        df["Log_Close"] = np.log(df["Close"])
    logger.info("Price data: %d rows from %s", len(df), path.name)
    return df.sort_values("Date").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Save validation to CSVs
# ---------------------------------------------------------------------------

def _save_validation_csvs(val: dict) -> None:
    """Serialize validation results to the required CSV files."""

    def _flat(d: dict) -> dict:
        """Flatten one level, skip arrays/DataFrames/dicts."""
        return {k: v for k, v in d.items()
                if not isinstance(v, (dict, list, np.ndarray, pd.DataFrame))}

    # validation_report.csv — all issues flattened
    rows = []
    for key in ["issue1", "issue2", "issue3", "issue4", "issue5", "issue6"]:
        row = {"issue": key}
        row.update(_flat(val.get(key) or {}))
        row.pop("explanation", None)
        rows.append(row)
    pd.DataFrame(rows).to_csv(MTF_VALIDATION_CSV, index=False)

    # entropy_analysis.csv
    i3 = val.get("issue3") or {}
    pd.DataFrame([_flat(i3)]).to_csv(MTF_ENTROPY_CSV, index=False)

    # confidence_calibration.csv
    i2 = val.get("issue2") or {}
    pd.DataFrame([_flat(i2)]).to_csv(MTF_CONFIDENCE_CAL_CSV, index=False)

    # variance_decomposition.csv
    i4 = val.get("issue4") or {}
    pd.DataFrame([_flat(i4)]).to_csv(MTF_VARIANCE_DECOMP_CSV, index=False)

    # cluster_diagnostics.csv
    i5 = val.get("issue5") or {}
    row5 = _flat(i5)
    if "source_counts" in i5 and isinstance(i5["source_counts"], dict):
        row5.update({f"source_{k}": v for k, v in i5["source_counts"].items()})
    pd.DataFrame([row5]).to_csv(MTF_CLUSTER_DIAG_CSV, index=False)

    # parameter_dependency.csv
    i6 = val.get("issue6") or {}
    vif = i6.get("vif") or {}
    if vif:
        pd.DataFrame([{"param": p, "VIF": v} for p, v in vif.items()]).to_csv(
            MTF_PARAM_DEP_CSV, index=False)
    else:
        pd.DataFrame(columns=["param", "VIF"]).to_csv(MTF_PARAM_DEP_CSV, index=False)

    # OOS validation summary
    oos = val.get("oos") or {}
    oos_df = oos.get("summary_df", pd.DataFrame())
    if not oos_df.empty:
        oos_path = MTF_DIR / "oos_validation.csv"
        oos_df.to_csv(oos_path, index=False)
        logger.info("OOS validation CSV: %s", oos_path)

    logger.info("Validation CSVs saved to %s", MTF_DIR)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_multi_timeframe",
        description="Phase 8.5 — Multi-Timeframe LPPLS Consensus",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Scope
    p.add_argument("--end-date", type=str, default=None,
                   help="Analysis date YYYY-MM-DD (default: most recent in data)")
    p.add_argument("--window-sizes", nargs="+", type=int,
                   default=MTF_WINDOW_SIZES,
                   help="Window lengths to run (default: 60 90 120 150 200 250 300)")

    # Performance
    p.add_argument("--fast", action="store_true",
                   help="Fast mode: 50 starts, smaller profile scan")
    p.add_argument("--n-starts", type=int, default=None,
                   help=f"LHS starts per timeframe (default: {ENSEMBLE_N_STARTS})")
    p.add_argument("--mcmc", action="store_true",
                   help="Enable MCMC posterior sampling (slow)")
    p.add_argument("--no-profile-scan", action="store_true",
                   help="Disable profile likelihood scan")
    p.add_argument("--seed", type=int, default=ENSEMBLE_SEED)
    p.add_argument("--temperature", type=float, default=ENSEMBLE_TEMPERATURE)
    p.add_argument("--log-price-col", type=str, default="Log_Close")

    # Output
    p.add_argument("--no-plots", action="store_true",
                   help="Skip PDF report generation")
    p.add_argument("--no-oos", action="store_true",
                   help="Skip out-of-sample validation")
    p.add_argument("--no-validation", action="store_true",
                   help="Skip all scientific validation (Issues 1-6)")

    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    t_start = time.perf_counter()

    logger.info("=" * 70)
    logger.info("Phase 8.5 — Multi-Timeframe LPPLS Consensus")
    logger.info("=" * 70)

    # Load data
    price_df = _load_price_data()
    end_date = args.end_date or str(price_df["Date"].max().date())
    logger.info("End date: %s | Window sizes: %s", end_date, args.window_sizes)

    # ── Step 1: Run multi-timeframe ensemble ─────────────────────────────
    from src.multi_timeframe import MultiTimeframeLPPLS
    n_starts = args.n_starts or (50 if args.fast else ENSEMBLE_N_STARTS)

    mtf = MultiTimeframeLPPLS(
        window_sizes=args.window_sizes,
        n_starts=n_starts,
        use_profile_scan=not args.no_profile_scan,
        use_mcmc=args.mcmc,
        fast_mode=args.fast,
        seed=args.seed,
        temperature=args.temperature,
        log_price_col=args.log_price_col,
    )
    mtf.fit_all(price_df, end_date=end_date)
    mtf.summary()

    # ── Step 2: Consensus prediction ─────────────────────────────────────
    from src.consensus_engine import ConsensusEngine
    consensus = ConsensusEngine(mtf)
    consensus.compute()
    consensus.summary()

    # ── Step 3: Scientific validation ────────────────────────────────────
    val: dict = {}
    if not args.no_validation:
        from src.phase8_validation import run_all_validation
        # Use the most-data-rich model (largest window with solutions)
        best_ws = max(
            [ws for ws in mtf.window_sizes if ws in mtf.models],
            key=lambda ws: len(mtf.models[ws].solutions_df),
            default=None,
        )
        if best_ws is not None:
            best_model = mtf.models[best_ws]
            logger.info("Scientific validation using ws=%d model", best_ws)
            val = run_all_validation(best_model, mtf, price_df)
        else:
            logger.warning("No models available for scientific validation.")
    if args.no_oos and "oos" in val:
        val.pop("oos")

    # ── Step 4: Save CSVs ─────────────────────────────────────────────────
    logger.info("Saving output CSVs...")

    # multi_timeframe_results.csv
    mtf_df = mtf.to_dataframe()
    mtf_df.to_csv(MTF_RESULTS_CSV, index=False)
    logger.info("Saved: %s (%d rows)", MTF_RESULTS_CSV.name, len(mtf_df))

    # consensus_prediction.csv
    cons_df = consensus.to_dataframe()
    cons_df.to_csv(MTF_CONSENSUS_CSV, index=False)
    logger.info("Saved: %s", MTF_CONSENSUS_CSV.name)

    # Validation CSVs (Issues 1-6 + OOS)
    if val:
        _save_validation_csvs(val)

    # ── Step 5: Generate Report PDF ───────────────────────────────────────
    if not args.no_plots:
        from src.mtf_dashboard import generate_report, save_dashboard_csv
        try:
            # Dashboard CSV
            save_dashboard_csv(consensus, val, mtf)
            # PDF
            generate_report(mtf, consensus, val, pdf_path=MTF_REPORT_PDF)
            logger.info("Report: %s", MTF_REPORT_PDF)
        except Exception as exc:
            logger.error("PDF generation failed: %s", exc, exc_info=True)
    else:
        # Still save dashboard CSV even without plots
        try:
            from src.mtf_dashboard import save_dashboard_csv
            save_dashboard_csv(consensus, val, mtf)
        except Exception:
            pass

    # ── Final summary ─────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    bp = consensus.consensus_bubble_prob
    cf = consensus.consensus_confidence
    tc = consensus.consensus_crash_td

    def _d(v): return "N/A" if not np.isfinite(v) else str(int(round(v)))
    def _p(v): return "N/A" if not np.isfinite(v) else f"{v*100:.1f}%"

    print()
    print("=" * 70)
    print("  PHASE 8.5 RESULTS")
    print("=" * 70)
    print(f"  End date              : {end_date}")
    print(f"  Timeframes computed   : {len(mtf.models)} / {len(mtf.window_sizes)}")
    print()
    print("  Per-Timeframe Bubble Probabilities:")
    for ws in mtf.window_sizes:
        if ws in consensus.bubble_probs:
            w = consensus._weights.get(ws, 0.0)
            print(f"    {ws:>4}d : {_p(consensus.bubble_probs[ws]):>7}  "
                  f"weight={w:.4f}")
    print()
    print(f"  Consensus Bubble Prob : {_p(bp)}")
    print(f"  Consensus Confidence  : {_p(cf)}")
    lo = tc.get("ci_lo_td", float("nan"))
    hi = tc.get("ci_hi_td", float("nan"))
    print(f"  Crash Window (95% CI) : {_d(lo)}-{_d(hi)} trading days")
    print(f"  Median Crash Date     : {_d(tc.get('median_td', float('nan')))} td")
    print()
    print(f"  Outputs               : {MTF_DIR}")
    print(f"  Runtime               : {elapsed:.0f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
