"""
run_ensemble_lppls.py
---------------------
Phase 7 — Probabilistic Ensemble LPPLS: Command-Line Entry Point.

Usage examples
--------------
# Run on a specific window by index (1-based):
python run_ensemble_lppls.py --window-idx 1208

# Run on the window closest to a calendar date:
python run_ensemble_lppls.py --window-date 2021-10-20

# Fast mode (50 starts, no polish):
python run_ensemble_lppls.py --window-idx 1208 --fast

# Skip PDF generation:
python run_ensemble_lppls.py --window-idx 1208 --no-plots

# Run on multiple windows and save all results:
python run_ensemble_lppls.py --window-idx 1208 1500 2000

# Override number of starts:
python run_ensemble_lppls.py --window-idx 1208 --n-starts 200
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import numpy as np

from config import (
    ENSEMBLE_N_STARTS,
    ENSEMBLE_SEED,
    ENSEMBLE_MIN_R2,
    ENSEMBLE_MAX_SSE_QUANTILE,
    ENSEMBLE_CLUSTER_METHOD,
    ENSEMBLE_TEMPERATURE,
    ENSEMBLE_DIR,
    ENSEMBLE_LPPLS_CSV,
    ENSEMBLE_POSTERIOR_CSV,
    ENSEMBLE_CRASH_CSV,
    ENSEMBLE_UNCERTAINTY_CSV,
    ENSEMBLE_REPORT_PDF,
    RESULTS_DIR,
)
from utils import get_logger

logger = get_logger("run_ensemble_lppls")


# ===========================================================================
# Helpers
# ===========================================================================

def _load_price_data() -> pd.DataFrame:
    """Load preprocessed price data (same source as other pipeline stages)."""
    import numpy as np
    from config import DATA_DIR
    path = DATA_DIR / "cleaned_nifty.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    if "Log_Close" not in df.columns:
        df["Log_Close"] = np.log(df["Close"])
    logger.info("Price data loaded: %d rows from %s", len(df), path.name)
    return df


def _load_rolling_windows(price_df: pd.DataFrame, window_size: int = 252) -> list:
    """Generate rolling windows."""
    from preprocessing import generate_rolling_windows
    windows = generate_rolling_windows(price_df, window_size=window_size)
    logger.info("Rolling windows: %d total (size=%d)", len(windows), window_size)
    return windows


def _select_windows(
    windows: list,
    window_idx: list[int] | None,
    window_date: list[str] | None,
    price_df: pd.DataFrame,
) -> list[tuple[int, object]]:
    """
    Return list of (1-based index, window_df) to run the ensemble on.
    Supports --window-idx and --window-date flags.
    """
    selected: list[tuple[int, object]] = []

    if window_idx:
        for idx in window_idx:
            if idx < 1 or idx > len(windows):
                logger.error("--window-idx %d out of range [1, %d]", idx, len(windows))
                continue
            selected.append((idx, windows[idx - 1]))

    if window_date:
        for date_str in window_date:
            # Find window whose end date is closest to the requested date
            target = pd.Timestamp(date_str)
            best_i = None
            best_delta = None
            for i, w in enumerate(windows):
                if "Date" not in w.columns:
                    continue
                end_date = pd.Timestamp(w["Date"].iloc[-1])
                delta = abs((end_date - target).days)
                if best_delta is None or delta < best_delta:
                    best_delta = delta
                    best_i = i
            if best_i is not None:
                logger.info(
                    "--window-date %s matched window %d (end=%s, Δ=%d days)",
                    date_str, best_i + 1,
                    windows[best_i]["Date"].iloc[-1],
                    best_delta,
                )
                selected.append((best_i + 1, windows[best_i]))
            else:
                logger.error("--window-date %s: no window found", date_str)

    if not selected and not window_idx and not window_date:
        # Default: best window by R² from existing results (window_index=1208 from prior analysis)
        default_idx = 1208
        if default_idx <= len(windows):
            logger.info("No window specified — using default window %d", default_idx)
            selected.append((default_idx, windows[default_idx - 1]))
        else:
            logger.info("No window specified — using last window (%d)", len(windows))
            selected.append((len(windows), windows[-1]))

    return selected


# ===========================================================================
# Core: run ensemble on one window
# ===========================================================================

def run_one_window(
    window:          pd.DataFrame,
    window_num:      int,
    n_starts:        int,
    seed:            int,
    temperature:     float,
    min_r2:          float,
    cluster_method:  str,
    log_price_col:   str,
    no_plots:        bool,
    use_profile_scan: bool = True,
    use_mcmc:        bool  = False,
    do_bootstrap:    bool  = True,
    pdf_path:        Path | None = None,
) -> dict:
    """
    Run the full ensemble pipeline for a single window.

    Returns a summary dict for reporting.
    """
    from src.ensemble_model import EnsembleLPPLS

    t0 = time.perf_counter()
    end_date = str(window["Date"].iloc[-1]) if "Date" in window.columns else f"win{window_num}"
    logger.info("=" * 60)
    logger.info("Window %d | end=%s | n=%d obs | n_starts=%d",
                window_num, end_date, len(window), n_starts)
    logger.info("=" * 60)

    model = EnsembleLPPLS(
        n_starts=n_starts,
        seed=seed,
        temperature=temperature,
        min_r2=min_r2,
        cluster_method=cluster_method,
        log_price_col=log_price_col,
        use_profile_scan=use_profile_scan,
        use_mcmc=use_mcmc,
    )

    model.fit(window).cluster().consensus()

    if do_bootstrap:
        model.bootstrap()

    model.summary()

    # Save all CSV files
    model.save()

    # PDF report
    if not no_plots:
        _pdf = pdf_path or ENSEMBLE_REPORT_PDF
        logger.info("Generating PDF report: %s", _pdf)
        try:
            model.plot(_pdf)
            logger.info("PDF written: %s", _pdf)
        except Exception as exc:
            logger.warning("PDF generation failed: %s", exc)

    elapsed = time.perf_counter() - t0
    summary = model.get_crash_window_summary()
    summary["window_num"]  = window_num
    summary["window_end"]  = end_date
    summary["elapsed_s"]   = round(elapsed, 1)
    summary["n_solutions"] = len(model.solutions_df)
    return summary


# ===========================================================================
# Multiple-window run (Step 10 — Rolling Ensemble)
# ===========================================================================

def run_rolling_ensemble(
    windows:         list,
    n_starts:        int,
    seed:            int,
    temperature:     float,
    min_r2:          float,
    cluster_method:  str,
    log_price_col:   str,
    no_plots:        bool,
    n_rolling:       int  = 50,
    use_profile_scan: bool = True,
    use_mcmc:        bool  = False,
) -> pd.DataFrame:
    """
    Run the ensemble on the most recent n_rolling windows for a rolling view.
    Saves ensemble_rolling.csv to ENSEMBLE_DIR.
    """
    from src.ensemble_model import EnsembleLPPLS

    selected = windows[-n_rolling:]
    rows: list[dict] = []

    for i, window in enumerate(selected, start=len(windows) - n_rolling + 1):
        try:
            model = EnsembleLPPLS(
                n_starts=n_starts,
                seed=seed,
                temperature=temperature,
                min_r2=min_r2,
                cluster_method=cluster_method,
                log_price_col=log_price_col,
                use_profile_scan=use_profile_scan,
                use_mcmc=use_mcmc,
            )
            model.fit(window).cluster().consensus()
            row = model.get_crash_window_summary()
            row["window_num"] = i
            row["window_end"] = str(window["Date"].iloc[-1]) if "Date" in window.columns else f"win{i}"
            rows.append(row)
            logger.info("  [%d/%d] win=%d  median_td=%s  uncertainty=%s",
                        i - (len(windows) - n_rolling),
                        n_rolling, i,
                        row.get("median_td", "N/A"),
                        row.get("uncertainty_total", "N/A"))
        except Exception as exc:
            logger.warning("Window %d failed: %s", i, exc)

    df = pd.DataFrame(rows)
    out_path = ENSEMBLE_DIR / "ensemble_rolling.csv"
    df.to_csv(out_path, index=False)
    logger.info("Rolling ensemble saved: %s  (%d rows)", out_path, len(df))
    return df


# ===========================================================================
# Argument parsing
# ===========================================================================

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="run_ensemble_lppls",
        description="Phase 7 — Probabilistic Ensemble LPPLS",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Window selection
    grp = p.add_mutually_exclusive_group()
    grp.add_argument(
        "--window-idx", nargs="+", type=int, default=None,
        help="1-based rolling window index (or multiple for batch)",
    )
    grp.add_argument(
        "--window-date", nargs="+", type=str, default=None,
        help="Window end date(s) YYYY-MM-DD (picks nearest)",
    )
    grp.add_argument(
        "--rolling", action="store_true",
        help="Run ensemble on the last --n-rolling windows",
    )

    p.add_argument("--n-rolling", type=int, default=50,
                   help="Number of windows for --rolling mode")

    # Optimization
    p.add_argument("--n-starts", type=int, default=None,
                   help=f"LHS starts (default: {ENSEMBLE_N_STARTS})")
    p.add_argument("--fast", action="store_true",
                   help="Fast mode: 50 starts, no trust-constr polish")
    p.add_argument("--seed", type=int, default=ENSEMBLE_SEED)
    p.add_argument("--temperature", type=float, default=ENSEMBLE_TEMPERATURE,
                   help="Boltzmann temperature for ensemble weighting")
    p.add_argument("--min-r2", type=float, default=ENSEMBLE_MIN_R2,
                   help="Minimum R² to retain a solution")
    p.add_argument("--max-sse-quantile", type=float, default=ENSEMBLE_MAX_SSE_QUANTILE,
                   help="SSE quantile threshold for filtering")
    p.add_argument("--cluster-method", type=str, default="auto",
                   choices=["auto", "dbscan", "kmeans", "hierarchical", "gmm", "hdbscan"],
                   help="Clustering method (auto = select best by silhouette)")
    p.add_argument("--window-size", type=int, default=252,
                   help="Rolling window length in trading days")
    p.add_argument("--log-price-col", type=str, default="Log_Close",
                   help="Column name for log price in preprocessed data")

    # Phase 8 sampling toggles
    p.add_argument("--no-profile-scan", action="store_true",
                   help="Disable profile likelihood grid scan (uses optimizer-only mode)")
    p.add_argument("--mcmc", action="store_true",
                   help="Enable MCMC posterior sampling (slower; adds ~3000 samples per chain)")
    p.add_argument("--no-bootstrap", action="store_true",
                   help="Skip bootstrap CI estimation (saves ~10s)")

    # Output control
    p.add_argument("--no-plots", action="store_true",
                   help="Skip PDF report generation")
    p.add_argument("--no-recompute", action="store_true",
                   help="If ensemble_lppls.csv already exists, skip recompute and show summary")

    return p.parse_args(argv)


# ===========================================================================
# Main
# ===========================================================================

def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)

    # --fast: reduce n_starts to 50
    n_starts = args.n_starts or (50 if args.fast else ENSEMBLE_N_STARTS)
    if args.fast:
        logger.info("Fast mode: n_starts=%d (trust-constr polish disabled)", n_starts)

    # --no-recompute: just reload and print
    if args.no_recompute and ENSEMBLE_LPPLS_CSV.exists():
        logger.info("--no-recompute: loading %s", ENSEMBLE_LPPLS_CSV)
        df = pd.read_csv(ENSEMBLE_LPPLS_CSV)
        logger.info("Loaded %d solutions.  Columns: %s", len(df), list(df.columns))
        return

    # Load price data
    price_df = _load_price_data()
    windows  = _load_rolling_windows(price_df, window_size=args.window_size)

    if not windows:
        logger.error("No rolling windows generated — check preprocessing.")
        sys.exit(1)

    use_profile_scan = not args.no_profile_scan
    use_mcmc         = args.mcmc
    do_bootstrap     = not args.no_bootstrap

    # ── Rolling mode ──────────────────────────────────────────────────────
    if args.rolling:
        logger.info("Rolling ensemble mode: last %d windows", args.n_rolling)
        run_rolling_ensemble(
            windows=windows,
            n_starts=n_starts,
            seed=args.seed,
            temperature=args.temperature,
            min_r2=args.min_r2,
            cluster_method=args.cluster_method,
            log_price_col=args.log_price_col,
            no_plots=args.no_plots,
            n_rolling=args.n_rolling,
            use_profile_scan=use_profile_scan,
            use_mcmc=use_mcmc,
        )
        return

    # ── Single / multi-window mode ────────────────────────────────────────
    selected = _select_windows(
        windows, args.window_idx, args.window_date, price_df
    )

    if not selected:
        logger.error("No windows selected.")
        sys.exit(1)

    all_summaries: list[dict] = []
    for win_num, window in selected:
        try:
            summary = run_one_window(
                window=window,
                window_num=win_num,
                n_starts=n_starts,
                seed=args.seed,
                temperature=args.temperature,
                min_r2=args.min_r2,
                cluster_method=args.cluster_method,
                log_price_col=args.log_price_col,
                no_plots=args.no_plots,
                use_profile_scan=use_profile_scan,
                use_mcmc=use_mcmc,
                do_bootstrap=do_bootstrap,
            )
            all_summaries.append(summary)
        except Exception as exc:
            logger.error("Window %d failed: %s", win_num, exc, exc_info=True)

    # Print final table
    if all_summaries:
        print("\n" + "=" * 70)
        print("  ENSEMBLE RESULTS SUMMARY")
        print("=" * 70)
        for s in all_summaries:
            def _fmt_days(v: float) -> str:
                return "N/A" if not np.isfinite(v) else str(int(round(v)))

            def _fmt_f(v: float, fmt: str = ".1f") -> str:
                return "N/A" if not np.isfinite(v) else format(v, fmt)

            lo  = s.get("ci_lo_td",          float("nan"))
            hi  = s.get("ci_hi_td",          float("nan"))
            med = s.get("median_td",          float("nan"))
            pk  = s.get("peak_td",            float("nan"))
            unc = s.get("uncertainty_total",  float("nan"))
            conf = s.get("confidence_pct",    float("nan"))
            n   = s.get("n_solutions", 0)
            print(f"  Window {s.get('window_num')} | {s.get('window_end')}")
            print(f"    Crash window : Peak={_fmt_days(pk)}d  Median={_fmt_days(med)}d  "
                  f"95%CI=[{_fmt_days(lo)},{_fmt_days(hi)}]d")
            print(f"    Confidence   : {_fmt_f(conf)}%  "
                  f"Uncertainty={_fmt_f(unc)}/100  n_solutions={n}")
            print(f"    Runtime      : {s.get('elapsed_s', 0):.1f}s")
            print()
        print("=" * 70)
        print(f"  Outputs saved to: {ENSEMBLE_DIR}")
        print("=" * 70)


if __name__ == "__main__":
    main()
