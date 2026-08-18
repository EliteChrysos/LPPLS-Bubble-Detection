"""
run_adaptive_timeframe.py
-------------------------
Phase 9 — Adaptive Timeframe Selection Engine.

Determines WHICH LPPLS window length is historically most trustworthy
for today's market regime, then applies that to produce an adaptive
consensus bubble probability.

Usage
-----
    # Full run (uses existing historical data, no ensemble re-run):
    python run_adaptive_timeframe.py

    # With live MTF model output (runs multi-timeframe ensemble first):
    python run_adaptive_timeframe.py --run-mtf --fast

    # Specific end date:
    python run_adaptive_timeframe.py --end-date 2022-05-31

    # Skip PDF report:
    python run_adaptive_timeframe.py --no-plots

Outputs (results/adaptive_engine/)
-----------------------------------
    adaptive_weights.csv          — regime × window weight table
    regime_performance.csv        — per-regime per-timeframe AUC/F1/Brier
    timeframe_accuracy.csv        — overall per-timeframe accuracy
    adaptive_consensus.csv        — per-date adaptive vs fixed consensus
    Phase9_Adaptive_Timeframe_Report.pdf
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages

warnings.filterwarnings("ignore")

from config import (
    DATA_DIR, RESULTS_DIR,
    ADAPTIVE_DIR, ADAPTIVE_WEIGHTS_CSV, ADAPTIVE_REGIME_PERF_CSV,
    ADAPTIVE_TF_ACCURACY_CSV, ADAPTIVE_CONSENSUS_CSV, ADAPTIVE_REPORT_PDF,
    ADAPTIVE_SIGNALS_CSV, ADAPTIVE_WALKFORWARD_CSV,
    ADAPTIVE_WINDOW_SIZES, ADAPTIVE_TRAIN_FRAC,
    ADAPTIVE_SIGNAL_THRESHOLD, ADAPTIVE_CRASH_THRESHOLD,
    REGIME_COLOR_MAP, MTF_COLORS,
)
from utils import get_logger

logger = get_logger("run_adaptive_timeframe")

_DARK_BG   = "#0d1117"
_PANEL_BG  = "#161b22"
_FIG_SIZE  = (16, 10)
_DPI       = 120


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def _load_price_data() -> pd.DataFrame:
    path = DATA_DIR / "cleaned_nifty.csv"
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    if "Log_Close" not in df.columns:
        df["Log_Close"] = np.log(df["Close"])
    return df.sort_values("Date").reset_index(drop=True)


def _load_historical_validation() -> pd.DataFrame:
    path = RESULTS_DIR / "historical_validation.csv"
    if not path.exists():
        raise FileNotFoundError(f"historical_validation.csv not found at {path}")
    df = pd.read_csv(path)
    df["window_end_date"] = pd.to_datetime(df["window_end_date"])
    return df


# ---------------------------------------------------------------------------
# PDF report generation
# ---------------------------------------------------------------------------

def _styled_ax(ax, title: str = "") -> None:
    ax.set_facecolor(_PANEL_BG)
    for sp in ax.spines.values():
        sp.set_color("#333")
    ax.tick_params(colors="white")
    if title:
        ax.set_title(title, color="white", fontsize=10, fontweight="bold")


def _page_executive_summary(
    pdf: PdfPages,
    live_table: pd.DataFrame,
    adaptive_res: dict,
    regime: str,
    explanation: str,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Phase 9 — Adaptive Timeframe Selection: Live Prediction",
             ha="center", fontsize=15, fontweight="bold", color="white")
    gs = gridspec.GridSpec(2, 3, figure=fig,
                           hspace=0.40, wspace=0.35,
                           left=0.06, right=0.97, top=0.90, bottom=0.06)

    # Adaptive vs fixed bubble prob
    ax0 = fig.add_subplot(gs[0, 0])
    _styled_ax(ax0, "Adaptive vs Fixed Consensus")
    adp_bp  = adaptive_res.get("adaptive_bubble_prob", float("nan"))
    old_bp  = adaptive_res.get("old_bubble_prob", float("nan"))
    bars    = ax0.bar(["Fixed (equal)", "Adaptive"], [old_bp*100, adp_bp*100],
                      color=["#95a5a6", "#e74c3c"] if adp_bp > 0.6 else ["#95a5a6", "#27ae60"],
                      width=0.5, alpha=0.9)
    ax0.set_ylim(0, 100)
    ax0.set_ylabel("Bubble Probability (%)", color="#aaa", fontsize=8)
    ax0.tick_params(colors="white")
    for bar in bars:
        ax0.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f"{bar.get_height():.1f}%", ha="center", color="white", fontsize=9)
    ax0.text(0.5, 0.02, f"Regime: {regime}", transform=ax0.transAxes,
             ha="center", fontsize=8, color="#aaa")

    # Per-timeframe weights bar
    ax1 = fig.add_subplot(gs[0, 1])
    _styled_ax(ax1, "Adaptive Weights by Timeframe")
    ws_list = ADAPTIVE_WINDOW_SIZES
    wts     = [adaptive_res["weights"].get(ws, 0.0) * 100 for ws in ws_list]
    bps     = [adaptive_res["per_tf_probs"].get(ws, 0.0) * 100 for ws in ws_list]
    colors  = [MTF_COLORS.get(ws, "#999") for ws in ws_list]
    ax1.bar(range(len(ws_list)), wts, color=colors, alpha=0.85, label="Weight %")
    ax1.set_xticks(range(len(ws_list)))
    ax1.set_xticklabels([f"{ws}d" for ws in ws_list], color="white", fontsize=8)
    ax1.set_ylabel("Weight (%)", color="#aaa", fontsize=8)
    ax1.tick_params(colors="white")

    # Bubble probs as line
    ax1b = ax1.twinx()
    ax1b.plot(range(len(ws_list)), bps, "w--o", ms=5, lw=1.5, label="Bubble %")
    ax1b.set_ylabel("Bubble Prob (%)", color="#aaa", fontsize=7)
    ax1b.tick_params(colors="white")

    # Per-timeframe table
    ax2 = fig.add_subplot(gs[0, 2])
    _styled_ax(ax2, "")
    ax2.axis("off")
    if not live_table.empty:
        col_labels = ["WS", "BubProb", "Weight", "Hist AUC", "Rank"]
        rows_data  = []
        for _, r in live_table.iterrows():
            def _f(v, fmt=".3f"): return f"{v:{fmt}}" if np.isfinite(v) else "N/A"
            rows_data.append([
                f"{int(r['window_size'])}d",
                _f(r["bubble_prob"]),
                _f(r["adaptive_weight"]),
                _f(r["historical_auc"]),
                str(int(r["rank"])),
            ])
        tbl = ax2.table(cellText=rows_data, colLabels=col_labels,
                        loc="center", cellLoc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8)
        for (r, c), cell in tbl.get_celld().items():
            cell.set_edgecolor("#333")
            cell.set_facecolor(_PANEL_BG if r % 2 else "#1a2332")
            cell.set_text_props(color="white")
            if r == 0:
                cell.set_facecolor("#1a5276")
                cell.set_text_props(fontweight="bold", color="white")
        tbl.scale(1, 2.2)
    ax2.set_title("Per-Timeframe Summary", color="white", fontsize=10, fontweight="bold")

    # Explanation text
    ax3 = fig.add_subplot(gs[1, :])
    _styled_ax(ax3, "Adaptive Weight Explanation")
    ax3.axis("off")
    ax3.text(0.01, 0.99, explanation, transform=ax3.transAxes,
             va="top", ha="left", fontsize=7.5, color="#ddd",
             family="monospace",
             bbox=dict(facecolor="#0d1117", edgecolor="#2980b9",
                       boxstyle="round,pad=0.5"))

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_timeframe_accuracy(
    pdf: PdfPages, tf_acc: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Step 1 — Historical Timeframe Accuracy",
             ha="center", fontsize=14, fontweight="bold", color="white")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35,
                           left=0.06, right=0.97, top=0.90, bottom=0.06)

    metrics = [("roc_auc", "ROC-AUC"), ("f1", "F1 Score"),
               ("brier_score", "Brier Score ↓"), ("precision", "Precision"),
               ("recall", "Recall"), ("avg_precision", "Avg Precision")]

    for i, (col, label) in enumerate(metrics):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        _styled_ax(ax, label)
        if col not in tf_acc.columns:
            continue
        ws_list = tf_acc["window_size"].tolist()
        vals    = tf_acc[col].tolist()
        colors  = [MTF_COLORS.get(ws, "#999") for ws in ws_list]
        ax.bar(range(len(ws_list)), vals, color=colors, alpha=0.85)
        ax.set_xticks(range(len(ws_list)))
        ax.set_xticklabels([f"{ws}d" for ws in ws_list], color="white", fontsize=8)
        ax.tick_params(colors="white")
        ax.set_ylabel(label, color="#aaa", fontsize=8)
        # Annotate best
        if vals and all(np.isfinite(v) for v in vals):
            best_i = (np.argmin(vals) if "brier" in col else np.argmax(vals))
            ax.bar(best_i, vals[best_i], color="white", alpha=0.3, width=0.5)
            ax.text(best_i, vals[best_i] + 0.005, "★", ha="center",
                    color="gold", fontsize=12)

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_regime_classification(
    pdf: PdfPages, regime_df: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Step 2 — Market Regime Classification",
             ha="center", fontsize=14, fontweight="bold", color="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.30,
                           left=0.06, right=0.97, top=0.90, bottom=0.06)

    # Regime distribution pie
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor(_PANEL_BG)
    if "Regime" in regime_df.columns:
        counts = regime_df["Regime"].value_counts()
        clrs   = [REGIME_COLOR_MAP.get(r, "#999") for r in counts.index]
        wedges, texts, autotexts = ax0.pie(
            counts.values, labels=counts.index,
            autopct="%1.1f%%", colors=clrs, startangle=90,
        )
        for t in texts: t.set_color("white"); t.set_fontsize(7)
        for t in autotexts: t.set_color("white"); t.set_fontsize(7)
    ax0.set_title("Regime Distribution", color="white", fontsize=10, fontweight="bold")

    # Regime over time
    ax1 = fig.add_subplot(gs[0, 1])
    _styled_ax(ax1, "Regime Timeline")
    if "Regime" in regime_df.columns and "Date" in regime_df.columns:
        regime_numeric = {r: i for i, r in enumerate(REGIME_COLOR_MAP.keys())}
        regime_df["regime_num"] = regime_df["Regime"].map(regime_numeric).fillna(0)
        ax1.scatter(regime_df["Date"], regime_df["regime_num"],
                    c=[REGIME_COLOR_MAP.get(r, "#999") for r in regime_df["Regime"]],
                    s=4, alpha=0.7)
        ax1.set_yticks(range(len(REGIME_COLOR_MAP)))
        ax1.set_yticklabels(list(REGIME_COLOR_MAP.keys()), color="white", fontsize=7)
        ax1.set_xlabel("Date", color="#aaa", fontsize=8)

    # Bubble score distribution per regime
    ax2 = fig.add_subplot(gs[1, :])
    _styled_ax(ax2, "Bubble_Score Distribution by Regime")
    if "Bubble_Score" in regime_df.columns and "Regime" in regime_df.columns:
        regimes = [r for r in REGIME_COLOR_MAP.keys() if r in regime_df["Regime"].values]
        data    = [regime_df[regime_df["Regime"] == r]["Bubble_Score"].dropna().values
                   for r in regimes]
        bp = ax2.boxplot(data, labels=regimes, patch_artist=True,
                         medianprops=dict(color="white", lw=2))
        for patch, r in zip(bp["boxes"], regimes):
            patch.set_facecolor(REGIME_COLOR_MAP.get(r, "#999"))
            patch.set_alpha(0.7)
        ax2.tick_params(colors="white")
        ax2.set_xlabel("Regime", color="#aaa", fontsize=8)
        ax2.set_ylabel("Bubble Score (0-100)", color="#aaa", fontsize=8)
        ax2.axhline(60, color="#e74c3c", lw=1, ls="--", alpha=0.7)

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_regime_performance_heatmap(
    pdf: PdfPages, regime_perf: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Step 3 — Regime × Timeframe Performance (AUC Heatmap)",
             ha="center", fontsize=14, fontweight="bold", color="white")
    gs = gridspec.GridSpec(1, 2, figure=fig, hspace=0.3, wspace=0.4,
                           left=0.06, right=0.97, top=0.88, bottom=0.10)

    for col_idx, (metric, label) in enumerate([("roc_auc", "ROC-AUC"), ("f1", "F1 Score")]):
        ax = fig.add_subplot(gs[0, col_idx])
        ax.set_facecolor(_PANEL_BG)
        if regime_perf.empty or metric not in regime_perf.columns:
            continue

        pivot = regime_perf.pivot_table(
            index="regime", columns="window_size", values=metric, aggfunc="first"
        )
        regimes  = pivot.index.tolist()
        ws_list  = [ws for ws in ADAPTIVE_WINDOW_SIZES if ws in pivot.columns]
        mat      = pivot[ws_list].values

        im = ax.imshow(mat, cmap="YlOrRd", aspect="auto",
                       vmin=0.4 if metric == "roc_auc" else 0.0, vmax=1.0)
        ax.set_xticks(range(len(ws_list)))
        ax.set_xticklabels([f"{ws}d" for ws in ws_list], color="white", fontsize=8)
        ax.set_yticks(range(len(regimes)))
        ax.set_yticklabels(regimes, color="white", fontsize=8)
        ax.set_title(f"{label} — Regime × Timeframe", color="white",
                     fontsize=10, fontweight="bold")

        # Annotate cells
        for i in range(len(regimes)):
            for j in range(len(ws_list)):
                v = mat[i, j]
                if np.isfinite(v):
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                            fontsize=7, color="black" if v > 0.65 else "white",
                            fontweight="bold")
                # Mark best per row
                row_finite = [mat[i, jj] for jj in range(len(ws_list)) if np.isfinite(mat[i, jj])]
                if row_finite and np.isfinite(v) and v == max(row_finite):
                    ax.add_patch(plt.Rectangle((j-0.48, i-0.48), 0.96, 0.96,
                                               fill=False, edgecolor="white", lw=2))

        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04).ax.tick_params(colors="white")

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_adaptive_weights(
    pdf: PdfPages, weight_table: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Step 4 — Learned Adaptive Weight Table",
             ha="center", fontsize=14, fontweight="bold", color="white")
    ax = fig.add_subplot(111)
    ax.set_facecolor(_DARK_BG)
    ax.axis("off")

    if weight_table.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                color="white", transform=ax.transAxes)
        pdf.savefig(fig, dpi=_DPI, facecolor=_DARK_BG)
        plt.close(fig)
        return

    ws_cols   = [ws for ws in ADAPTIVE_WINDOW_SIZES if ws in weight_table.columns]
    regimes   = list(weight_table.index)
    col_labels = ["Regime"] + [f"{ws}d" for ws in ws_cols]
    rows_data  = []
    for regime in regimes:
        row = [regime]
        for ws in ws_cols:
            v = weight_table.loc[regime, ws]
            row.append(f"{v:.3f}" if np.isfinite(float(v)) else "N/A")
        rows_data.append(row)

    tbl = ax.table(cellText=rows_data, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444")
        cell.set_facecolor(_PANEL_BG if r % 2 else "#1a2332")
        cell.set_text_props(color="white")
        if r == 0:
            cell.set_facecolor("#1a5276")
            cell.set_text_props(fontweight="bold", color="white")
        if r > 0 and c > 0:
            try:
                v = float(rows_data[r-1][c])
                if v >= 0.20:
                    cell.set_facecolor("#1a5276")
                elif v >= 0.15:
                    cell.set_facecolor("#154360")
            except Exception:
                pass
    tbl.scale(1, 2.2)

    fig.text(0.5, 0.04,
             "Values are AUC-proportional weights. Higher = this window size "
             "was historically more accurate in that regime.",
             ha="center", fontsize=9, color="#aaa")

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_walkforward(
    pdf: PdfPages, wf_df: pd.DataFrame,
) -> None:
    fig = plt.figure(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    fig.text(0.5, 0.96, "Step 7 — Walk-Forward Validation: Fixed vs Adaptive Consensus",
             ha="center", fontsize=14, fontweight="bold", color="white")
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35,
                           left=0.06, right=0.97, top=0.90, bottom=0.06)

    m_fix = wf_df.attrs.get("metrics_fixed", {})
    m_adp = wf_df.attrs.get("metrics_adaptive", {})

    if wf_df.empty:
        for ax in [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]:
            _styled_ax(ax)
            ax.text(0.5, 0.5, "No walk-forward data", ha="center", va="center",
                    color="white", transform=ax.transAxes)
        pdf.savefig(fig, dpi=_DPI, facecolor=_DARK_BG)
        plt.close(fig)
        return

    y_true = wf_df["y_true"].values
    y_fix  = wf_df["fixed_score"].values
    y_adp  = wf_df["adaptive_score"].values

    # ROC curves
    ax_roc = fig.add_subplot(gs[0, 0])
    _styled_ax(ax_roc, "ROC Curves: Fixed vs Adaptive")
    try:
        from sklearn.metrics import roc_curve
        fpr_f, tpr_f, _ = roc_curve(y_true, y_fix)
        fpr_a, tpr_a, _ = roc_curve(y_true, y_adp)
        ax_roc.plot(fpr_f, tpr_f, color="#95a5a6", lw=2,
                    label=f"Fixed AUC={m_fix.get('roc_auc','?'):.3f}")
        ax_roc.plot(fpr_a, tpr_a, color="#e74c3c", lw=2,
                    label=f"Adaptive AUC={m_adp.get('roc_auc','?'):.3f}")
        ax_roc.plot([0, 1], [0, 1], "--", color="#555", lw=1)
        ax_roc.legend(fontsize=8, facecolor="#222", labelcolor="white")
    except Exception:
        ax_roc.text(0.5, 0.5, "ROC unavailable", ha="center", va="center", color="white")
    ax_roc.set_xlabel("FPR", color="#aaa", fontsize=8)
    ax_roc.set_ylabel("TPR", color="#aaa", fontsize=8)

    # Metric comparison bar
    ax_met = fig.add_subplot(gs[0, 1])
    _styled_ax(ax_met, "Performance Comparison")
    labels_m = ["AUC", "F1", "Brier↓"]
    fix_vals = [m_fix.get("roc_auc", 0), m_fix.get("f1", 0), m_fix.get("brier", 0)]
    adp_vals = [m_adp.get("roc_auc", 0), m_adp.get("f1", 0), m_adp.get("brier", 0)]
    x = np.arange(len(labels_m))
    ax_met.bar(x - 0.2, fix_vals, 0.35, color="#95a5a6", label="Fixed", alpha=0.85)
    ax_met.bar(x + 0.2, adp_vals, 0.35, color="#e74c3c", label="Adaptive", alpha=0.85)
    ax_met.set_xticks(x)
    ax_met.set_xticklabels(labels_m, color="white", fontsize=9)
    ax_met.tick_params(colors="white")
    ax_met.legend(fontsize=8, facecolor="#222", labelcolor="white")

    # Time-series of scores
    ax_ts = fig.add_subplot(gs[1, :])
    _styled_ax(ax_ts, "Test-Period Predictions Over Time")
    if "date" in wf_df.columns:
        dates = pd.to_datetime(wf_df["date"])
        ax_ts.fill_between(dates, y_true * 100, alpha=0.3, color="#f1c40f",
                           label="Actual Crash (×100)")
        ax_ts.plot(dates, y_fix * 100, color="#95a5a6", lw=1, alpha=0.8, label="Fixed")
        ax_ts.plot(dates, y_adp * 100, color="#e74c3c", lw=1.5, label="Adaptive")
        ax_ts.axhline(ADAPTIVE_SIGNAL_THRESHOLD * 100, color="white",
                      lw=1, ls="--", alpha=0.5)
        ax_ts.set_xlabel("Date", color="#aaa", fontsize=8)
        ax_ts.set_ylabel("Bubble Prob (%)", color="#aaa", fontsize=8)
        ax_ts.legend(fontsize=8, facecolor="#222", labelcolor="white")

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_research_question(
    pdf: PdfPages, divergence: dict,
) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    ax.set_facecolor(_DARK_BG)
    ax.axis("off")
    fig.text(0.5, 0.97, "Step 8 — Research Question: Why Do Timeframes Diverge?",
             ha="center", fontsize=14, fontweight="bold", color="white")

    text = divergence.get("explanation", "Analysis not available.")
    ax.text(0.02, 0.92, text, transform=ax.transAxes,
            va="top", ha="left", fontsize=8, color="#ddd",
            family="monospace",
            bbox=dict(facecolor=_PANEL_BG, edgecolor="#2980b9",
                      boxstyle="round,pad=0.6"))

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_best_window_table(
    pdf: PdfPages, best_tbl: pd.DataFrame,
) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    ax.set_facecolor(_DARK_BG)
    ax.axis("off")
    fig.text(0.5, 0.97, "Step 3 — Regime → Best Window Lookup Table",
             ha="center", fontsize=14, fontweight="bold", color="white")

    if best_tbl.empty:
        ax.text(0.5, 0.5, "No data available", ha="center", va="center",
                color="white", transform=ax.transAxes)
        pdf.savefig(fig, dpi=_DPI, facecolor=_DARK_BG)
        plt.close(fig)
        return

    col_map = {
        "regime":       "Market Regime",
        "best_window":  "Best Window (d)",
        "best_auc":     "AUC",
        "best_f1":      "F1",
        "n_obs":        "N",
        "crash_rate":   "Crash Rate",
    }
    show_cols  = [c for c in col_map if c in best_tbl.columns]
    col_labels = [col_map[c] for c in show_cols]
    rows_data  = []
    for _, r in best_tbl.iterrows():
        row = []
        for c in show_cols:
            v = r[c]
            if c in ("regime",): row.append(str(v))
            elif c == "best_window": row.append(f"{int(v)}d")
            elif c in ("best_auc", "best_f1", "crash_rate"): row.append(f"{float(v):.3f}")
            else: row.append(str(int(v) if np.isfinite(float(v)) else v))
        rows_data.append(row)

    tbl = ax.table(cellText=rows_data, colLabels=col_labels,
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#444")
        regime_name = rows_data[r-1][0] if r > 0 else ""
        bg = REGIME_COLOR_MAP.get(regime_name, _PANEL_BG) if r > 0 else "#1a5276"
        cell.set_facecolor(bg)
        cell.set_text_props(color="white",
                            fontweight="bold" if r == 0 else "normal")
    tbl.scale(1.2, 2.8)

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def _page_conclusions(
    pdf: PdfPages,
    tf_acc: pd.DataFrame,
    best_tbl: pd.DataFrame,
    wf_metrics_fix: dict,
    wf_metrics_adp: dict,
    current_regime: str,
    adaptive_res: dict,
) -> None:
    fig, ax = plt.subplots(figsize=_FIG_SIZE, facecolor=_DARK_BG)
    ax.set_facecolor(_DARK_BG)
    ax.axis("off")
    fig.text(0.5, 0.97, "Phase 9 — Conclusions",
             ha="center", fontsize=16, fontweight="bold", color="white")

    best_overall_ws = int(tf_acc.sort_values("roc_auc", ascending=False).iloc[0]["window_size"]) \
                      if not tf_acc.empty else "N/A"
    best_overall_auc = float(tf_acc.sort_values("roc_auc", ascending=False).iloc[0]["roc_auc"]) \
                       if not tf_acc.empty else float("nan")
    adapt_bp  = adaptive_res.get("adaptive_bubble_prob", float("nan"))
    fixed_bp  = adaptive_res.get("old_bubble_prob", float("nan"))
    best_w    = max(adaptive_res.get("weights", {}).items(),
                    key=lambda x: x[1], default=(None, 0))

    def _p(v): return f"{v*100:.1f}%" if np.isfinite(v) else "N/A"
    def _f(v): return f"{v:.3f}" if np.isfinite(float(v or float('nan'))) else "N/A"

    lines = [
        "=" * 78,
        "PHASE 9 — ADAPTIVE TIMEFRAME SELECTION ENGINE: RESULTS",
        "=" * 78,
        "",
        "OVERALL TIMEFRAME ACCURACY (all regimes combined):",
    ]
    if not tf_acc.empty:
        for _, r in tf_acc.sort_values("roc_auc", ascending=False).iterrows():
            lines.append(f"  {int(r['window_size']):>4}d : AUC={_f(r['roc_auc'])}  "
                         f"F1={_f(r['f1'])}  Brier={_f(r['brier_score'])}")

    lines += [
        "",
        "REGIME → BEST WINDOW LOOKUP TABLE:",
    ]
    if not best_tbl.empty:
        for _, r in best_tbl.iterrows():
            lines.append(f"  {str(r['regime']):<22}: best={int(r['best_window'])}d  "
                         f"AUC={_f(r['best_auc'])}  F1={_f(r['best_f1'])}")

    lines += [
        "",
        f"WALK-FORWARD VALIDATION (test period):",
        f"  Fixed equal-weight consensus   AUC={_f(wf_metrics_fix.get('roc_auc', float('nan')))}  "
        f"F1={_f(wf_metrics_fix.get('f1', float('nan')))}  Brier={_f(wf_metrics_fix.get('brier', float('nan')))}",
        f"  Adaptive regime-aware          AUC={_f(wf_metrics_adp.get('roc_auc', float('nan')))}  "
        f"F1={_f(wf_metrics_adp.get('f1', float('nan')))}  Brier={_f(wf_metrics_adp.get('brier', float('nan')))}",
        f"  Improvement in AUC: "
        + (f"+{(wf_metrics_adp.get('roc_auc',0) - wf_metrics_fix.get('roc_auc',0)):.3f}"
           if all(np.isfinite(wf_metrics_adp.get(k,float('nan')))
                  for k in ['roc_auc']) else "N/A"),
        "",
        f"CURRENT LIVE PREDICTION ({current_regime} regime):",
        f"  Fixed equal-weight bubble prob : {_p(fixed_bp)}",
        f"  Adaptive consensus bubble prob : {_p(adapt_bp)}",
        f"  Highest-weighted timeframe     : {best_w[0]}d (weight={best_w[1]:.3f})",
        "",
        "=" * 78,
        "KEY FINDING:",
        f"  The correct question is NOT 'what is the bubble probability?'",
        f"  It is: 'which LPPLS timeframe is most trustworthy TODAY?'",
        f"  In the current {current_regime} regime, the {best_w[0]}d window",
        f"  receives the highest weight based on historical AUC performance.",
        "=" * 78,
    ]

    ax.text(0.02, 0.94, "\n".join(lines), transform=ax.transAxes,
            va="top", ha="left", fontsize=7.8, color="#ddd", family="monospace",
            bbox=dict(facecolor=_PANEL_BG, edgecolor="#27ae60",
                      boxstyle="round,pad=0.5", lw=2))

    pdf.savefig(fig, dpi=_DPI, bbox_inches="tight", facecolor=_DARK_BG)
    plt.close(fig)


def generate_pdf_report(
    tf_acc:         pd.DataFrame,
    regime_perf:    pd.DataFrame,
    weight_table:   pd.DataFrame,
    wf_df:          pd.DataFrame,
    best_tbl:       pd.DataFrame,
    divergence:     dict,
    live_table:     pd.DataFrame,
    adaptive_res:   dict,
    explanation:    str,
    current_regime: str,
    regime_price_df: pd.DataFrame,
    path:           Path = ADAPTIVE_REPORT_PDF,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Generating Phase 9 PDF report: %s", path)
    with PdfPages(str(path)) as pdf:
        _page_executive_summary(pdf, live_table, adaptive_res, current_regime, explanation)
        _page_timeframe_accuracy(pdf, tf_acc)
        _page_regime_classification(pdf, regime_price_df)
        _page_regime_performance_heatmap(pdf, regime_perf)
        _page_best_window_table(pdf, best_tbl)
        _page_adaptive_weights(pdf, weight_table)
        _page_walkforward(pdf, wf_df)
        _page_research_question(pdf, divergence)
        _page_conclusions(
            pdf, tf_acc, best_tbl,
            wf_df.attrs.get("metrics_fixed", {}),
            wf_df.attrs.get("metrics_adaptive", {}),
            current_regime, adaptive_res,
        )
        d = pdf.infodict()
        d["Title"]   = "Phase 9 Adaptive Timeframe Selection Engine"
        d["Subject"] = "LPPLS Regime-Aware Timeframe Weighting"
    logger.info("PDF saved: %s", path)


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="run_adaptive_timeframe",
        description="Phase 9 — Adaptive Timeframe Selection Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--end-date", type=str, default=None,
                   help="Analysis date YYYY-MM-DD (default: latest in data)")
    p.add_argument("--run-mtf", action="store_true",
                   help="Run multi-timeframe ensemble for live prediction")
    p.add_argument("--fast", action="store_true",
                   help="Fast mode for MTF run (if --run-mtf)")
    p.add_argument("--no-plots", action="store_true",
                   help="Skip PDF report")
    p.add_argument("--force-regen", action="store_true",
                   help="Recompute historical signals even if cache exists")
    p.add_argument("--log-price-col", type=str, default="Log_Close")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv=None):
    args    = _parse_args(argv)
    t_start = time.perf_counter()

    logger.info("=" * 70)
    logger.info("Phase 9 — Adaptive Timeframe Selection Engine")
    logger.info("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────
    price_df  = _load_price_data()
    hist_df   = _load_historical_validation()
    end_date  = args.end_date or str(price_df["Date"].max().date())
    logger.info("End date: %s | Historical rows: %d", end_date, len(hist_df))

    # ── Step 2: Regime classification ────────────────────────────────────
    from src.regime_classifier import classify_regimes
    logger.info("Classifying market regimes...")
    price_regime_df = classify_regimes(price_df)

    # Merge regime into historical validation by date
    regime_map = (
        price_regime_df[["Date", "Regime"]]
        .rename(columns={"Date": "window_end_date"})
        .drop_duplicates("window_end_date")
        .set_index("window_end_date")["Regime"]
        .to_dict()
    )
    hist_df["Regime"] = hist_df["window_end_date"].map(regime_map).fillna("Low_Volatility")

    # Current regime
    current_date  = pd.Timestamp(end_date)
    current_row   = price_regime_df[price_regime_df["Date"] <= current_date].iloc[-1]
    current_regime = str(current_row.get("Regime", "Low_Volatility"))
    vol_ratio      = float(current_row.get("vol_ratio",  1.0))
    trend_str      = float(current_row.get("ma20_slope", 0.0))
    logger.info("Current regime: %s | vol_ratio=%.2f | trend=%.4f",
                current_regime, vol_ratio, trend_str)

    # Merge regime for visualisation (add Bubble_Score to price_regime_df)
    bs_map = hist_df.set_index("window_end_date")["Bubble_Score"].to_dict()
    price_regime_df["Bubble_Score"] = price_regime_df["Date"].map(bs_map)

    # ── Step 1: Historical signal computation ────────────────────────────
    from src.timeframe_evaluator import (
        compute_all_window_signals,
        compute_timeframe_accuracy,
        compute_regime_performance,
        build_regime_best_window_table,
        analyze_timeframe_divergence,
    )

    if ADAPTIVE_SIGNALS_CSV.exists() and not args.force_regen:
        logger.info("Loading cached signals: %s", ADAPTIVE_SIGNALS_CSV)
        signals_df = pd.read_csv(ADAPTIVE_SIGNALS_CSV)
        signals_df["date"] = pd.to_datetime(signals_df["date"])
    else:
        logger.info("Computing per-timeframe proxy signals...")
        signals_df = compute_all_window_signals(hist_df)
        # Merge regime into signals
        signals_df["regime"] = signals_df["date"].map(regime_map).fillna("Low_Volatility")
        signals_df.to_csv(ADAPTIVE_SIGNALS_CSV, index=False)
        logger.info("Signals cached: %s (%d rows)", ADAPTIVE_SIGNALS_CSV, len(signals_df))

    # Merge regime if not already present
    if "regime" not in signals_df.columns or signals_df["regime"].isna().all():
        signals_df["regime"] = signals_df["date"].map(regime_map).fillna("Low_Volatility")

    # ── Step 1 (cont): Per-timeframe accuracy ────────────────────────────
    logger.info("Computing timeframe accuracy metrics...")
    tf_acc = compute_timeframe_accuracy(signals_df)
    tf_acc.to_csv(ADAPTIVE_TF_ACCURACY_CSV, index=False)
    logger.info("Saved: %s", ADAPTIVE_TF_ACCURACY_CSV.name)

    # ── Step 3: Regime performance ────────────────────────────────────────
    logger.info("Computing regime × timeframe performance...")
    regime_perf = compute_regime_performance(signals_df)
    regime_perf.to_csv(ADAPTIVE_REGIME_PERF_CSV, index=False)
    logger.info("Saved: %s", ADAPTIVE_REGIME_PERF_CSV.name)

    best_tbl = build_regime_best_window_table(regime_perf)

    # ── Step 4: Adaptive weight table ─────────────────────────────────────
    from src.adaptive_consensus import (
        build_adaptive_weight_table,
        compute_adaptive_weights,
        explain_weights,
        apply_adaptive_consensus_to_mtf,
        live_prediction_table,
        run_walkforward_validation,
    )
    logger.info("Building adaptive weight table...")
    weight_table = build_adaptive_weight_table(regime_perf)
    weight_table.to_csv(ADAPTIVE_WEIGHTS_CSV)
    logger.info("Saved: %s", ADAPTIVE_WEIGHTS_CSV.name)

    # ── Step 7: Walk-forward validation ────────────────────────────────────
    logger.info("Running walk-forward validation...")
    wf_df = run_walkforward_validation(signals_df, price_regime_df)
    wf_df.drop(columns=["max_dd_30d"], errors="ignore").to_csv(
        ADAPTIVE_WALKFORWARD_CSV, index=False)
    logger.info("Saved: %s", ADAPTIVE_WALKFORWARD_CSV.name)

    # ── Step 5 & 6: Live adaptive prediction ─────────────────────────────
    current_weights = compute_adaptive_weights(
        regime=current_regime,
        weight_table=weight_table,
        vol_ratio=vol_ratio,
        trend_strength=trend_str,
    )

    # ── Optional: Run MTF for live bubble probabilities ───────────────────
    mtf = None
    if args.run_mtf:
        logger.info("Running Multi-Timeframe ensemble (live)...")
        from src.multi_timeframe import MultiTimeframeLPPLS
        mtf = MultiTimeframeLPPLS(fast_mode=args.fast)
        mtf.fit_all(price_df, end_date=end_date)

    # Build adaptive_res: live per-timeframe bubble probs
    if mtf is not None:
        adaptive_res = apply_adaptive_consensus_to_mtf(
            mtf, weight_table, current_regime, vol_ratio, trend_str,
        )
    else:
        # Use latest row from signals (most recent date)
        latest = signals_df[
            signals_df["date"] == signals_df["date"].max()
        ].set_index("window_size")["bubble_prob"].to_dict()
        row_sigs = {int(k): float(v) for k, v in latest.items()}
        from src.adaptive_consensus import adaptive_consensus_predict
        adp_bp  = adaptive_consensus_predict(row_sigs, current_weights)
        old_bp  = float(np.mean([v for v in row_sigs.values() if np.isfinite(v)]))
        adaptive_res = {
            "adaptive_bubble_prob": adp_bp,
            "old_bubble_prob":      old_bp,
            "weights":              current_weights,
            "per_tf_probs":         row_sigs,
            "regime":               current_regime,
        }

    # Explainability
    explanation = explain_weights(
        regime=current_regime,
        weights=current_weights,
        weight_table=weight_table,
        regime_perf=regime_perf,
        vol_ratio=vol_ratio,
        trend_str=trend_str,
    )

    live_tbl = live_prediction_table(mtf, adaptive_res, regime_perf) \
               if mtf else pd.DataFrame()

    # ── Step 8: Research question ─────────────────────────────────────────
    divergence = analyze_timeframe_divergence(signals_df, price_df, regime_perf)

    # ── Save adaptive consensus CSV ───────────────────────────────────────
    if not wf_df.empty:
        # Append live prediction row
        live_row = pd.DataFrame([{
            "date":           end_date,
            "y_true":         float("nan"),
            "fixed_score":    adaptive_res["old_bubble_prob"],
            "adaptive_score": adaptive_res["adaptive_bubble_prob"],
            "regime":         current_regime,
        }])
        consensus_out = pd.concat([wf_df[["date","fixed_score","adaptive_score","regime"]],
                                   live_row], ignore_index=True)
        consensus_out.to_csv(ADAPTIVE_CONSENSUS_CSV, index=False)
        logger.info("Saved: %s", ADAPTIVE_CONSENSUS_CSV.name)

    # ── PDF report ────────────────────────────────────────────────────────
    if not args.no_plots:
        generate_pdf_report(
            tf_acc=tf_acc,
            regime_perf=regime_perf,
            weight_table=weight_table,
            wf_df=wf_df,
            best_tbl=best_tbl,
            divergence=divergence,
            live_table=live_tbl,
            adaptive_res=adaptive_res,
            explanation=explanation,
            current_regime=current_regime,
            regime_price_df=price_regime_df,
        )

    # ── Final print ────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t_start
    def _p(v): return f"{v*100:.1f}%" if np.isfinite(float(v or float("nan"))) else "N/A"

    print()
    print("=" * 70)
    print("  PHASE 9 — ADAPTIVE TIMEFRAME SELECTION RESULTS")
    print("=" * 70)
    print(f"  End date          : {end_date}")
    print(f"  Current Regime    : {current_regime}")
    print()
    print("  Per-Timeframe Accuracy (all regimes):")
    if not tf_acc.empty:
        for _, r in tf_acc.iterrows():
            print(f"    {int(r['window_size']):>4}d : AUC={r['roc_auc']:.3f}  "
                  f"F1={r['f1']:.3f}  Brier={r['brier_score']:.4f}")
    print()
    print("  Regime → Best Window:")
    if not best_tbl.empty:
        for _, r in best_tbl.iterrows():
            print(f"    {str(r['regime']):<22}: {int(r['best_window'])}d  "
                  f"(AUC={r['best_auc']:.3f})")
    print()
    print(f"  LIVE PREDICTION ({current_regime} regime):")
    print(f"    Fixed consensus   : {_p(adaptive_res['old_bubble_prob'])}")
    print(f"    Adaptive consensus: {_p(adaptive_res['adaptive_bubble_prob'])}")
    best_ws = max(current_weights, key=current_weights.get)
    print(f"    Highest weight    : {best_ws}d ({current_weights[best_ws]:.3f})")
    print()
    print(f"  Outputs: {ADAPTIVE_DIR}")
    print(f"  Runtime : {elapsed:.0f}s")
    print("=" * 70)
    print()
    print("  EXPLANATION:")
    print(explanation)


if __name__ == "__main__":
    main()
