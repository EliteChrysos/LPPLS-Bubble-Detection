"""
config.py
---------
Central configuration for the LPPLS research pipeline.
All tunable constants live here so every other module imports from one place.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CLEANED_DATA_PATH: Path = DATA_DIR / "cleaned_nifty.csv"

# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
TICKER: str = "^NSEI"                  # NSE NIFTY 50 index
PERIOD: str = "10y"                    # Approx. 10 years of daily data
INTERVAL: str = "1d"                   # Daily OHLCV bars

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
ROLLING_VOLATILITY_WINDOW: int = 20   # Days for rolling std of log returns
MA_SHORT: int = 50                     # Short moving average period
MA_MEDIUM: int = 100                   # Medium moving average period
MA_LONG: int = 200                     # Long moving average period

TRADING_DAYS_PER_YEAR: int = 252       # Used to annualise volatility

# ---------------------------------------------------------------------------
# Rolling window (LPPLS preparation)
# ---------------------------------------------------------------------------
DEFAULT_WINDOW_SIZE: int = 100         # Default lookback for LPPLS windows
SAMPLE_WINDOW_SEED: int = 42           # RNG seed for reproducible sampling

# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
FIGURE_DPI: int = 150
FIGURE_SIZE: tuple[int, int] = (14, 5)
STYLE: str = "seaborn-v0_8-whitegrid"
COLOR_PRICE: str = "#1f4e79"
COLOR_LOG: str = "#c00000"
COLOR_RETURN: str = "#375623"
COLOR_VOLATILITY: str = "#7030a0"
COLOR_MA_SHORT: str = "#e67e22"
COLOR_MA_MEDIUM: str = "#2980b9"
COLOR_MA_LONG: str = "#c0392b"

# ---------------------------------------------------------------------------
# Phase 1B.2 — Validation framework
# ---------------------------------------------------------------------------
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_RESULTS_PATH: Path = RESULTS_DIR / "validation_results.csv"
BEST_MODEL_SUMMARY_PATH: Path = RESULTS_DIR / "best_model_summary.txt"

# Parameter grid for the sweep (Step 1)
SWEEP_TC:    list[float] = [110.0, 120.0, 130.0, 140.0, 150.0, 160.0]
SWEEP_M:     list[float] = [0.2, 0.4, 0.6, 0.8, 0.95]
SWEEP_OMEGA: list[float] = [6.0, 8.0, 10.0, 12.0, 14.0]

# Baseline for sensitivity analysis (Step 8)
SENSITIVITY_BASELINE: dict[str, float] = {"tc": 130.0, "m": 0.5, "omega": 8.0}

SENSITIVITY_TC_DELTAS:    list[float] = [-5.0, -2.0, -1.0, 0.0, +1.0, +2.0, +5.0]
SENSITIVITY_M_DELTAS:     list[float] = [-0.05, -0.02, 0.0, +0.02, +0.05]
SENSITIVITY_OMEGA_DELTAS: list[float] = [-1.0, -0.5, 0.0, +0.5, +1.0]

# Number of top models shown in the ranking table (Step 5)
TOP_N_MODELS: int = 20

# Colours used exclusively in Phase 1B.2 plots
COLOR_RESIDUAL:    str = "#2c3e50"
COLOR_FITTED:      str = "#e74c3c"
COLOR_ACTUAL:      str = "#1f4e79"
COLOR_SENSITIVITY: str = "#8e44ad"
COLOR_ZERO_LINE:   str = "#7f8c8d"

# ---------------------------------------------------------------------------
# Phase 1C — Nonlinear Optimiser
# ---------------------------------------------------------------------------
OPTIM_RESULTS_CSV:    Path = RESULTS_DIR / "optimized_lppls.csv"
OPTIM_REPORT_TXT:     Path = RESULTS_DIR / "optimization_report.txt"

# Hard bounds passed to L-BFGS-B.
# tc: at least 5 and at most 60 ordinal steps beyond the window end (N−1).
# m:  JLS constraint (0.1, 0.99)
# ω:  empirical range (6, 15)
OPTIM_TC_MARGIN_LOW:  int   = 5     # tc ≥ N + TC_MARGIN_LOW
OPTIM_TC_MARGIN_HIGH: int   = 60    # tc ≤ N + TC_MARGIN_HIGH  (N = window length)
OPTIM_M_BOUNDS:   tuple[float, float] = (0.10, 0.99)
OPTIM_OMEGA_BOUNDS: tuple[float, float] = (6.0, 15.0)

# Multi-start grid: Cartesian product of these lists gives all starting points.
# 5 × 4 × 5 = 100 independent optimisations.
OPTIM_START_TC_OFFSETS: list[float] = [5.0, 15.0, 25.0, 40.0, 55.0]   # added to N−1
OPTIM_START_M:    list[float] = [0.2, 0.4, 0.6, 0.8]
OPTIM_START_OMEGA: list[float] = [6.0, 8.0, 10.0, 12.0, 14.0]

# L-BFGS-B solver settings
OPTIM_MAX_ITER:   int   = 1_000
OPTIM_FTOL:       float = 1e-12     # fractional SSE convergence tolerance
OPTIM_GTOL:       float = 1e-8      # gradient norm tolerance

# Penalty returned when the objective is evaluated at an infeasible point
OPTIM_INFEASIBLE_PENALTY: float = 1e10

# Colours exclusive to Phase 1C
COLOR_CONVERGENCE: str = "#27ae60"
COLOR_MULTISTART:  str = "#f39c12"
COLOR_BEST_FIT:    str = "#c0392b"

# ---------------------------------------------------------------------------
# Phase 1D — Rolling LPPLS Engine
# ---------------------------------------------------------------------------
ROLLING_RESULTS_CSV:  Path = RESULTS_DIR / "rolling_lppls_results.csv"
ROLLING_SUMMARY_TXT:  Path = RESULTS_DIR / "rolling_summary.txt"

# Reduced multi-start grid for rolling mode.
# Phase 1C used 100 starts (5×4×5) for a single-window demo.
# Rolling mode uses 18 starts (3×2×3) to keep total runtime practical
# across ~2364 windows while still providing good coverage.
ROLLING_START_TC_OFFSETS: list[float] = [5.0, 25.0, 55.0]   # offsets above t_max
ROLLING_START_M:          list[float] = [0.3, 0.6]
ROLLING_START_OMEGA:      list[float] = [6.0, 10.0, 14.0]
# Total starts per window: 3 × 2 × 3 = 18

# Quality filter thresholds (Step 4)
ROLLING_MIN_R2:          float = 0.50   # minimum R² for a fit to be considered valid
ROLLING_M_VALID_RANGE:   tuple[float, float] = (0.1, 1.0)
ROLLING_OMEGA_VALID_RANGE: tuple[float, float] = (6.0, 15.0)

# Progress reporting cadence (Step 5)
ROLLING_PROGRESS_INTERVAL: int = 100

# Parallel processing defaults (Step 6)
ROLLING_DEFAULT_WORKERS: int = 1        # 1 = sequential; >1 = multiprocessing

# Phase 1D plot colours
COLOR_TC_HORIZON:   str = "#1a5276"
COLOR_R2_SERIES:    str = "#1e8449"
COLOR_M_SERIES:     str = "#7d3c98"
COLOR_OMEGA_SERIES: str = "#d35400"
COLOR_SSE_SERIES:   str = "#922b21"
COLOR_VALID:        str = "#27ae60"
COLOR_INVALID:      str = "#c0392b"

# ---------------------------------------------------------------------------
# Phase 2 — Bubble Confidence Engine
# ---------------------------------------------------------------------------
BUBBLE_INDICATOR_CSV:   Path = RESULTS_DIR / "bubble_indicator.csv"
BUBBLE_EVENTS_CSV:      Path = RESULTS_DIR / "bubble_events.csv"
BUBBLE_DASHBOARD_TXT:   Path = RESULTS_DIR / "bubble_dashboard_summary.txt"

# Composite Bubble Score weights (must sum to 1.0)
BUBBLE_WEIGHT_QUALITY:   float = 0.30
BUBBLE_WEIGHT_PHYSICS:   float = 0.30
BUBBLE_WEIGHT_PROXIMITY: float = 0.20
BUBBLE_WEIGHT_STABILITY: float = 0.20

# Quality Score sub-weights (must sum to 1.0)
QUALITY_WEIGHT_R2:          float = 0.40
QUALITY_WEIGHT_RMSE:        float = 0.20
QUALITY_WEIGHT_CONVERGENCE: float = 0.20
QUALITY_WEIGHT_CONDITION:   float = 0.20

# Physics Score — valid interior ranges for LPPLS parameters
PHYSICS_M_LOW:       float = 0.10    # hard lower bound (optimizer bound)
PHYSICS_M_HIGH:      float = 0.99    # hard upper bound (optimizer bound)
PHYSICS_OMEGA_LOW:   float = 6.0     # hard lower bound
PHYSICS_OMEGA_HIGH:  float = 15.0    # hard upper bound
# Boundary penalty margin — parameters within this margin of a bound
# are considered "boundary solutions" and penalised in the physics score
PHYSICS_BOUNDARY_MARGIN_M:     float = 0.03   # |m - bound| < margin → penalised
PHYSICS_BOUNDARY_MARGIN_OMEGA: float = 0.30   # |ω - bound| < margin → penalised

# Crash Proximity Score breakpoints (calendar days)
PROXIMITY_BREAKPOINTS: list[tuple[float, float]] = [
    (10.0,  100.0),   # ≤ 10 days  → score 100
    (20.0,   90.0),   # ≤ 20 days  → score  90
    (40.0,   75.0),   # ≤ 40 days  → score  75
    (60.0,   50.0),   # ≤ 60 days  → score  50
    (84.0,   25.0),   # ≤ 84 days  → score  25
    (float("inf"), 10.0),  # > 84 days → score  10
]

# Parameter Stability — rolling windows (in number of sequential fit rows)
STABILITY_WINDOWS: list[int] = [5, 10, 20]

# Parameter scale denominators for stability normalisation
STABILITY_TC_SCALE:    float = 55.0   # half-range of tc_horizon_trading_days
STABILITY_M_SCALE:     float = 0.445  # half-range of m ∈ (0.10, 0.99)
STABILITY_OMEGA_SCALE: float = 4.5    # half-range of ω ∈ (6, 15)

# Bubble Score regime thresholds
BUBBLE_REGIME_THRESHOLDS: list[tuple[float, str]] = [
    (20.0, "Normal"),
    (40.0, "Watch"),
    (60.0, "Elevated"),
    (80.0, "High Risk"),
    (101.0, "Critical Bubble"),
]

# Confidence rating thresholds (keyed on Quality Score)
CONFIDENCE_THRESHOLDS: list[tuple[float, str]] = [
    (75.0, "Very High"),
    (55.0, "High"),
    (35.0, "Medium"),
    (15.0, "Low"),
    (0.0,  "Very Low"),
]

# Bubble event detection parameters
BUBBLE_EVENT_THRESHOLD:       float = 80.0   # min Bubble Score to enter an event
BUBBLE_EVENT_MIN_CONSECUTIVE: int   = 5      # min consecutive windows to count

# Bubble regime colour palette
COLOR_REGIME_NORMAL:   str = "#27ae60"
COLOR_REGIME_WATCH:    str = "#f1c40f"
COLOR_REGIME_ELEVATED: str = "#e67e22"
COLOR_REGIME_HIGH:     str = "#e74c3c"
COLOR_REGIME_CRITICAL: str = "#8e44ad"

REGIME_COLORS: dict[str, str] = {
    "Normal":          COLOR_REGIME_NORMAL,
    "Watch":           COLOR_REGIME_WATCH,
    "Elevated":        COLOR_REGIME_ELEVATED,
    "High Risk":       COLOR_REGIME_HIGH,
    "Critical Bubble": COLOR_REGIME_CRITICAL,
}

# ---------------------------------------------------------------------------
# Phase 3 — Historical Validation Framework
# ---------------------------------------------------------------------------
VALIDATION_CSV:         Path = RESULTS_DIR / "historical_validation.csv"
VALIDATION_SUMMARY_TXT: Path = RESULTS_DIR / "validation_summary.txt"
VALIDATION_REPORT_PDF:  Path = RESULTS_DIR / "validation_report.pdf"

# Forward-return / drawdown horizons (trading days)
VALIDATION_HORIZONS: list[int] = [5, 10, 20, 30, 60]

# Market correction definition for confusion matrix / ROC
CORRECTION_THRESHOLD:  float = -0.10   # -10% max drawdown within horizon
CORRECTION_HORIZON:    int   = 30      # trading days to look forward

# Default Bubble Score threshold used as signal in confusion matrix
SIGNAL_THRESHOLD:      float = 60.0    # rows >= threshold -> predicted bubble

# High / Low split for statistical tests (Mann-Whitney, KS, t-test)
HIGH_LOW_SPLIT:        float = 60.0

# Bubble Score bins for binned analysis
SCORE_BINS:       list[float] = [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
SCORE_BIN_LABELS: list[str]  = ["0-20", "20-40", "40-60", "60-80", "80-100"]

# Event-study pre / post window (trading days)
EVENT_PRE_POST_WINDOW: int = 20

# Rolling accuracy window (trading days)
ROLLING_ACCURACY_WINDOW: int = 60

# ROC threshold sweep step size
ROC_THRESHOLD_STEP: float = 0.5

# Phase 3 colours
COLOR_CORRECT:   str = "#27ae60"
COLOR_INCORRECT: str = "#c0392b"
COLOR_ROC_LINE:  str = "#2980b9"
COLOR_BASELINE:  str = "#7f8c8d"

# ---------------------------------------------------------------------------
# Phase 4 — Failure Analysis Framework
# ---------------------------------------------------------------------------
FAILURE_ANALYSIS_DIR: Path = RESULTS_DIR / "failure_analysis"
FAILURE_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

FA_FAILURE_CSV:            Path = FAILURE_ANALYSIS_DIR / "failure_analysis.csv"
FA_CROSS_MARKET_CSV:       Path = FAILURE_ANALYSIS_DIR / "cross_market_results.csv"
FA_WINDOW_LENGTH_CSV:      Path = FAILURE_ANALYSIS_DIR / "window_length_results.csv"
FA_PARAM_CONSTRAINT_CSV:   Path = FAILURE_ANALYSIS_DIR / "parameter_constraint_results.csv"
FA_OPTIMIZER_CSV:          Path = FAILURE_ANALYSIS_DIR / "optimizer_comparison.csv"
FA_REPORT_PDF:             Path = FAILURE_ANALYSIS_DIR / "LPPLS_failure_report.pdf"
FA_EVENT_INSPECTION_PDF:   Path = FAILURE_ANALYSIS_DIR / "event_inspection.pdf"

# Window length study
FA_WINDOW_SIZES: list[int] = [60, 80, 100, 120, 150, 180, 200]
FA_WINDOW_SAMPLE_N: int = 200      # windows to sample per configuration

# Parameter constraint study  (each entry = one (m_lo, m_hi, omega_lo, omega_hi) variant)
FA_M_RANGES: list[tuple[float, float]] = [
    (0.10, 0.99),
    (0.20, 0.80),
    (0.30, 0.70),
]
FA_OMEGA_RANGES: list[tuple[float, float]] = [
    (6.0, 15.0),
    (5.0, 12.0),
    (7.0, 14.0),
]

# Reduced start grid used inside failure-analysis studies (6 starts = 3×1×2×1)
FA_TC_OFFSETS:   list[float] = [5.0, 25.0, 55.0]
FA_M_STARTS:     list[float] = [0.3, 0.6]
FA_OMEGA_STARTS: list[float] = [6.0, 10.0, 14.0]

# Optimizer comparison
FA_OPT_N_WINDOWS: int = 30    # windows used for algorithm-comparison study
FA_OPT_DE_MAXITER:  int = 200
FA_OPT_DA_MAXITER:  int = 2000
FA_OPT_BH_NITER:    int = 25

# Event inspection
FA_TOP_N_EVENTS: int = 20

# Cross-market tickers (Yahoo Finance symbols for Indian indices)
FA_CROSS_MARKET_TICKERS: dict[str, str] = {
    "NIFTY50":     "^NSEI",
    "BANKNIFTY":   "^NSEBANK",
    "SENSEX":      "^BSESN",
    "NIFTY_IT":    "^CNXIT",
    "NIFTY_AUTO":  "^CNXAUTO",
    "NIFTY_PHARMA":"^CNXPHARMA",
    "NIFTY_PSU":   "^CNXPSUBANK",
}
FA_CROSS_MARKET_PERIOD: str = "10y"
FA_CROSS_MARKET_WINDOW: int = 100

# Sensitivity study parameter grid
FA_SENS_TC_HIGH:           list[int]   = [30, 60, 90, 120]
FA_SENS_MIN_R2:            list[float] = [0.30, 0.40, 0.50, 0.60, 0.70]
FA_SENS_BUBBLE_THRESHOLD:  list[float] = [40.0, 50.0, 60.0, 70.0, 80.0]
FA_SENS_SIGNAL_THRESHOLD:  list[float] = [40.0, 50.0, 60.0, 70.0, 80.0]

# Failure category labels (priority order)
FA_FAILURE_CATEGORIES: list[str] = [
    "Optimizer_Failure",
    "Boundary_m",
    "Boundary_omega",
    "True_Positive",
    "True_Negative",
    "False_Positive",
    "False_Negative",
    "Exogenous_Shock",
    "Trend_Continuation",
    "Too_Early",
    "Uncategorized",
]

# Phase 4 plot colours
COLOR_FA_LBFGSB:  str = "#2980b9"
COLOR_FA_DE:      str = "#27ae60"
COLOR_FA_DA:      str = "#e67e22"
COLOR_FA_BH:      str = "#8e44ad"
COLOR_FA_NIFTY:   str = "#1f4e79"
COLOR_FA_SENSEX:  str = "#c0392b"

# ---------------------------------------------------------------------------
# Phase 5 — Meta-Model: When Should LPPLS Signals Be Trusted?
# ---------------------------------------------------------------------------
META_MODEL_DIR:   Path = RESULTS_DIR / "meta_model"
META_MODEL_DIR.mkdir(parents=True, exist_ok=True)

META_DATASET_CSV:       Path = META_MODEL_DIR / "meta_dataset.csv"
META_COMPARISON_CSV:    Path = META_MODEL_DIR / "model_comparison.csv"
META_IMPORTANCE_CSV:    Path = META_MODEL_DIR / "feature_importance.csv"
META_REPORT_PDF:        Path = META_MODEL_DIR / "meta_model_report.pdf"

# Target definition
# Target = 1  iff  Bubble_Score >= META_SIGNAL_THRESHOLD
#               AND max_dd_{META_CORRECTION_HORIZON}d <= META_CORRECTION_THRESHOLD
META_SIGNAL_THRESHOLD:       float = 40.0   # score cutoff for "signal active"
META_CORRECTION_THRESHOLD:   float = -0.07  # max drawdown threshold (-7%)
META_CORRECTION_HORIZON:     int   = 30     # trading days forward

# Walk-forward cross-validation
META_N_FOLDS:    int = 5      # TimeSeriesSplit splits
META_MIN_TRAIN:  int = 400    # minimum training rows before first fold

# Market context windows
META_VOL_WINDOW:  int = 20
META_ATR_WINDOW:  int = 14
META_MOM_SHORT:   int = 20
META_MOM_LONG:    int = 60

# India VIX ticker
META_VIX_TICKER:  str = "^INDIAVIX"
META_VIX_PERIOD:  str = "10y"

# Model random seed
META_RANDOM_SEED: int = 42

# Regime encoding (Normal→0 ... Critical Bubble→4)
META_REGIME_MAP: dict[str, int] = {
    "Normal": 0, "Watch": 1, "Elevated": 2, "High Risk": 3, "Critical Bubble": 4,
}
META_CONFIDENCE_MAP: dict[str, int] = {
    "Very Low": 0, "Low": 1, "Medium": 2, "High": 3, "Very High": 4,
}

# Phase 5 plot colours
COLOR_META_LR:   str = "#2980b9"
COLOR_META_RF:   str = "#27ae60"
COLOR_META_XGB:  str = "#e67e22"
COLOR_META_LGB:  str = "#8e44ad"
COLOR_META_POS:  str = "#c0392b"
COLOR_META_NEG:  str = "#95a5a6"

# ===========================================================================
# Phase 6 — Robust LPPLS Fitting Framework
# ===========================================================================

ROBUST_DIR: Path = RESULTS_DIR / "robust_lppls"
ROBUST_DIR.mkdir(parents=True, exist_ok=True)

ROBUST_RESULTS_CSV:    Path = ROBUST_DIR / "robust_lppls_results.csv"
ROBUST_COMPARISON_CSV: Path = ROBUST_DIR / "optimizer_comparison.csv"
ROBUST_BOOTSTRAP_CSV:  Path = ROBUST_DIR / "bootstrap_statistics.csv"
ROBUST_PARAM_CONF_CSV: Path = ROBUST_DIR / "parameter_confidence.csv"
ROBUST_REPORT_PDF:     Path = ROBUST_DIR / "robust_fit_report.pdf"

# Step 1 — boundary detection tolerances
ROBUST_BOUNDARY_TOL_M:     float = 0.03   # |m - bound| < tol → boundary hit
ROBUST_BOUNDARY_TOL_OMEGA: float = 0.30   # |ω - bound| < tol → boundary hit
ROBUST_BOUNDARY_TOL_TC:    float = 2.0    # |tc - bound| < tol (ordinal days) → boundary hit

# Step 2 — multi-stage optimizer settings
ROBUST_DE_MAXITER:      int   = 300
ROBUST_DE_POPSIZE:      int   = 15
ROBUST_DE_MUTATION:     tuple = (0.5, 1.0)
ROBUST_DE_RECOMBINATION: float = 0.7
ROBUST_DE_SEED:         int   = 42
ROBUST_LBFGSB_MAXITER:  int   = 1000
ROBUST_LBFGSB_FTOL:     float = 1e-14
ROBUST_LBFGSB_GTOL:     float = 1e-9
ROBUST_TRUST_MAXITER:   int   = 300
ROBUST_TRUST_GTOL:      float = 1e-9
ROBUST_N_COMPARE_WINDOWS: int = 200  # number of rolling windows to run comparison on

# Step 3 — adaptive bounds
ROBUST_ADAPTIVE_M_FLOOR:       float = 0.05   # absolute minimum m lower bound
ROBUST_ADAPTIVE_M_CEIL:        float = 0.99   # absolute maximum m upper bound
ROBUST_ADAPTIVE_OMEGA_FLOOR:   float = 4.0    # absolute minimum omega lower bound
ROBUST_ADAPTIVE_OMEGA_CEIL:    float = 18.0   # absolute maximum omega upper bound
ROBUST_ADAPTIVE_TC_MARGIN_LOW:  int  = 5      # minimum tc offset above t_max
ROBUST_ADAPTIVE_TC_MARGIN_HIGH: int  = 120    # maximum tc offset above t_max

# Step 4 — multi-resolution search
ROBUST_MR_COARSE_TC:    int = 4   # grid points along tc axis (coarse)
ROBUST_MR_COARSE_M:     int = 4   # grid points along m axis (coarse)
ROBUST_MR_COARSE_OMEGA: int = 4   # grid points along omega axis (coarse)
ROBUST_MR_TOP_K:        int = 5   # top-K coarse candidates to pass to fine stage

# Step 5 — neighbourhood consistency thresholds
ROBUST_NEIGH_M_JUMP:     float = 0.15    # |Δm| > threshold → abrupt change
ROBUST_NEIGH_OMEGA_JUMP: float = 2.0     # |Δω| > threshold → abrupt change
ROBUST_NEIGH_TC_JUMP:    float = 30.0    # |Δtc_days| > threshold → abrupt change

# Step 6 — bootstrap study
ROBUST_BOOTSTRAP_N_WINDOWS: int = 50     # randomly selected windows to bootstrap
ROBUST_BOOTSTRAP_N_REPS:    int = 100    # bootstrap replications per window
ROBUST_BOOTSTRAP_SEED:      int = 42
ROBUST_BOOTSTRAP_CI:        float = 0.95 # confidence interval level

# Step 7 — parameter confidence (numerical Hessian)
ROBUST_HESSIAN_EPS: float = 1e-4         # finite-difference step for Hessian

# Step 8 — robust fit score component weights (must sum to 1.0)
ROBUST_SCORE_W_BOUNDARY:   float = 0.25
ROBUST_SCORE_W_STABILITY:  float = 0.20
ROBUST_SCORE_W_BOOTSTRAP:  float = 0.20
ROBUST_SCORE_W_RESIDUAL:   float = 0.20
ROBUST_SCORE_W_OPTIMIZER:  float = 0.15

# Phase 6 plot colours
COLOR_ROBUST_OLD:   str = "#e74c3c"
COLOR_ROBUST_NEW:   str = "#2ecc71"
COLOR_ROBUST_BOUND: str = "#e67e22"
COLOR_ROBUST_VALID: str = "#2980b9"

# ===========================================================================
# Phase 7 — Probabilistic Ensemble LPPLS
# ===========================================================================

ENSEMBLE_DIR: Path = RESULTS_DIR / "ensemble_lppls"
ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)

ENSEMBLE_LPPLS_CSV:       Path = ENSEMBLE_DIR / "ensemble_lppls.csv"
ENSEMBLE_POSTERIOR_CSV:   Path = ENSEMBLE_DIR / "posterior_parameters.csv"
ENSEMBLE_CRASH_CSV:       Path = ENSEMBLE_DIR / "crash_date_distribution.csv"
ENSEMBLE_UNCERTAINTY_CSV: Path = ENSEMBLE_DIR / "uncertainty_scores.csv"
ENSEMBLE_REPORT_PDF:      Path = ENSEMBLE_DIR / "ensemble_report.pdf"

# Step 1 — large multi-start
ENSEMBLE_N_STARTS:   int   = 500          # LHS starting points
ENSEMBLE_SEED:       int   = 42

# Step 2 — solution filtering
ENSEMBLE_MIN_R2:              float = 0.50   # discard R² < threshold
ENSEMBLE_MAX_SSE_QUANTILE:    float = 0.75   # keep bottom 75% by SSE
ENSEMBLE_BOUNDARY_TOL_M:      float = 0.03   # m within tol of bound → discard
ENSEMBLE_BOUNDARY_TOL_OMEGA:  float = 0.30   # omega within tol of bound → discard
ENSEMBLE_DEDUP_TOL_TC:        float = 1.0    # ordinal units — deduplicate
ENSEMBLE_DEDUP_TOL_M:         float = 0.01
ENSEMBLE_DEDUP_TOL_OMEGA:     float = 0.30

# Step 3 — clustering
ENSEMBLE_CLUSTER_METHOD:      str   = "dbscan"   # "dbscan" | "kmeans" | "hierarchical"
ENSEMBLE_DBSCAN_EPS:          float = 0.20        # in normalised [0,1]^3 space
ENSEMBLE_DBSCAN_MIN_SAMPLES:  int   = 3
ENSEMBLE_KMEANS_K:            int   = 3
ENSEMBLE_HIER_K:              int   = 3

# Step 7 — uncertainty score weights (must sum to 1)
ENSEMBLE_W_ENTROPY:    float = 0.25
ENSEMBLE_W_SPREAD:     float = 0.25
ENSEMBLE_W_CLUSTER:    float = 0.25
ENSEMBLE_W_RESIDUAL:   float = 0.25

# Step 8 — consensus (Boltzmann weighting)
ENSEMBLE_TEMPERATURE:  float = 1.0   # exp(-SSE / T); lower T = sharper weighting

# Rolling ensemble study
ENSEMBLE_ROLLING_N_WINDOWS: int = 50   # windows for rolling uncertainty study

# Phase 7 plot colours
COLOR_ENS_POSTERIOR: str = "#2980b9"
COLOR_ENS_CONSENSUS: str = "#e74c3c"
COLOR_ENS_BAND:      str = "#aed6f1"
COLOR_ENS_CLUSTER:   list = ["#e74c3c","#2ecc71","#3498db","#f39c12","#9b59b6","#1abc9c","#e67e22"]

# ── Phase 8 — Ensemble Quality & Posterior Richness ──────────────────────────
# Deduplication: much tighter than Phase 7 defaults so near-identical
# convergence points within the same basin are kept as distinct samples
ENSEMBLE_DEDUP_TOL_TC:    float = 0.50   # ordinal days  (was 1.0)
ENSEMBLE_DEDUP_TOL_M:     float = 0.005  # dimensionless (was 0.01)
ENSEMBLE_DEDUP_TOL_OMEGA: float = 0.10   # rad           (was 0.30)
ENSEMBLE_DEDUP_ALPHA:     float = 0.05   # fraction of posterior std for adaptive tolerances

# Profile likelihood scan over (tc, m, omega) grid
ENSEMBLE_PROFILE_N_TC:         int   = 40
ENSEMBLE_PROFILE_N_M:          int   = 30
ENSEMBLE_PROFILE_N_OMEGA:      int   = 30
ENSEMBLE_PROFILE_SSE_QUANTILE: float = 0.20   # keep bottom 20% SSE from grid
ENSEMBLE_PROFILE_N_WORKERS:    int   = 4

# MCMC posterior sampling (Metropolis-Hastings around best optima)
ENSEMBLE_MCMC_N_SAMPLES:   int   = 3000
ENSEMBLE_MCMC_N_CHAINS:    int   = 4
ENSEMBLE_MCMC_BURN_IN:     int   = 500
ENSEMBLE_MCMC_SEED:        int   = 42
ENSEMBLE_MCMC_PROPOSAL_TC: float = 2.0   # proposal std for tc
ENSEMBLE_MCMC_PROPOSAL_M:  float = 0.02  # proposal std for m
ENSEMBLE_MCMC_PROPOSAL_OM: float = 0.3   # proposal std for omega

# Bootstrap
ENSEMBLE_BOOTSTRAP_N:    int = 1000
ENSEMBLE_BOOTSTRAP_SEED: int = 42

# Quality scoring weights (must sum to 1.0)
ENSEMBLE_QS_W_RESID:   float = 0.35   # R² / residual quality
ENSEMBLE_QS_W_PHYSICS: float = 0.30   # LPPLS physics constraints
ENSEMBLE_QS_W_BOUND:   float = 0.20   # boundary distance
ENSEMBLE_QS_W_OPT:     float = 0.15   # optimizer convergence flag

# Posterior diagnostics
ENSEMBLE_ESS_MIN: float = 10.0        # minimum acceptable effective sample size

# ===========================================================================
# Phase 8.5 — Multi-Timeframe Consensus LPPLS
# ===========================================================================

MTF_DIR: Path = RESULTS_DIR / "multi_timeframe"
MTF_DIR.mkdir(parents=True, exist_ok=True)

MTF_REPORT_PDF:            Path = MTF_DIR / "Phase8_Research_Report.pdf"
MTF_RESULTS_CSV:           Path = MTF_DIR / "multi_timeframe_results.csv"
MTF_CONSENSUS_CSV:         Path = MTF_DIR / "consensus_prediction.csv"
MTF_VALIDATION_CSV:        Path = MTF_DIR / "validation_report.csv"
MTF_ENTROPY_CSV:           Path = MTF_DIR / "entropy_analysis.csv"
MTF_CONFIDENCE_CAL_CSV:    Path = MTF_DIR / "confidence_calibration.csv"
MTF_VARIANCE_DECOMP_CSV:   Path = MTF_DIR / "variance_decomposition.csv"
MTF_CLUSTER_DIAG_CSV:      Path = MTF_DIR / "cluster_diagnostics.csv"
MTF_PARAM_DEP_CSV:         Path = MTF_DIR / "parameter_dependency.csv"
MTF_DASHBOARD_CSV:         Path = MTF_DIR / "dashboard_summary.csv"

# Window sizes for multi-timeframe analysis (trading days)
MTF_WINDOW_SIZES:  list[int] = [60, 90, 120, 150, 200, 250, 300]

# Fast mode: smaller profile scan and fewer starts (for development)
MTF_FAST_N_STARTS:    int = 50
MTF_FAST_PROFILE_TC:  int = 20
MTF_FAST_PROFILE_M:   int = 15
MTF_FAST_PROFILE_OM:  int = 15

# Bubble probability horizon (trading days)
MTF_BUBBLE_HORIZON_SHORT:  int = 63   # ~3 months
MTF_BUBBLE_HORIZON_MEDIUM: int = 126  # ~6 months
MTF_BUBBLE_HORIZON_LONG:   int = 252  # ~12 months

# Consensus weighting temperature
MTF_CONSENSUS_TEMPERATURE: float = 1.0

# Out-of-sample validation
MTF_OOS_N_WINDOWS:          int   = 150   # most-recent windows to evaluate
MTF_OOS_CRASH_THRESHOLD:    float = -0.05  # -5% max drawdown = "crash"
MTF_OOS_HORIZONS:     list[int]   = [21, 42, 63]  # 1m / 2m / 3m ahead

# Dashboard traffic-light thresholds (bubble probability %)
MTF_LIGHT_GREEN:  float = 40.0
MTF_LIGHT_YELLOW: float = 60.0
MTF_LIGHT_ORANGE: float = 75.0
# >= MTF_LIGHT_ORANGE → Red

# ===========================================================================
# Phase 9 — Adaptive Timeframe Selection Engine
# ===========================================================================

ADAPTIVE_DIR: Path = RESULTS_DIR / "adaptive_engine"
ADAPTIVE_DIR.mkdir(parents=True, exist_ok=True)

ADAPTIVE_WEIGHTS_CSV:        Path = ADAPTIVE_DIR / "adaptive_weights.csv"
ADAPTIVE_REGIME_PERF_CSV:    Path = ADAPTIVE_DIR / "regime_performance.csv"
ADAPTIVE_TF_ACCURACY_CSV:    Path = ADAPTIVE_DIR / "timeframe_accuracy.csv"
ADAPTIVE_CONSENSUS_CSV:      Path = ADAPTIVE_DIR / "adaptive_consensus.csv"
ADAPTIVE_REPORT_PDF:         Path = ADAPTIVE_DIR / "Phase9_Adaptive_Timeframe_Report.pdf"
ADAPTIVE_SIGNALS_CSV:        Path = ADAPTIVE_DIR / "historical_signals.csv"
ADAPTIVE_WALKFORWARD_CSV:    Path = ADAPTIVE_DIR / "walkforward_comparison.csv"

# Regime classification parameters
REGIME_VOL_HIGH_RATIO:   float = 1.50   # vol_20d / vol_baseline > this → High Volatility
REGIME_VOL_LOW_RATIO:    float = 0.50   # vol_20d / vol_baseline < this → Low Volatility
REGIME_PANIC_5D_RET:     float = -0.07  # 5d return < this → Panic
REGIME_PANIC_VOL_RATIO:  float = 1.80   # and vol_ratio > this
REGIME_RECOVERY_MIN_DD:  float = -0.12  # prior 20d low < this AND recovering
REGIME_BULL_MA_SPREAD:   float = 0.002  # MA20/MA50 ratio - 1 > this for Bull
REGIME_BEAR_MA_SPREAD:   float = -0.002 # MA20/MA50 ratio - 1 < this for Bear
REGIME_MOMENTUM_RET_20D: float = 0.05   # 20d return > this → Momentum
REGIME_TREND_SLOPE_THRESH: float = 0.001# abs(slope) > this → Trending (not Bull/Bear)
REGIME_SIDEWAYS_WIDTH:   float = 0.03   # price within 3% of 50d MA → Sideways

# Historical signal proxy parameters (Steps 1–3)
ADAPTIVE_CHAR_HORIZON_FRAC: float = 0.35  # char_horizon = ws * this
ADAPTIVE_SIGMA_FRAC:        float = 0.60  # sigma = char_horizon * this
ADAPTIVE_R2_FLOOR:          float = 0.30  # R² < this → no signal
ADAPTIVE_SAMPLE_EVERY_N:    int   = 5     # use every Nth row of historical data

# Crash label definition
ADAPTIVE_CRASH_THRESHOLD:   float = -0.05  # max_dd_30d < this → crash=1
ADAPTIVE_SIGNAL_THRESHOLD:  float = 0.35   # bubble_prob > this → predicted crash

# Walk-forward split
ADAPTIVE_TRAIN_FRAC:        float = 0.65   # first 65% for training adaptive weights
ADAPTIVE_MIN_TRAIN_ROWS:    int   = 200    # minimum rows per regime for training

# Timeframe window sizes (must match MTF)
ADAPTIVE_WINDOW_SIZES: list[int] = [60, 90, 120, 150, 200, 250, 300]

# Phase 9 colours
COLOR_ADAPTIVE_POSITIVE: str = "#2ecc71"
COLOR_ADAPTIVE_NEGATIVE: str = "#e74c3c"
COLOR_ADAPTIVE_NEUTRAL:  str = "#f39c12"

REGIME_COLOR_MAP: dict[str, str] = {
    "Bull":            "#27ae60",
    "Bear":            "#e74c3c",
    "High_Volatility": "#e67e22",
    "Low_Volatility":  "#2980b9",
    "Trending":        "#9b59b6",
    "Mean_Reverting":  "#1abc9c",
    "Sideways":        "#95a5a6",
    "Momentum":        "#f1c40f",
    "Panic":           "#8e44ad",
    "Recovery":        "#3498db",
}

# >= MTF_LIGHT_ORANGE → Red

# Phase 8.5 colours
COLOR_MTF_60:   str = "#1a5276"
COLOR_MTF_90:   str = "#1e8449"
COLOR_MTF_120:  str = "#7d3c98"
COLOR_MTF_150:  str = "#d35400"
COLOR_MTF_200:  str = "#c0392b"
COLOR_MTF_250:  str = "#2980b9"
COLOR_MTF_300:  str = "#27ae60"
MTF_COLORS: dict[int, str] = {
    60: "#1a5276", 90: "#1e8449", 120: "#7d3c98", 150: "#d35400",
    200: "#c0392b", 250: "#2980b9", 300: "#27ae60",
}
