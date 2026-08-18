# LPPLS Bubble Detection — Indian Stock Market

A modular, institutional-quality research pipeline for detecting financial
bubbles in the NIFTY 50 index using the
**Log-Periodic Power Law Singularity (LPPLS)** model.

---

## Project Objective

Financial bubbles are characterised by super-exponential price growth
coupled with log-periodic oscillations that accelerate toward a critical
time.  The LPPLS model (Johansen, Ledoit & Sornette, 2000) formalises
this behaviour and allows researchers to estimate:

- The critical time `t_c` (most probable crash date)
- The power-law exponent `m`
- The log-frequency `ω` of oscillations
- Confidence bounds via a multi-window ensemble approach

This repository implements the project **phase by phase**:

| Phase | Status | Description |
|-------|--------|-------------|
| **1A** | ✅ Complete | Data pipeline (this code) |
| 1B | Planned | LPPLS mathematical model + fitting |
| 1C | Planned | Multi-window ensemble & confidence indicators |
| 2  | Planned | Backtesting framework |
| 3  | Planned | Live signal generation |

---

## Folder Structure

```
project/
├── main.py             # Pipeline entry point — runs all steps in order
├── config.py           # All tunable constants (ticker, windows, colours …)
├── data_loader.py      # Step 1 — Downloads OHLCV data via yfinance
├── preprocessing.py    # Steps 2–4, 6–8 — Cleaning, features, windows, export
├── visualization.py    # Step 5 — Six diagnostic matplotlib charts
├── utils.py            # Shared helpers (logging, pretty-print, assertions)
├── requirements.txt    # Pinned dependencies
├── README.md           # This file
└── data/
    └── cleaned_nifty.csv   # Generated on first run
```

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `pandas` | DataFrame manipulation, time-series handling |
| `numpy` | Vectorised maths (log, sqrt, rolling ops) |
| `matplotlib` | Publication-quality charting |
| `scipy` | Numerical optimisation (used in Phase 1B) |
| `yfinance` | Yahoo Finance data download |

Install all dependencies with:

```bash
pip install -r requirements.txt
```

> Requires **Python 3.12+**

---

## How to Run

```bash
# 1. Clone / download the project
cd project/

# 2. (Recommended) create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the pipeline
python main.py
```

The pipeline will:

1. Download ~10 years of daily NIFTY 50 data from Yahoo Finance
2. Clean and validate the data
3. Engineer 7 additional features
4. Print exploratory statistics to the terminal
5. Display 6 diagnostic charts (windows open sequentially)
6. Generate and validate 100-day rolling windows
7. Export `data/cleaned_nifty.csv`

---

## Module Reference

### `main.py`
Orchestration script.  Calls each step in the correct order and handles
top-level error reporting.

### `config.py`
Single source of truth for all constants — ticker symbol, window sizes,
colours, moving-average periods, file paths.  Changing values here
propagates automatically to all other modules.

### `data_loader.py`
`download_market_data()` — fetches OHLCV bars from Yahoo Finance, flattens
any MultiIndex columns, normalises column names, and returns a raw DataFrame.

### `preprocessing.py`
| Function | Step | Purpose |
|----------|------|---------|
| `clean_data()` | 2 | Sort, deduplicate, drop NaN, validate, report |
| `engineer_features()` | 3 | Log price, returns, volatility, MAs |
| `print_statistics()` | 4 | Summary stats to stdout |
| `generate_rolling_windows()` | 6 | Overlapping window slices |
| `print_window_report()` | 7 | Diagnostic report on windows |
| `export_data()` | 8 | Persist CSV to `data/` |

### `visualization.py`
| Function | Plot |
|----------|------|
| `plot_close_price()` | 1 — Daily Close Price |
| `plot_log_close()` | 2 — Log Close Price |
| `plot_daily_returns()` | 3 — Daily Returns (pct_change) |
| `plot_log_returns()` | 4 — Log Returns |
| `plot_rolling_volatility()` | 5 — 20-Day Rolling Volatility |
| `plot_price_with_moving_averages()` | 6 — Close + 50/100/200 DMA |
| `plot_all()` | Convenience wrapper — calls all six |

### `utils.py`
Shared infrastructure: consistent logger factory, section-header printer,
two-column table printer, column-existence assertion, date-range helper.

---

## Configuration

Edit `config.py` to customise behaviour without touching any other file:

```python
TICKER = "^NSEI"          # Change to any Yahoo Finance symbol
PERIOD = "10y"            # Lookback period
DEFAULT_WINDOW_SIZE = 100 # Rolling window length for LPPLS
MA_SHORT  = 50            # Moving average periods
MA_MEDIUM = 100
MA_LONG   = 200
```

---

## Future Phases

### Phase 1B — LPPLS Mathematical Model
- Implement the LPPLS cost function from scratch (no external LPPLS libraries)
- Non-linear optimisation via `scipy.optimize`
- Per-window parameter estimation: `(tc, m, ω, A, B, C1, C2)`

### Phase 1C — Ensemble & Confidence Indicators
- Multi-scale window ensemble (varying window sizes)
- Filter conditions (Johansen-Sornette constraints)
- LPPLS confidence indicator time series

### Phase 2 — Backtesting Framework
- Historical bubble identification
- Entry/exit signal generation
- Performance metrics: Sharpe, drawdown, hit rate

### Phase 3 — Live Signal Generation
- Scheduled daily data refresh
- Real-time confidence indicator dashboard
- Alert system for elevated bubble probability

---

## References

- Johansen, A., Ledoit, O., & Sornette, D. (2000). *Crashes as Critical Points.*
  International Journal of Theoretical and Applied Finance, 3(2), 219–255.
- Sornette, D. (2003). *Why Stock Markets Crash.* Princeton University Press.
- Filimonov, V., & Sornette, D. (2013). *A Stable and Robust Calibration Scheme
  of the Log-Periodic Power Law Model.* Physica A, 392(17), 3698–3707.
