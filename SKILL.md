---
name: hmm-regime-detection
description: >
  Detect the current market regime (Bull/Bear/Sideways) for any asset using
  threshold-based classification or Hidden Markov Models. Five independent
  engines: threshold (fast, close-only), messina (HMM + 19 Messina features),
  hmm (HMM + ~50 generic features), robust_hmm (outlier-resistant), fshmm
  (feature saliency HMM). Each engine produces a self-contained
  output with bias-free walk-forward backtest and trade-level analytics.
  Use when the user wants regime detection, Markov transition analysis,
  walk-forward backtesting, or regime-based risk gating — on a ticker
  (via yfinance) or on CSV price data.
license: MIT License
compatibility: Python 3.9+, uv package manager (all runtime dependencies, including yfinance and lifelines, are declared in pyproject.toml)
metadata:
  version: "0.2.0"
  repository: https://github.com/egargale/hmm_test
---

# HMM Regime Detection Skill

Detect whether an asset is in a **Bull** (uptrend), **Bear** (downtrend), or **Sideways** (range-bound) regime. Five independent engines are available, each producing a complete, self-contained analysis with bias-free walk-forward backtest and trade-level analytics.

## Quick Invocation

```bash
SKILL_DIR="$SKILL_DIR"

# ── NORMAL RUNS ──────────────────────────────────────────────────────────
"$SKILL_DIR/scripts/run.sh" --ticker KO --json
"$SKILL_DIR/scripts/run.sh" --csv data.csv --json
"$SKILL_DIR/scripts/run.sh" --csv data.csv --json --engine messina

# ── BIC STATE SELECTION ──────────────────────────────────────────────────
"$SKILL_DIR/scripts/run.sh" --ticker SPY --json --engine hmm --n-states auto

# ── WHIPSAW FILTERS ─────────────────────────────────────────────────────
"$SKILL_DIR/scripts/run.sh" --ticker QQQ --json --engine hmm --dwell-bars 3 --hysteresis 0.1
```

> The `run.sh` wrapper (in `scripts/`) is self-bootstrapping — it creates a venv and installs
> dependencies on first run. No manual setup required.

## Engines

Five independent, self-contained engines. Pick one per invocation via `--engine`:

| Engine | `--engine` | Features | Model | Data required |
|--------|-----------|----------|-------|---------------|
| **Threshold** | `threshold` (default) | 1 (returns) | Rolling return vs. threshold | Close prices |
| **Messina** | `messina` | 19 (Wilder's) | GaussianHMM on expanding window | OHLCV |
| **HMM** | `hmm` | ~50 (SMA-based) | GaussianHMM on expanding window | OHLCV |
| **Robust HMM** | `robust_hmm` | ~50 (generic) | Robust GaussianHMM (Huber/MCD) on expanding window | OHLCV |
| **FSHMM** | `fshmm` | ~50 (generic) | Feature Saliency HMM on expanding window | OHLCV |

The Messina, HMM, robust_hmm, and fshmm engines require OHLCV data and automatically receive it when using `--ticker`. For CSV mode, the CSV must contain open/high/low/close/volume columns.

## Engine Suitability

| Engine | Best for | Pros | Cons |
|--------|----------|------|------|
| **Threshold** | Quick scans, close-only data, low latency | Fastest engine, no dependencies beyond numpy/pandas, stable labels | No posteriors (no hysteresis), no HMM dynamics, single-feature |
| **Messina** | Short-to-mid-term trends with OHLCV | Wilder's features capture classic TA patterns, lightweight (~19 features) | Fewer features than generic HMM; OHLCV required |
| **HMM** | Full-featured regime detection with ~50 generic features | Rich feature set (SMA, ROC, volatility, etc.), BIC auto-selection, PCA whitening | Slower than threshold; OHLCV required |
| **Robust HMM** | Outlier-prone data (crypto, volatile equities) | Huber/MCD estimation dampens extreme observations, same rich feature set | May over-smooth legitimate regime changes in very volatile data |
| **FSHMM** | Long histories with many features; best risk-adjusted returns | Learns which features matter per-dataset via saliency EM; automatic feature pruning | Slow (full EM per iteration), can converge to local optima; long data required |

## Arguments

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `--csv` | path | — | Path to CSV file with price data. |
| `--ticker` | str | — | yfinance ticker (e.g. `ES=F`, `SPY`, `BTC-USD`). |
| `--json` | flag | off | Output JSON to stdout. On error: `{"error": "..."}` + exit 1. |
| `--engine` | str | `threshold` | One of `threshold`, `messina`, `hmm`, `robust_hmm`, `fshmm`. |
| `--window` | int | 20 | Rolling window for regime classification. |
| `--threshold` | float | 0.05 | Return threshold for bull/bear classification. |
| `--min-train` | int | 252 | Minimum bars before walk-forward trading starts. |
| `--n-states` | int/`auto` | 3 | Number of HMM states. Pass `auto` for BIC-based selection (ignored by threshold engine). |
| `--dwell-bars` | int/`auto` | `auto` | Dwell-time filter: require N consecutive same-regime bars before switching position. `auto` (the default) resolves to the engine default: threshold 3, all HMM engines 0. Explicit 0 = disabled. |
| `--hysteresis` | float/`auto` | `auto` | Hysteresis filter: require posterior probability margin > D to switch regime. `auto` (the default) resolves to the engine default: 0.0 on every engine. Explicit 0.0 = disabled. No-op for threshold engine. |
| `--signal-sizing` | flag | off | Opt-in signal-sized positions: `clip(P(bull) − P(bear), −1, 1)` within the filtered direction. Requires an HMM engine; binary −1/0/+1 is the default. |
| `--signal-floor` | float | 0.0 | Signal-sizing floor in `[0, 1]`: flatten positions with `abs(position) < F`. Requires `--signal-sizing`. |
| `--duration-forecast` | flag | off | Enable regime duration forecasting via survival analysis (Weibull). |
| `--duration-model` | str | `weibull` | Duration model: `weibull` (default) or `cox` (Cox PH with volatility/spell-return covariates; `lifelines` is a base dependency). |
| `--conformal` | flag | off | Enable conformal regime calibration (ACI): distribution-free next-bar prediction sets with measured coverage. |
| `--conformal-alpha` | float | `0.9` | Target COVERAGE for `--conformal` prediction sets, in (0, 1). Note: ACI's internal alpha is the miscoverage rate `1 - coverage`; both appear in the JSON output (`target_coverage` / `alpha_miscoverage`). |
| `--conformal-gamma` | float | `0.01` | ACI adaptation step size γ, in (0, 1]. Larger adapts faster but oscillates; 0.005–0.02 is the recommended range. |
| `--robust-method` | str | `huber` | Robust estimator: `huber` (IRLS) or `mcd` (MinCovDet). Used by robust_hmm engine. |
| `--saliency-threshold` | float | 0.5 | Features with saliency below this threshold are pruned. Used by fshmm engine. |
| `--saliency-output` | path | — | Save fshmm saliency weights to CSV file (feature_index, saliency_weight, selected). Used by fshmm engine. |
| `--pca-variance` | float | engine default | PCA variance threshold for dimensionality reduction. E.g. `0.95` retains 95% variance. Per-engine dataclass defaults: messina `0.95`, robust_hmm `0.90`, hmm/fshmm off. Used by HMM engines. |
| `--transitions` | int | — | Show the N most recent regime transitions in terminal output (0 = all). JSON output always includes `regime_transitions`. |
| `--reverse-classify` | flag | off | Reverse the walk-forward classify direction (backward-expanding) so degeneration hits old bars instead of recent ones (ADR-0023). Adds `engine_info.reverse_classify`, `lookahead_bias_warning`, and `lookahead_bias_caveat` plus a terminal warning — the backtest then contains lookahead bias, so treat it as display-only, never for backtest-driven decisions. |
| `--cache-dir` | path | `~/.cache/hmm-regime/tickers/` | Directory for cached yfinance ticker CSVs. Files older than 24h are re-downloaded. `--refresh` forces a re-download; `--no-cache` bypasses the cache entirely. |
| `--eval-tickers`, `--eval-csv`, `--eval-statistical`, `--eval-engines` | str | — | Batch eval modes: run engines across tickers/CSVs, optionally filtered by engine; `--eval-statistical` prints the cross-engine agreement + buy-and-hold delta report (ADR-0027/0028). `--eval-cache-dir` saves downloads to CSV. See USAGE.md. |

## State Interpretation

| Regime | Index | Binary position | Signal-sized position |
|--------|-------|-----------------|-----------------------|
| **Bear** | 0 | Short (−1) | `clip(P(bull) − P(bear))` when negative |
| **Sideways** | 1 | Flat (0) | Always flat (0) |
| **Bull** | 2 | Long (+1) | `clip(P(bull) − P(bear))` when positive |

The threshold engine uses rolling return to classify: above `+threshold` = Bull, below `-threshold` = Bear, otherwise Sideways. HMM engines sort states by ascending mean return to determine the mapping. Binary mode is the default; `--signal-sizing` permits fractional positions.

## JSON Output Contract

```json
{
  "source": "ES=F",
  "engine": "fshmm",
  "dates": {"start": "2016-05-31", "end": "2026-05-29"},
  "current_regime": {"name": "bull", "index": 2},
  "signal": 0.82,
  "next_state_probabilities": {"bear": 0.02, "sideways": 0.16, "bull": 0.82},
  "transition_matrix": [[0.85, 0.10, 0.05], [0.03, 0.92, 0.05], [0.01, 0.07, 0.92]],
  "stationary_distribution": {"bear": 0.10, "sideways": 0.45, "bull": 0.45},
  "persistence_diagonal": {"bear": 0.85, "sideways": 0.92, "bull": 0.92},
  "regime_counts": {"bear": 200, "sideways": 1200, "bull": 1100},
  "walk_forward": {
    "sharpe": 0.65,
    "max_drawdown": -0.24,
    "n_trades": 20,
    "win_rate": 0.55,
    "profit_factor": 4.88,
    "total_return": 2.07,
    "sizing_mode": "binary"
  },
  "forecast": {
    "1_step":  {"bear": 0.02, "sideways": 0.16, "bull": 0.82}
  },
  "engine_info": {
    "method": "fshmm",
    "features": "generic",
    "n_states": 3,
    "warmup_bars": 252,
    "caveat": "HMM states sorted by mean return; labels may swap on re-fit",
    "feature_saliency": [0.85, 0.92, 0.32, 0.11, 0.88],
    "selected_features": ["log_ret", "rsi_14", "sma_50"]
  },
  "verdict": {
    "verdict": "bullish",
    "confidence": 0.82
  },
  "duration_forecast": {
    "current_regime": "bull",
    "days_in_regime": 45,
    "expected_remaining_days": 32.5,
    "hazard_rate": 0.0154,
    "survival_50pct": 60.0,
    "weibull_shape": 1.25,
    "weibull_scale": 80.0
  },
  "conformal": {
    "method": "aci_lac",
    "score": "one_minus_probability",
    "target_coverage": 0.9,
    "alpha_miscoverage": 0.1,
    "gamma": 0.01,
    "prediction_set": ["sideways", "bull"],
    "score_threshold": 0.58,
    "probability_threshold": 0.42,
    "alpha_t": 0.093,
    "empirical_coverage": 0.912,
    "mean_set_size": 1.34,
    "n_calibration_bars": 252
  },
  "regime_transitions": [
    {"date": "2026-03-15", "from_regime": "sideways", "to_regime": "bull", "bar_index": 2450},
    {"date": "2026-01-10", "from_regime": "bear", "to_regime": "sideways", "bar_index": 2398}
  ],
  "timing": {
    "total_wall_seconds": 12.4,
    "phases": {"precompute": 1.2, "walk_forward_classify": 8.1, "walk_forward_backtest": 2.3},
    "walk_forward_classify_stats": {"min": 0.001, "median": 0.012, "p99": 0.045, "n_calls": 2000}
  },
  "framework": "hmm_test v0.2.0",
  "disclaimer": "Regime detection is probabilistic. Past transitions do not guarantee future regimes. Not financial advice."
}
```

### Regime transitions fields

Always present in JSON output. Regime change events, newest first — serialization reverses the chronological event list (`--transitions N` in terminal mode also shows the N most recent):

| Field | Description |
|-------|-------------|
| `date` | ISO date of the transition bar |
| `from_regime` | Regime before the change (`bear`, `sideways`, `bull`) |
| `to_regime` | Regime after the change |
| `bar_index` | Zero-based bar index of the transition |

In terminal mode, use `--transitions N` to display the N most recent transitions (0 = all). Without the flag, transitions are only in JSON output.

### Walk-forward fields

All values are floats (may be `null` for insufficient data):

| Field | Description |
|-------|-------------|
| `sharpe` | Annualised Sharpe ratio (daily factor √252) |
| `max_drawdown` | Maximum drawdown from peak (negative, e.g. −0.15 = 15%) |
| `n_trades` | Number of completed trades (integer) |
| `win_rate` | Fraction of trades with positive P&L |
| `profit_factor` | Gross profit / gross loss |
| `total_return` | Total return over the trading period |

### Engine info fields

| Field | Description |
|-------|-------------|
| `method` | Engine name: `threshold`, `messina`, `hmm`, `robust_hmm`, or `fshmm` |
| `features` | Feature mode: `returns`, `messina`, or `generic` |
| `n_states` | Number of HMM states (3 by default, may differ with `--n-states auto`) |
| `warmup_bars` | Bars before walk-forward trading starts (`--min-train`). Present on HMM engines; omitted for `threshold`. |
| `robust_method` | Robust estimator: `huber` (IRLS) or `mcd` (MinCovDet). Used by robust_hmm engine |
| `feature_saliency` | Per-feature saliency weights (fshmm engine only) |
| `selected_features` | Feature names with saliency ≥ threshold (fshmm engine only) |
| `caveat` | Present on HMM engines: warns about label instability on re-fit |
| `reverse_classify` | `true` when `--reverse-classify` was used; paired with `lookahead_bias_warning` and `lookahead_bias_caveat` |

### Verdict fields

Always present in JSON output.

| Field | Description |
|-------|-------------|
| `verdict.verdict` | One of `bullish`, `bearish`, `neutral`, `transition_bull`, `transition_bear`. Continuation vs. transition is decided from the 1-step forecast; Sideways uses `abs(signal)` against a duration-aging dynamic threshold (see `_compute_verdict()`). |
| `verdict.confidence` | `abs(signal)` in `[0, 1]`. Higher = stronger conviction. |

### Conformal fields

Present only with `--conformal` / `conformal=True`; `null` when disabled. Coverage is measured against the engine's own next-bar label (not external ground truth) and holds in the long run, not per bar.

| Field | Description |
|-------|-------------|
| `method` | `aci_lac` (HMM engines) or `aci_threshold_margin` (threshold engine) |
| `score` | `one_minus_probability` (HMM) or `distance_to_interval` (threshold) |
| `target_coverage` | Requested coverage (`--conformal-alpha`, default 0.9) |
| `alpha_miscoverage` | ACI's internal miscoverage rate `1 - target_coverage` |
| `gamma` | ACI adaptation step size (`--conformal-gamma`, default 0.01) |
| `prediction_set` | Final next-bar set, e.g. `["sideways", "bull"]` |
| `score_threshold` | Calibrated score threshold `q` for the final set |
| `probability_threshold` | `1 - q` (HMM/LAC only; `null` for the threshold engine) |
| `alpha_t` | Final adapted miscoverage level |
| `empirical_coverage` | `1 - mean(err)` over the calibration window |
| `mean_set_size` | Mean set cardinality over the window (final set included) |
| `n_calibration_bars` | Number of evaluated next-bar pairs |

### Timing fields

Always present in JSON output (`profile=True` is the CLI default).

| Field | Description |
|-------|-------------|
| `timing.total_wall_seconds` | Total wall-clock seconds for the run. |
| `timing.phases` | Per-phase seconds. Keys depend on engine/path: `precompute`, `walk_forward_classify`, `walk_forward_backtest` (all engines), plus `bic_select_n_states` with `--n-states auto`. |
| `timing.walk_forward_classify_stats` | `min`/`median`/`p99` per-bar classify latency and `n_calls`. HMM engines only — absent for `threshold`. |
| `timing.bic_detail` | Per-candidate `{total_s, restarts}` inside BIC selection. Present only with `--n-states auto`. |

## Processing Pipeline

1. **Load data** — CSV via auto-detection of date/close columns, or yfinance ticker download. For HMM engines (messina, hmm, robust_hmm, fshmm), full OHLCV is loaded.
2. **Compute returns** — `pct_change().dropna()`.
3. **Classify regimes** — Engine-specific logic:
   - **threshold**: Rolling sum of returns over `--window` bars vs `--threshold`.
   - **HMM engines** (messina, hmm, robust_hmm, fshmm): Precompute features (19 Messina or ~50 generic), then classify each bar `t` with a GaussianHMM fitted on the feature slice `[:t]`. Refits are adaptive (every `default_refit_every` bars, engine-specific), and the last result is carried forward between refits. BIC selection and the degenerate-fit pre-check use only the initial training slice `[:min_train]`. PCA whitening applies when configured.
   - **robust_hmm**: Uses Huber IRLS or MinCovDet (via `--robust-method`) for outlier-resistant emission estimation during HMM fitting.
   - **fshmm**: Learns per-feature saliency weights during EM; features below `--saliency-threshold` are masked as irrelevant.
4. **Build transition matrix** — For HMM engines, the learned `model.transmat_` is aggregated from latent-state pairs into a fixed 3×3 regime-space matrix (rows renormalised; a regime with no mapped states gets a uniform 1/3 row). The threshold engine uses counts of classified regime transitions → row-normalised 3×3 matrix.
5. **Compute statistics** — Stationary distribution, persistence diagonal, directional signal.
6. **Walk-forward backtest** — No-lookahead: at each bar `t`, regime classification uses only data `[0:t)`. Binary positions (−1, 0, +1) via `{bear: short, sideways: flat, bull: long}` are the default. Optional **dwell-time** (`--dwell-bars`) and **hysteresis** (`--hysteresis`) filters gate direction changes (AND logic — both must agree to switch). Opt-in `--signal-sizing` keeps the filter-gated direction but scales magnitude by `clip(P(bull) − P(bear), −1, 1)`; `--signal-floor` flattens small positions. Daily P&L from lagged positions × returns.
7. **Forecast** — A single 1-step distribution: `forecast.1_step = e_current @ T`, where `e_current` is the one-hot vector of the current regime. It therefore equals `next_state_probabilities`. Longer forecast horizons were removed in ADR-0025.

## Signal Interpretation

```
signal = P(next_regime = Bull) - P(next_regime = Bear)
```

- **+1.0**: Strong bullish expectation → long conviction
- **0.0**: Neutral → flat
- **-1.0**: Strong bearish expectation → short conviction
- Intermediate values: fractional between 0.0 and extremes

## Composition Patterns

### Consuming the skill from another agent

```python
import subprocess, json

result = subprocess.run(
    ["./scripts/run.sh", "--csv", "data.csv", "--json", "--engine", "threshold"],
    capture_output=True, text=True
)

if result.returncode == 0:
    data = json.loads(result.stdout)
    regime = data["current_regime"]["name"]
    signal = data["signal"]
    sharpe = data["walk_forward"]["sharpe"]
    win_rate = data["walk_forward"]["win_rate"]
    # Use regime + signal for allocation decision
else:
    error = json.loads(result.stdout)["error"]
```

### Ticker scanning

```bash
for ticker in SPY QQQ IWM DIA; do
  ./scripts/run.sh --ticker $ticker --json --engine threshold
done
```

## Advanced Options

### BIC State Selection (`--n-states auto`)

When `--n-states auto` is passed, the HMM engine evaluates candidate state counts 2–6 using the Bayesian Information Criterion (BIC). For each candidate `k`, it fits a GaussianHMM with 3 restarts and selects the lowest-BIC count. Selection sees only the initial training features `[:min_train]`, so state-count decisions cannot use post-warmup bars. A short-data guard (`effective_max = min(max_states, max(2, n // 10))`) prevents degenerate fits on small datasets. PCA-compatible: BIC automatically uses PCA-reduced features when `pca_variance` is set.

### PCA Whitening (`--pca-variance`)

HMM engines accept a `pca_variance` parameter (float, e.g. `0.95`). When set, PCA whitening is applied inside `_fit_hmm_on_slice()` — after z-score, before HMM fit. The component count is determined by the variance threshold on the first refit and reused for subsequent refits to maintain dimensional consistency for `_match_states()`.

Per-engine dataclass defaults (ADR-0019): **messina `0.95`**, **robust_hmm `0.90`**, hmm and fshmm off (`None`). Pass `--pca-variance` to override any engine's default. The CLI cannot turn PCA off for an engine that defaults to it — use `pca_variance=None` from the Python API for that.

### Walk-Forward Whipsaw Filters

Two optional filters reduce excessive position switching in walk-forward backtests:

- **Dwell-time** (`--dwell-bars N`): Requires N consecutive bars of the same new regime before switching position. Default `auto` = engine default: threshold 3, all HMM engines 0 (ADR-0019). Explicit 0 = disabled.
- **Hysteresis** (`--hysteresis D`): Requires the posterior probability margin (new regime's probability minus current regime's probability) to exceed D before switching. Default `auto` = engine default: 0.0 on every engine (ADR-0019). Explicit 0.0 = disabled. No-op for the threshold engine (no posteriors).
- **Logic**: AND — both filters must agree to allow a switch.

### Duration Forecasting (`--duration-forecast`)

Adds a survival analysis post-processor that estimates **how long the current
regime is likely to last**. Fits a Weibull distribution to historical regime
spell lengths using scipy. The optional Cox PH model adds volatility/spell-return
covariates (`--duration-model cox`); `lifelines` is a base dependency, installed
with the package.

```bash
"$SKILL_DIR/scripts/run.sh" --ticker SPY --engine messina --duration-forecast --json
```

The `--duration-forecast` block in the output contains:

| Field | Description |
|-------|-------------|
| `current_regime` | Which regime (bear/sideways/bull) |
| `days_in_regime` | Bars spent in current regime so far |
| `expected_remaining_days` | Expected bars remaining (conditional on survival) |
| `hazard_rate` | Instantaneous risk of regime ending |
| `survival_50pct` | Median total spell length for this regime |
| `weibull_shape` | Shape parameter k (>1 = aging, <1 = infant mortality) |
| `weibull_scale` | Scale parameter λ |

Requires at least **3 completed spells** for the current regime. Output
fields are `null` when insufficient data exists.

### Conformal Calibration (`--conformal`)

Adds an Adaptive Conformal Inference (ACI) post-processor that turns per-bar
regime scores into **distribution-free next-bar regime prediction sets** with
measured empirical coverage. HMM engines score `1 - p_t(y)` per candidate
regime (`aci_lac`); the threshold engine scores the distance from its
rolling-return margin to the classification intervals
(`aci_threshold_margin`, contiguous sets). Calibration at bar t uses only
scores/errors from bars `< t` (bias-free walk-forward contract); the final set
targets the regime one bar beyond the data.

```bash
"$SKILL_DIR/scripts/run.sh" --ticker SPY --engine messina --conformal --json
"$SKILL_DIR/scripts/run.sh" --csv BTC.csv --engine threshold --conformal --json
```

Notes:

- `--conformal-alpha` is the target **coverage** (default 0.9); ACI's internal
  alpha is the miscoverage rate `1 - coverage`. The JSON block carries both
  (`target_coverage` and `alpha_miscoverage`).
- `--conformal-gamma` (default 0.01, range 0.005–0.02) trades adaptation speed
  against set-size oscillation.
- Coverage is measured against the **engine's own next-bar label**, not external
  ground truth, and is a **long-run** guarantee — expect local under-coverage
  right after a regime transition. The terminal section prints this caveat.
- The `conformal` block is `null` when disabled.

## Gotchas

1. **HMM label instability**: All HMM engines (messina, hmm, robust_hmm, fshmm) sort states by mean return. Labels may swap between re-fits on different data. Threshold engine labels are stable.
2. **HMM engines need OHLCV**: `--csv` with `--engine messina`, `--engine hmm`, `--engine robust_hmm`, or `--engine fshmm` requires open/high/low/close/volume columns. For close-only CSVs, use `--engine threshold`.
3. **Sharpe for intraday data**: The default `sqrt(252)` assumes daily bars. For intraday data, the Sharpe may be inflated.
4. **Insufficient data**: If `len(prices) < min_train + 1`, walk_forward returns `null` for all fields except `n_trades` (0).
5. **CSV format**: Auto-detects date and close columns. If detection fails, specify columns explicitly or reformat the CSV.
6. **yfinance dependency**: `yfinance` is a base dependency (as is `lifelines` for Cox duration forecasts), so `uv sync` installs it. `run.sh` (in `scripts/`) creates the venv and installs the project on first run; the removed `uv sync --extra yfinance` / `--extra survival` commands are no longer valid.
7. **signal = 0**: Can happen when bull and bear probabilities are equal. Common in sideways markets.
8. **Threshold sensitivity**: Small `--threshold` values produce frequent regime switches. Large values make the regime "sticky".
9. **Hysteresis + threshold engine**: `--hysteresis` has no effect with `--engine threshold` because the threshold engine does not produce posterior probabilities.
10. **Signal sizing + threshold engine**: `--signal-sizing` requires per-bar posteriors, so it errors with `--engine threshold` (exit 1; `{"error": "..."}` in `--json` mode). There is no binary fallback.
11. **BIC auto + PCA**: When both `--n-states auto` and PCA whitening are active, BIC evaluation uses PCA-reduced features automatically.
12. **FSHMM convergence**: The feature saliency EM algorithm may converge to local optima. If results look unstable, try adjusting `--saliency-threshold` or increasing data length. Plateau detection stops training after 3 flat iterations.
13. **Robust HMM over-robustness**: Huber/MCD estimation can over-smooth, potentially missing real regime changes that produce moderate outliers. Compare with standard `--engine hmm` when in doubt.

## Reference Index

| Topic | File |
|-------|------|
| HMM theory, EM algorithm, Viterbi, state ordering | [`references/hmm_theory.md`](references/hmm_theory.md) |
| Feature engineering (log-returns, ATR, ROC, volatility) | [`references/feature_engineering.md`](references/feature_engineering.md) |
| Walk-forward methodology, drawdown, position sizing | [`references/backtesting_detail.md`](references/backtesting_detail.md) |
| All parameters, tuning, recommended values by asset class | [`references/configuration.md`](references/configuration.md) |
| Common errors and fixes | [`references/troubleshooting.md`](references/troubleshooting.md) |

## Dependencies

Core declarations in `pyproject.toml`: `numpy`, `pandas`, `scikit-learn`, `scipy`, `hmmlearn`, `pydantic`, `pyyaml`, `ta`, `yfinance`, `lifelines`, `tqdm`.
Optional extras: `dask`, `daft`.

Dependencies are managed with `uv`; `scripts/run.sh` creates the venv and installs the project on first run.
