# Conformal Regime Calibration — Research Notes (Issue #126)

**Date**: 2026-12-06
**Context**: Issue #126 proposes an opt-in, engine-agnostic post-processing layer that turns per-bar regime posteriors into distribution-free **next-bar regime prediction sets**, calibrated online with **Adaptive Conformal Inference (ACI)**. The 2026-05 technology scan (`docs/research/technology-scan-2026-05.md`) evaluated conformal prediction and deferred it — "not rejected" — pending core engine work; that work is now shipped. This note grounds the design: it states the ACI update rule and its guarantees, compares multiclass score constructions for the 3-class case, specifies how a prediction set is built from a posterior row, decides the threshold-engine behavior, confirms the bias-free (online) contract, scans prior art, and closes with a recommendation that fits the existing `duration_forecast.py` opt-in pattern (ADR-0015) and the engine self-containment contract (ADR-0003).

**Scope**: Research and design only. No engine internals are touched, no new dependencies are introduced (numpy/scipy only), and the recommendation is a post-processing step on `ClassifyOutput` — exactly the shape of the duration-forecast layer.

---

## Search Coverage

Targeted literature and prior-art review across:

- Adaptive conformal inference: original algorithm, update rule, step-size guidance, finite-sample and long-run coverage.
- Multiclass conformal prediction from class probabilities: probability (threshold) scores vs cumulative-mass / generalized-inverse-quantile scores.
- Prediction-set construction and expected set size for small label spaces.
- Conformal scoring when the base classifier exposes no probabilities.
- Online / bias-free conformal sequencing and the walk-forward contract.
- Financial applications: regime-switching forecasting, VaR, macro forecast intervals, credit migration, trend/regime classification.

Primary sources were read via arXiv / NeurIPS / ICML / PMLR proceedings; exact theorems and equation numbers are cited inline below.

---

## 1. Adaptive Conformal Inference (ACI) — exact update rule

### 1.1 The update

Gibbs & Candès (2021, NeurIPS; arXiv:2106.00170) build a prediction set at each time `t` from a fitted score function `S_t` and a quantile function `Q̂_t` over a calibration buffer drawn from `{1, …, t−1}`:

```
Ĉ_t(α_t) = { y : S_t(X_t, y) ≤ Q̂_t(1 − α_t) }
err_t    = 1{ Y_t ∉ Ĉ_t(α_t) }
α_{t+1}  = α_t + γ (α − err_t)          # Eq. (2) in the paper
```

where `α` is the **target miscoverage rate** (coverage `1 − α`), `α_t` is the current, adapted miscoverage level, and `γ > 0` is the step size. The direction is deliberate:

- `err_t = 1` (the set missed) → `α` decreases → `1 − α_t` increases → the quantile threshold grows → **larger** set next bar.
- `err_t = 0` (the set covered) → `α` increases → threshold shrinks → **smaller** set next bar.

The paper initialises `α_1 = α`. In our pipeline the natural warm-up is the first walk-forward bar (`min_train`), so the ACI state starts once a non-trivial score history exists.

### 1.2 Choosing γ

The paper frames `γ` as an **adaptability vs stability** trade-off:

- Larger `γ` adapts faster to distribution shift but makes `α_t` (and therefore set size) oscillate between conservative and anti-conservative sets.
- Too small `γ` degenerates to non-adaptive conformal (`α_t ≈ α` constant).

Guidance from the paper:

- Their experiments use **`γ = 0.005`**, chosen for stable `α_t` trajectories that still track shifts.
- Theorem 4.2 bounds `E[(M_t(α_t) − α)²] ≤ (L(1+γ)/γ)·E[|α*_{t+1} − α*_t|] + (L/2)γ`, minimised by **`γ ∝ sqrt(|α*_{t+1} − α*_t|)`** — i.e. step size should grow with the size of the distribution shift. This is intuition, not a directly computable rule.

Follow-up work removes the `γ` choice entirely:

- **AgACI** — Zaffran et al. (2022, ICML; arXiv:2202.07282): run a grid of ACI experts with different `γ` and aggregate them online (Bernstein Online Aggregation). Parameter-free, same per-step quantile cost.
- **DtACI / SAOCP** — Bhatnagar et al. (2023, ICML; arXiv:2302.07869): casts ACI as online gradient descent on the pinball loss (`∇ℓ_t = α − err_t`), then minimises *strongly adaptive regret* over all sub-intervals. Near-optimal `Õ(D√k)` regret for every interval length; consistently better coverage/set size than fixed-γ ACI on time series and image classification.
- **Conformal PID** — Angelopoulos, Candès & Tibshirani (2023, NeurIPS; arXiv:2307.16895): proportional/integral/derivative control on the quantile; long-run coverage holds deterministically for any admissible integrator.

**Practical reading for hmm_test**: a fixed `γ` in `[0.005, 0.02]` is the right first implementation. `0.005` is the paper's stable default; daily regime drift justifies `0.01` as a slightly more responsive default. AgACI/DtACI are documented as future upgrades, not v1 requirements (both are numpy-only but add meaningful complexity).

### 1.3 Finite-sample and drift behavior

ACI's guarantees are for the **running average**, not each bar:

- **Lemma 4.1**: `α_t ∈ [−γ, 1+γ]` almost surely for all `t` — the recursion cannot run away.
- **Proposition 4.1** (distribution-free, any data sequence):

  ```
  | (1/T) Σ_{t=1..T} err_t − α | ≤ ( max{α_1, 1−α_1} + γ ) / (T γ)   a.s.
  ```

  so the long-run miscoverage converges to `α` almost surely, with an `O(1/(Tγ))` finite-sample gap.
- **Theorem 4.1**: a concentration bound (`2exp(−Tε²/8) + …`) under a mixing assumption on the shift process.
- **Theorem 4.2**: average squared deviation from target coverage is bounded by the magnitude of the shift (`E|Δα*|`) plus a `γ` volatility term (above).

Consequence for us: under drift, coverage is guaranteed **on average over the evaluation window**, not at every bar. Expect **local under-coverage right after a regime transition** while `α_t` catches up — DS3M-ACI notes exactly this "short delay before intervals adapt after sudden shifts." Report the empirical coverage over the whole window and inspect set-size behavior around transitions rather than expecting per-bar coverage.

---

## 2. Multiclass conformal prediction sets from class probabilities

### 2.1 Two score families

Given a per-bar posterior row `p_t = (p_t^bear, p_t_side, p_t_bull)` and a candidate label `y`:

| Family | Nonconformity score `S_t(y)` | Set rule | Canonical source |
|---|---|---|---|
| **Probability / threshold ("LAC")** | `1 − p_t(y)` | include `y` if `p_t(y) ≥ τ_t` | Sadinle, Lei & Wasserman (2019); Angelopoulos & Bates (2021) |
| **Cumulative mass ("APS") / generalized inverse quantile** | cumulative mass of classes at least as probable as `y` | include the top-`k` classes whose cumulative mass ≤ `q_t` | Romano, Sesia & Candès (2020) |

Both are valid conformal constructions — any score function yields marginal coverage (Vovk, Gammerman & Shafer 2005; Angelopoulos & Bates 2021, arXiv:2107.07511). The choice is about **efficiency and behaviour**, not validity.

### 2.2 The generalized inverse quantile (APS)

Romano, Sesia & Candès (2020, NeurIPS; arXiv:2006.02544) define the generalized inverse quantile score

```
E(x, y, u; π̂) = min { τ ∈ [0,1] : y ∈ S(x, u; π̂, τ) }
S(x, u; π̂, τ) = { y : Σ_{y' : π̂(y') > π̂(y)} π̂(y') + u·π̂(y) ≤ τ }
```

with `u ~ Uniform(0,1)` for randomised tie-breaking. Sort classes by descending probability, accumulate mass, and include classes while the cumulative mass stays below the calibrated `τ`. The score is uniformly distributed under a perfect `π̂`, which is why it adapts better to ambiguous rows: a confident row gets a singleton set, a flat row gets a larger set.

### 2.3 Which is simpler and better-behaved for 3 classes

**For a 3-class problem, the probability/threshold (LAC) score is simpler and better-behaved, and is the recommended default:**

- **Simpler**: one subtraction (`1 − p`) and one comparison against a single threshold. APS needs a sort, a cumulative sum, and (for exact coverage) a random tie-break.
- **Monotone / nested**: LAC sets are level sets of probability; growing the threshold only ever removes classes. This makes the ACI feedback loop stable and easy to reason about.
- **No empty-set pathology in practice**: LAC can emit an empty set when `max_y p_t(y) < τ_t`; the standard fix is to always include the argmax class, which only increases coverage. APS is non-empty by construction but pays for it with extra machinery.
- **Well-conditioned numerically**: no cumulative sums near 1, no tie-breaking randomness (important for reproducible backtests and JSON output).
- **Difference is small at K = 3**: APS's efficiency advantage (smaller sets on confident rows) is most pronounced for large label spaces; with three ordered regimes the expected-size gap is modest and does not justify the extra complexity in v1.

APS remains a defensible optional variant (`--conformal-score aps`) if conditional coverage near transitions turns out to matter; it is documented here so the design is not foreclosed.

### 2.4 Note on attribution

The issue brief attributes the generalized inverse quantile / multiclass method to **"Candès, Fan, Janson, Lv 2018."** That author set and year correspond to *"Panning for Gold: 'Model-X' Knockoffs for High Dimensional Controlled Variable Selection"* (JRSS-B 80(3):551–577, 2018) — a variable-selection / knockoffs paper, **not** multiclass conformal prediction. The correct primary references for multiclass conformal sets from class probabilities are:

- **Sadinle, Lei & Wasserman (2019)**, *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels*, JASA 114(525):223–234 (arXiv:1609.00451) — level-set / threshold classifiers, marginal and class-conditional coverage, empty-set handling.
- **Romano, Sesia & Candès (2020)**, *Classification with Valid and Adaptive Coverage*, NeurIPS (arXiv:2006.02544) — the generalized inverse quantile / APS construction.

This note uses the correct citations throughout.

---

## 3. Forming a prediction set from a posterior row

At bar `t`, ACI supplies a current miscoverage level `α_t`. The quantile `Q̂_{1−α_t}` is taken over the **past** nonconformity scores `{S_s}_{s<t}`, and the set is built from the current row `p_t`.

### 3.1 Threshold-on-score (LAC)

```
q_t   = Q̂_{1−α_t}( { 1 − p_s(y_s) }_{s<t} )
τ_t   = 1 − q_t
Ĉ_t   = { y : p_t(y) ≥ τ_t }        # optionally: ∪ { argmax_y p_t(y) } to forbid ∅
```

One threshold per bar, applied to all three classes. Set size is `#{y : p_t(y) ≥ τ_t} ∈ {0,1,2,3}`.

### 3.2 Cumulative-mass (APS)

```
sort p_t descending: p_(1) ≥ p_(2) ≥ p_(3)
cum_(k) = Σ_{j≤k} p_(j)
q_t     = Q̂_{1−α_t}( { cumulative-mass score at s }_{s<t} )
Ĉ_t     = { top-k classes : cum_(k) ≤ q_t }     # prefix of the sorted order
```

Always a top-`k` set; `k ∈ {1,2,3}`. Better conditional behaviour on ambiguous rows, at the cost of sorting and randomisation.

### 3.3 Expected set-size behavior

- **LAC**: `E|Ĉ_t| = Σ_y P(p_t(y) ≥ τ_t)`. At target coverage `1 − α`, a sharp classifier gives average size close to 1 (often 1.1–1.4 at 90%); ambiguous stretches push it to 2–3; empty sets are possible and fixed by the argmax union. Maximum size is 3.
- **APS**: expected size is the expected stopping index of the cumulative-mass walk; smaller than LAC when the classifier is confident, larger when the row is flat. Also bounded by 3.
- Because `K = 3`, both methods are cheap; the practical difference is stability and implementation simplicity, which favours LAC for v1.

For a 90% target on 3 classes, a healthy layer should report **mean set size in roughly 1.0–1.6** and empirical coverage near 0.90. Mean size pinned at 3 means the layer is uninformative; mean size at 1.0 with coverage far above 0.90 means the threshold is too conservative.

---

## 4. When the classifier has no probabilities (threshold engine)

`ThresholdEngine.run_classify` returns `posteriors=None` (`hmm_futures_analysis/regime/engines/threshold.py:26`), and `ClassifyOutput.posteriors` is `None` (`engine_protocol.py:30`). The layer must not fabricate posteriors. Two standard options:

### 4.1 Raw-margin score from the rolling-return statistic (recommended)

The threshold engine classifies on `m_t = Σ_{i=t−w+1}^{t} r_i` (`markov_chain.classify_regimes`, `markov_chain.py:5`), partitioning the real line into three intervals with the public `window` and `threshold` from `ThresholdConfig`:

```
I_bear = (−∞, −θ] ,  I_side = (−θ, θ) ,  I_bull = [θ, ∞)
```

> **Erratum (ADR-0029, issue #126)**: this inclusive-interval notation contradicts the strict comparisons in `classify_regimes` (`markov_chain.py`), which classify `m = ±θ` as **sideways**. The code is authoritative: `I_bear = (−∞, −θ)`, `I_side = [−θ, θ]`, `I_bull = (θ, ∞)`. See `docs/adr/0029-conformal-regime-calibration.md` and the equivalence test in `tests/unit/test_conformal.py` (pins score-derived classes ≡ `classify_regimes` on exact boundary hits).

Define a genuine nonconformity score for a candidate next-bar class `y`:

```
S_t(y) = distance( m_t , I_y )        # 0 if m_t lies inside I_y, else the gap to the interval
```

This is a **1-D conformal score on the engine's own decision statistic** — not a fake posterior. It is distribution-free, numpy-only (a few comparisons and subtractions), and yields **contiguous** sets (e.g. `{sideways, bull}` when `m_t` sits just below `+θ`), which is exactly the right semantics for an ordered trend classifier. The realized class is always at distance 0 when `m_t` is in its interval, so sets are non-empty and coverage is well defined.

The layer can compute `m_t` from the `returns` series that `pipeline.run()` already holds plus the **public** `ThresholdConfig.window` / `ThresholdConfig.threshold` fields. This is a re-derivation of the documented threshold rule outside the engine — it reads config, not engine internals, and does not modify `threshold.py` or `walk_forward.py`.

### 4.2 Documented no-op (fallback)

If the team prefers the conformal layer to be strictly posterior-driven with zero engine awareness, make `--conformal` a **documented no-op for the threshold engine**: emit `conformal: null`, print a one-line warning ("conformal calibration requires posteriors; threshold engine unsupported"), and never fabricate a probability vector. This is the safest fallback but leaves the threshold engine without coverage output.

### 4.3 Recommendation

Implement **4.1** (raw-margin distance score) as the threshold-engine behavior, because it gives the threshold engine a real, measurable conformal guarantee without touching engine code and satisfies the issue's "well-defined score from its rolling-return statistic" branch. Keep **4.2** documented as the explicit fallback if config-coupling is judged undesirable. Do **not** convert the rolling statistic into pseudo-probabilities.

---

## 5. Bias-freedom and the walk-forward contract

The requirement is: **the threshold used at bar `t` may use only errors up to `t − 1`.** This is precisely the standard online-conformal sequencing, not a special case:

- Gibbs & Candès (2021) build `Ĉ_t` from a calibration set `D_cal ⊆ {1, …, t−1}` and observe `err_t` only **after** the set is emitted; `α_{t+1}` then incorporates that error. The prediction at `t` cannot see `t`.
- Angelopoulos, Candès & Tibshirani (2023, arXiv:2307.16895) formalise the adversarial online setting where `C_t = {y : s_t(x_t, y) ≤ q_t}` and `q_t` is any function of `(x_i, y_i, q_i)` for `i ≤ t−1`; their long-run coverage theorem is deterministic and makes no exchangeability assumption.
- Bhatnagar et al. (2023, arXiv:2302.07869) define the true radius `S_t` from the **observed** label and update the radius only after observing `Y_t`; the set at `t` uses past scores `{S_τ}_{τ<t}`.

So the bias-free contract maps cleanly onto the repo's walk-forward rule ("at each bar `t`, only data up to `t−1` is used"; `CONTEXT.md`, *Walk-forward backtest*; `walk_forward._replay_regimes`, `walk_forward.py:135`):

```
At bar t:  p_t available (engine walk-forward, data ≤ t−1)
           q_t, τ_t from scores/errors of bars < t
           emit Ĉ_t  (predicts the next-bar regime)
At bar t+1: observe realized regime y_{t+1}
           err = 1{ y_{t+1} ∉ Ĉ_t }; α_{t+1} ← clip(α_t + γ(α − err), α_min, α_max)
```

No future bar, no future posterior row, and no future label enters the set at `t`. The unit-test for this is a one-line assertion: rebuilding the state with bars `≥ t` removed must reproduce `Ĉ_t` exactly (the issue's "calibration at t uses only data < t" test).

---

## 6. Prior art: conformal prediction in finance and regime classification

### 6.1 DS3M-ACI (arXiv:2512.03298)

*"Adaptive Regime-Switching Forecasts with Distribution-Free Uncertainty: Deep Switching State-Space Models Meet Conformal Prediction"* (v1 Dec 2025, updated Feb 2026). Couples Deep Switching State-Space Models (DS³M) with ACI and its aggregated variant **AgACI** (multiple `γ` experts), wrapped around sequence baselines (S4, MC-Dropout GRU, sparse GPs, change-point model).

- **What they calibrate**: **prediction intervals for a continuous one-step target**, using residual scores `s_t = |y_t − ŷ_t|` and `Ĉ_t = [ŷ_t ± Q̂_{1−α_t}]`. They do **not** build multiclass set-valued predictions of a regime label.
- **Coverage**: near-nominal at 90% — Lorenz 0.910, Unemployment 0.893, Sleep 0.904; DS³M+AgACI best-calibrated on the regime-heavy datasets.
- **Stated limitations**: marginal (not regime-conditional) coverage; symmetric residual bands are inefficient under skew/heteroskedastic noise; the calibration buffer lags sudden shifts; one-step only.
- **Relevance**: the closest financial "regime + ACI" work, and the source of the "short adaptation delay after a shift" caveat we should surface in our own output.

### 6.2 Newer work (2025–2026)

| Paper | Setting | What is calibrated | Reported coverage |
|---|---|---|---|
| **Taming Tail Risk: Regime-Weighted Conformal Calibration for Nonstationary VaR** (arXiv:2602.03903, 2026) | One-sided VaR on CRSP index + 16 portfolios | Additive safety buffer on a quantile forecaster; compares ACI, DtACI, Conformal PID, TWC, RWC | Basel 99% / 97.5% levels; stress-quintile exceedance improved by regime weighting |
| **Dynamic Regime-Aware Conformal Calibration for Economic Forecast Intervals** (arXiv:2608.17079, 2026) | 48 macro/financial series | Density-ratio + localisation + regime-similarity weighting with online `α` adjustment | Most reliable on the panel; never under-covers below 0.80 |
| **Regime-Gated Feedback Adaptive Conformal Prediction** (IJWER, 2026) | 20 simulated heavy-tailed SV paths | RG-ACI: volatility-normalised scores + single miscoverage state + volatility-ratio gate | 0.895 mean / 0.894 crisis at 0.90 target |
| **Uncertainty-Aware Financial Forecasting** (IEEE Access, 2026) | Multi-stock, LSTM/GRU backbones | ACI with volatility-adaptive nonconformity + temporal split | 95.2% at 95% target |
| **Conformal Risk Control for Distribution-Shift-Aware Credit Rating Migration** (JETIR, 2026) | HMM + LightGBM migration panel | Split-conformal + ACI on migration forecasts | 89.1% at 90%; 90.3% in COVID window |

### 6.3 What this means for hmm_test

The published financial literature is overwhelmingly about **interval / quantile regression and VaR** — continuous targets, symmetric or one-sided bands. **Set-valued classification of a discrete regime label with ACI appears to be novel for this project** and is a genuinely different object: the prediction set is a subset of `{bear, sideways, bull}`, not an interval on a real line. DS3M-ACI is the nearest neighbour but calibrates forecast intervals on a regime-switching model, not regime sets. This supports framing the feature as an original, low-risk addition rather than a re-implementation.

A second implication: the finance papers consistently report **marginal, not regime-conditional, coverage**, and a **lag after regime shifts**. Our output block should therefore report empirical coverage over the window **and** mean set size, and should document the transition-lag caveat rather than promising per-bar validity.

---

## Recommendation

### Score function — probability (LAC)

Use the **one-minus-probability score** `S_t(y) = 1 − p_t(y)` for HMM-family engines. It is the simplest valid multiclass score, monotone/nested, numerically stable, requires no sorting or randomisation, and is well-behaved at `K = 3`. ACI learns the probability threshold `τ_t` online, which absorbs posterior miscalibration. Document APS (`--conformal-score aps`) as an optional future variant; do not build it in v1.

### Prediction-set construction — threshold-on-score

At bar `t`, with ACI state `α_t`:

```
τ_t = 1 − Q̂_{1−α_t}( { 1 − p_s(y_s) }_{s<t} )
Ĉ_t = { y : p_t(y) ≥ τ_t }  ∪  { argmax_y p_t(y) }     # argmax union forbids ∅
```

The argmax union is a one-line safeguard that slightly over-covers (acceptable; ACI will shrink the set to compensate). Emit the set as regime names, the calibrated threshold `τ_t`, the current `α_t`, empirical coverage over the evaluation window, and mean set size.

### Threshold-engine handling — raw-margin distance score

For `posteriors is None`, compute `m_t = returns.rolling(window).sum()` from the pipeline's `returns` plus the **public** `ThresholdConfig.window` / `threshold`, and score `S_t(y) = distance(m_t, I_y)` with `I_bear = (−∞, −θ]`, `I_side = (−θ, θ)`, `I_bull = [θ, ∞)`. Sets are contiguous (e.g. `{sideways, bull}`) and non-empty. This reads config, not engine internals, and leaves `threshold.py` / `walk_forward.py` untouched. Fall back to a documented no-op + warning if config-coupling is rejected.

> **Erratum (ADR-0029)**: the interval notation here (`I_bear = (−∞, −θ]`, `I_bull = [θ, ∞)`) is inclusive, but `classify_regimes` uses strict comparisons (`m > θ` bull, `m < −θ` bear), so `m = ±θ` classifies as sideways. The implementation follows the code: `I_bear = (−∞, −θ)`, `I_side = [−θ, θ]`, `I_bull = (θ, ∞)`; ADR-0029 is authoritative on this point.

### ACI parameters and output block

- `α_1 = α`, with internal **miscoverage** `α = 1 − coverage`. Note the naming clash: the issue's CLI flag is `--conformal-alpha` carrying **target coverage** (default 0.9); internally we use `α_mis = 0.1`. Document this in the flag help and the ADR to avoid the classic inversion bug.
- `γ` default **0.01** (paper's stable choice is 0.005; daily regime drift favours 0.01). Expose `--conformal-gamma`. Mention AgACI/DtACI as future parameter-free upgrades.
- Clip `α_t` to `[0.001, 0.999]` (Lemma 4.1 gives `[−γ, 1+γ]`; clipping keeps the quantile level in range).
- Start the ACI state at `min_train` so the first sets rest on a real score buffer.
- Output block, mirroring `duration_forecast`:

  ```json
  "conformal": {
    "target_coverage": 0.9,
    "alpha_miscoverage": 0.1,
    "gamma": 0.01,
    "score": "one_minus_probability",
    "method": "aci_lac",
    "prediction_set": ["sideways", "bull"],
    "threshold": 0.42,
    "alpha_t": 0.093,
    "empirical_coverage": 0.912,
    "mean_set_size": 1.34,
    "n_calibration_bars": 252
  }
  ```

  Always present when enabled (null/absent when disabled), plus a terminal summary line.

### Placement — cross-check against the existing opt-in pattern

The recommendation deliberately copies `duration_forecast` (ADR-0015), which is the repo's proven post-processing seam:

- **New module** `hmm_futures_analysis/regime/conformal.py` with one pure public function, e.g.
  `conformal_regime_sets(regimes, posteriors, *, returns=None, engine_name=None, window=20, threshold=0.05, coverage=0.9, gamma=0.01) -> dict | None`. numpy/scipy only; no engine imports.
- **Pipeline call**: in `pipeline.run()` (`pipeline.py:290`), after `classify_out` is produced and alongside the duration block (`pipeline.py:432-439`), guarded by a new `conformal: bool = False` keyword. It consumes `classify_out.regimes`, `classify_out.posteriors`, `returns`, and the threshold config fields — exactly as `forecast_duration` consumes `classify_out.regimes` (`duration_forecast.py:250`).
- **Result assembly**: add `conformal: dict | None = None` to `PipelineResult` (`_result_assembly.py:55`) and thread a `conformal_result` kwarg through `_assemble_result` (`_result_assembly.py:144`), mirroring `duration_forecast_result`.
- **CLI**: add `--conformal`, `--conformal-alpha` (coverage, default 0.9), `--conformal-gamma` (default 0.01) next to `--duration-forecast` (`cli.py:287`), and pass `conformal=args.conformal` into `pipeline.run` (`cli.py:453`).
- **ADR**: record the design as **ADR-0029** (score choice, ACI vs split conformal, threshold-engine raw-margin score, post-processing placement). Update `CONTEXT.md` with a **Conformal prediction set** glossary entry. Update `USAGE.md`/`SKILL.md` and add matching assertions to `tests/unit/test_docs_currency.py` per repo convention. (These are the implementation follow-ups from the issue; this note does not make them, per the task's "no other files" constraint.)
- **Tests** (issue acceptance criteria): ACI update rule (`α_{t+1}` for `err_t ∈ {0,1}`), coverage on synthetic data, bias-freedom (rebuild with `≥ t` removed reproduces `Ĉ_t`), and JSON serialization.

This preserves **ADR-0003** (engine self-containment: the layer reads `ClassifyOutput` + public config, never engine internals) and **ADR-0015** (opt-in post-processing, off by default, zero new dependencies).

---

## Risks and open questions

1. **Target is the engine's own label, not external ground truth.** The project has no ground-truth regime series, so coverage measures whether the set contains the **engine's next-bar classification**, not the "true" market regime. Because regimes are persistent, one-step coverage is comparatively easy; the informative signals are **set size** and behaviour **around transitions**, not raw coverage alone. Document this plainly so the output is not over-read as accuracy.
2. **Posterior-to-label alignment.** `classify_regimes` returns length `len(returns)` (`markov_chain.py:5`), and HMM posteriors have their own alignment. The layer must shift the realized label by one bar and align `p_t`, `m_t`, and `y_{t+1}` on the same index convention as `walk_forward._replay_regimes`. Off-by-one alignment silently inflates coverage; the bias-freedom test must pin it.
3. **ACI is long-run, not per-bar.** Local under-coverage after a regime transition is expected (the `α_t` lag). Report window-level coverage and label the transition-lag caveat; do not claim conditional coverage.
4. **`γ` sensitivity.** Fixed `γ` trades adaptivity against set-size oscillation. Start at 0.01, document the 0.005–0.02 range, and treat AgACI/DtACI as the principled upgrade if oscillation appears.
5. **Empty sets (LAC).** Possible when `max_y p_t(y) < τ_t`; the argmax union fixes it at a small over-coverage cost. Keep the union and let ACI compensate.
6. **Threshold-engine coupling.** The raw-margin score re-derives `rolling(window).sum()` from public config. If the threshold rule changes, the re-derivation must change with it; add a unit test that asserts the re-derived `m_t` matches the engine's own regimes on a fixture. The no-op fallback avoids this coupling entirely.
7. **Naming inversion.** `--conformal-alpha` = target coverage (0.9) while ACI's `α` = miscoverage (0.1). Call this out in help text, the ADR, and the JSON (`target_coverage` and `alpha_miscoverage` as separate keys).
8. **Posterior over-confidence.** HMM posteriors can be near 0/1; LAC thresholds may sit near 0 and yield singleton sets almost always. That is acceptable (ACI still enforces marginal coverage), but mean set size near 1.0 with coverage ≫ 0.9 signals an over-conservative threshold worth inspecting.

---

## Key References

- **Gibbs, I. & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS 2021. arXiv:2106.00170. — Update rule Eq. (2); Lemma 4.1 (`α_t ∈ [−γ,1+γ]`); Proposition 4.1 (long-run coverage); Theorem 4.2 (shift-dependent bound, `γ ∝ sqrt|Δα*|`); `γ = 0.005` in experiments.
- **Sadinle, M., Lei, J. & Wasserman, L. (2019).** *Least Ambiguous Set-Valued Classifiers with Bounded Error Levels.* JASA 114(525):223–234. arXiv:1609.00451. — Level-set / threshold classifiers, marginal + class-conditional coverage, empty-set handling.
- **Romano, Y., Sesia, M. & Candès, E.J. (2020).** *Classification with Valid and Adaptive Coverage.* NeurIPS 2020. arXiv:2006.02544. — Generalized inverse quantile / APS cumulative-mass score.
- **Candès, E., Fan, Y., Janson, L. & Lv, J. (2018).** *Panning for Gold: 'Model-X' Knockoffs for High Dimensional Controlled Variable Selection.* JRSS-B 80(3):551–577. — **Not** multiclass conformal; cited here only to correct the brief's attribution.
- **Zaffran, M., Féron, O., Goude, Y., Josse, J. & Dieuleveut, A. (2022).** *Adaptive Conformal Predictions for Time Series.* ICML 2022, PMLR 162. arXiv:2202.07282. — AgACI expert aggregation over `γ`.
- **Bhatnagar, A., Wang, H., Xiong, C. & Bai, Y. (2023).** *Improved Online Conformal Prediction via Strongly Adaptive Online Learning.* ICML 2023, PMLR 202. arXiv:2302.07869. — ACI as OGD on pinball loss; DtACI/SAOCP; strongly adaptive regret.
- **Angelopoulos, A.N., Candès, E.J. & Tibshirani, R.J. (2023).** *Conformal PID Control for Time Series Prediction.* NeurIPS 2023. arXiv:2307.16895. — Deterministic long-run coverage; bias-free online sequencing.
- **Angelopoulos, A.N. & Bates, S. (2021).** *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification.* arXiv:2107.07511. — Score-function flexibility; practical guidance.
- **Vovk, V., Gammerman, A. & Shafer, G. (2005).** *Algorithmic Learning in a Random World.* Springer. — Foundational conformal prediction.
- **DS3M-ACI (2025/2026).** *Adaptive Regime-Switching Forecasts with Distribution-Free Uncertainty: Deep Switching State-Space Models Meet Conformal Prediction.* arXiv:2512.03298. — ACI/AgACI on regime-switching forecast intervals; coverage ≈ 0.89–0.91 at 90%.
- **Regime-Weighted Conformal Calibration for Nonstationary VaR (2026).** arXiv:2602.03903.
- **Dynamic Regime-Aware Conformal Calibration for Economic Forecast Intervals (2026).** arXiv:2608.17079.
- **Regime-Gated Feedback Adaptive Conformal Prediction for Financial Forecasting (2026).** *International Journal of World Economic Research.*
- **Uncertainty-Aware Financial Forecasting: Leveraging Conformal Prediction for Risk-Adjusted Models (2026).** *IEEE Access.* DOI:10.1109/access.2026.3702666.
- **Conformal Risk Control for Distribution-Shift-Aware Credit Rating Migration Forecasting (2026).** *JETIR* 13(5).
- **Repo precedent**: `hmm_futures_analysis/regime/duration_forecast.py` + `docs/adr/0015-regime-duration-forecasting.md` (opt-in post-processing pattern); `docs/adr/0003-engine-self-containment.md` (engine boundary); `docs/research/technology-scan-2026-05.md` (deferral of conformal prediction).

---

## Dependency Policy

The recommended design uses only packages already in `pyproject.toml`:

- **numpy**: ACI recursion, quantiles, score arrays, set construction.
- **scipy** (optional): only if a smoothed/continuous quantile is preferred; plain `numpy.quantile` / `np.partition` suffices.

No `mapie`, `nonconformist`, `crepes`, or any other conformal library is required or proposed. No PyTorch, JAX, or statsmodels. This preserves the project's lightweight dependency profile and the "no new dependencies" acceptance criterion.
