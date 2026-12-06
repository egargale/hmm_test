# Conformal regime calibration — ACI prediction sets for next-bar regime (issue #126)

The pipeline's only confidence output today is `verdict.confidence = abs(signal)` — an
uncalibrated heuristic. This ADR records the design of an opt-in post-processing layer
(`--conformal`, `conformal=True` on `pipeline.run()`) that calibrates regime
predictions with Adaptive Conformal Inference (ACI, Gibbs & Candès 2021): at each bar
`t` it emits a **prediction set** `Ĉ_t ⊆ {bear, sideways, bull}` for the next bar with a
distribution-free, measured long-run coverage guarantee. The 2026-05 technology scan
deferred conformal prediction pending core engine work; that work is now shipped, so
the feature is un-deferred. Research notes: `docs/research/conformal-regime-2026-12.md`.

## Context

- HMM-family engines expose per-bar posterior rows `p_t`; the threshold engine exposes
  only a rolling-return margin `m_t` (`posteriors=None`). The layer must work for both
  without touching engine internals ([[ADR-0003]]) and without fabricating posteriors.
- The walk-forward contract (CONTEXT.md, *Walk-forward backtest*) requires that
  everything used at bar `t` come from data `≤ t−1`. Calibration must be strictly
  bias-free.
- The feature must be opt-in, off by default, zero new dependencies, and mirror the
  proven `duration_forecast` post-processing seam ([[ADR-0015]]).

## Considered options

### A) No confidence calibration (status quo)

**Rejected**: `abs(signal)` has no coverage guarantee; nothing tells the user "when the
engine says Bull with this confidence, it is right X% of the time".

### B) Split conformal (offline calibration set)

**Rejected**: regimes are a persistent time series under distribution shift; an offline
calibration split wastes the walk-forward ordering and assumes exchangeability, which
shift breaks. ACI (online, adaptive) is the right tool for the walk-forward contract.

### C) Adaptive Conformal Inference with a probability (LAC) score (chosen)

`S_t(y) = 1 − p_t(y)`; `q_t = Q̂_{1−α_t}({S_s(y_{s+1})}_{s<t})` with the finite-sample
level correction `ceil((n_b+1)(1−α_t))/n_b` evaluated via `np.quantile(method="higher")`;
`Ĉ_t = {y : S_t(y) ≤ q_t} ∪ {argmin_y S_t(y)}` (argmin union forbids the empty set; for
LAC, argmin = argmax posterior); `α_{t+1} = clip(α_t + γ(α − err_t), 0.001, 0.999)`
with `err_t = 1{y_{t+1} ∉ Ĉ_t}` (Eq. (2) of Gibbs & Candès).

**Chosen because**: simplest valid multiclass score for K=3; monotone/nested level
sets make the ACI feedback loop stable; no sorting, no randomised tie-breaking
(reproducible backtests); numerically well-conditioned.

### D) APS / generalized inverse quantile score

**Documented as a future `--conformal-score aps` variant, not built.** APS's efficiency
advantage (smaller sets on ambiguous rows) is modest at K=3 and costs sorting plus
randomisation; the research notes (Sadinle/Lei/Wasserman 2019; Romano/Sesia/Candès
2020) are cited there so the design is not foreclosed.

### E) Threshold engine without posteriors

Two sub-options were evaluated (research §4):

- **Raw-margin distance score (chosen, Option A)**: re-derive `m_t =
  returns.rolling(window).sum()` from the pipeline's `returns` plus the public
  `ThresholdConfig.window`/`threshold`, and score `S_t(y) = distance(m_t, I_y)` with
  `I_bear = (−∞, −θ)`, `I_side = [−θ, θ]`, `I_bull = (θ, ∞)`. The intervals follow the
  **strict** comparisons in `classify_regimes` (the research note's inclusive-interval
  notation contradicts the code; the code wins, and a unit test pins score-derived
  classes ≡ `classify_regimes` on a fixture with exact boundary hits). The realized
  class always scores 0, `S_side` is the median score, so sets are contiguous
  (`{sideways, bull}` just below `+θ`) — the right semantics for an ordered trend
  statistic. This reads config, not engine internals, and modifies neither
  `threshold.py` nor `walk_forward.py` ([[ADR-0007]] preserved).
- **Documented no-op + warning (fallback)**: when no score can be derived (no
  posteriors and no returns/config — impossible from `pipeline.run()`, or too few
  bars), the layer returns `None`, the pipeline warns to stderr, and the `conformal`
  block stays `null`. Fabricating pseudo-posteriors is explicitly forbidden by the
  issue.

## Index/alignment convention

All arrays live in returns space: `n = len(returns) = len(regimes)`. At bar
`t ∈ [start, n−2]` the set `Ĉ_t` is built from the score row at `t` and the realized
label is `y_{t+1} = regimes[t+1]`. `q_t` and `α_t` come **only** from scores and
errors of bars `< t` (bias-free by construction). `start = max(min_train, window)`
covers the HMM posterior warmup and the threshold rolling warmup. The final set
`Ĉ_{n−1}` is built from the last score row and the ACI state after bar `n−2` — it
targets the regime one bar beyond the data. The label shift is applied in exactly
one place — `conformal_regime_sets` passes `regimes[start+1:]`, and `run_aci` never
reads its last label — and is pinned at two levels: the truncation-invariance and
label-shift tests on `run_aci`, plus a wrapper-level test that compares the public
block against a manual `run_aci(..., regimes[start+1:])` reference on a hand-built
alternating-regime fixture (a self-aligned `regimes[start:]` regression changes
every block field, coverage 0.8 → 1.0).

## Naming: coverage vs miscoverage

The issue's flag is `--conformal-alpha`, and it carries the **target coverage**
(default 0.9). ACI's internal `α` is the **miscoverage rate** `1 − coverage`. To keep
the inversion bug visible, the JSON block carries both `target_coverage` and
`alpha_miscoverage` as separate keys, and the CLI help spells the relationship out.
`γ` defaults to **0.01** (the paper's stable choice is 0.005; daily regime drift
favours 0.01; recommended range 0.005–0.02). AgACI / DtACI (parameter-free expert
aggregation) are documented as future upgrades in the research notes.

## Guarantees and caveats

- ACI guarantees **long-run** (window-average) coverage (Prop. 4.1 of Gibbs & Candès),
  not per-bar coverage. Local under-coverage right after a regime transition is
  expected while `α_t` catches up.
- Coverage is measured against the **engine's own next-bar label**, not external
  ground truth (the project has none). Regimes are persistent, so one-step coverage
  is comparatively easy; the informative signals are set size and behaviour around
  transitions. The terminal section prints a one-line caveat and the docs repeat it.
- Near-0/1 HMM posteriors → LAC threshold near 0 → mostly singleton sets. Acceptable:
  ACI still enforces marginal coverage; mean set size near 1.0 with coverage ≫ target
  signals an over-conservative threshold worth inspecting.
- Under `--reverse-classify` the existing lookahead-bias warning ([[ADR-0023]])
  applies; conformal inherits it and adds no new lookahead.

## Consequences

- New module `hmm_futures_analysis/regime/conformal.py` (numpy only, no engine
  imports); pipeline wiring next to the duration forecast; `conformal: dict | None`
  field on `PipelineResult`; three CLI flags; presenter gains a stream-free terminal
  section ([[ADR-0021]] — the no-op warning goes to stderr from `pipeline.run()`).
- `walk_forward.py`, all engines, and `_hmm_pipeline.py` are untouched.
- JSON block is always present, `null` when disabled (duration_forecast convention).
- Calibrated scores do **not** feed back into verdict/hysteresis/positions (issue's
  out-of-scope list); that remains a possible follow-up.

## References

- Gibbs & Candès (2021), *Adaptive Conformal Inference Under Distribution Shift*,
  NeurIPS, arXiv:2106.00170.
- Sadinle, Lei & Wasserman (2019), *Least Ambiguous Set-Valued Classifiers with
  Bounded Error Levels*, JASA 114(525):223–234.
- Romano, Sesia & Candès (2020), *Classification with Valid and Adaptive Coverage*,
  NeurIPS, arXiv:2006.02544.
- Research notes: `docs/research/conformal-regime-2026-12.md` (full prior-art scan,
  incl. DS3M-ACI and the AgACI/DtACI upgrade path).
- Related ADRs: [[ADR-0003]] (engine self-containment), [[ADR-0007]] (walk-forward
  ownership), [[ADR-0015]] (opt-in post-processing pattern), [[ADR-0021]] (presenter
  stream-freedom), [[ADR-0023]] (reverse-classify warning).
