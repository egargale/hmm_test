<!--
Status: HISTORICAL RESEARCH SNAPSHOT — written 2026-05-29, before the engine
triage of the same date. Kept unedited for the record. Outcomes since then:

  * robust_hmm (Huber/MCD emissions)  -> SHIPPED, see docs/adr/0016-robust-hmm-engine.md
  * wasserstein engine                -> CLOSED out of scope, see .out-of-scope/wasserstein-hmm.md
  * student_t standalone emissions    -> CLOSED out of scope, see .out-of-scope/student-t-standalone-engine.md
  * BR-iHMM / NHSMM / AH-HMM          -> not adopted

Do not read the proposals below as the current roadmap. See
docs/research/technology-scan-2026-05.md for the current priority scan.
-->

## Problem Statement

The current `hmm_futures_analysis` project has three regime-detection engines (`threshold`, `messina`, `hmm`) that share a critical weakness: **Gaussian HMM emission parameters are poisoned by outliers**. A single flash-crash day can distort a Bull regime's mean and covariance for the entire training window. Additionally, regime identity is unstable across refits — `_match_states()` uses fragile Euclidean distance on means, causing label switching that degrades walk-forward backtest consistency. Finally, duration modeling is crude (`--dwell-bars` is a hard post-hoc constraint) and transition probabilities never adapt to macro conditions.

Recent research (BR-iHMM, Wasserstein HMM, NHSMM, AH-HMM) offers principled solutions, but the project lacks a roadmap for integrating them into the existing three-engine architecture.

## Solution

Implement **two new engines** and **one enhancement** based on the most actionable recent research:

1. **`wasserstein` engine** — Uses 2-Wasserstein distance to anchor Gaussian regime templates across refits, solving label switching structurally and adding adaptive complexity (dynamic state count).
2. **`robust_hmm` engine** — Replaces Gaussian MLE M-step with Huber-weighted IRLS, making emission updates outlier-resistant.
3. **Retrofit `student_t` emissions** into existing HMM engines (or as standalone) for natural heavy-tail robustness.

These additions preserve the `RegimeEngine` protocol (ADR-0003), reuse existing feature engineering and walk-forward infrastructure, and directly address the project's top-three weaknesses.

## User Stories

1. As a quantitative trader, I want regime identities to remain stable across walk-forward refits, so that my backtest results are consistent and not polluted by label switching.
2. As a quantitative trader, I want outlier-resistant regime parameter estimation, so that a single flash-crash doesn't distort regime definitions for the entire training window.
3. As a quantitative trader, I want the option of heavy-tailed (Student-t) emissions, so that fat-tailed financial returns are modeled more accurately.
4. As a quantitative trader, I want adaptive regime complexity (dynamic state count), so that different markets/timeframes get appropriately granular regime definitions.
5. As a developer, I want new engines to follow the existing `RegimeEngine` protocol, so that I don't need to modify the walk-forward layer or CLI infrastructure.
6. As a developer, I want robust covariance estimation as a reusable utility, so that both `messina` and `hmm` engines can benefit without code duplication.
7. As a user, I want to compare Wasserstein vs. standard HMM on the same dataset via the existing `--engine` CLI flag, so that I can evaluate whether geometric template anchoring improves my Sharpe ratio.
8. As a user, I want the new engines to produce the same 7 top-level outputs (regime sequence, transition matrix, stationary distribution, persistence, signal, counts, forecasts) as existing engines, so that downstream consumers don't break.
9. As a maintainer, I want tests that verify engine independence (different engines produce different outputs for same input), so that ADR-0003 self-containment is not regressed.
10. As a researcher, I want the NHSMM (Neural HSMM) engine prototyped as an optional 5th engine, so that I can evaluate explicit duration modeling and macro-conditioned transitions.
11. As a user, I want BIC auto-selection (`--n-states auto`) to work with the Wasserstein engine, so that adaptive complexity is consistent with existing behavior.
12. As a developer, I want the Wasserstein distance between Gaussians to have a closed-form implementation, so that template matching is fast and doesn't require numerical optimization.
13. As a user, I want `--dwell-bars` and `--hysteresis` filters to continue working with new engines, so that my existing backtest configurations remain valid.
14. As a researcher, I want an LLM ICL diagnostic script (non-engine) to validate whether my return sequences exhibit learnable HMM structure.
15. As a maintainer, I want documentation for each new engine explaining when to use it and what trade-offs it makes.

## Implementation Decisions

### Decision 1: Two standalone new engines + one emission enhancement
- `wasserstein` engine: New file, new `ENGINE_REGISTRY` entry. Wraps standard GaussianHMM fitting but adds Wasserstein template tracking layer.
- `robust_hmm` engine: New file, new `ENGINE_REGISTRY` entry. Uses Huber-weighted IRLS or MinCovDet in M-step.
- Student-t emissions: Either as a `--student-t` flag on existing engines (modifying `_hmm_shared.py`) or as a standalone `student_t_hmm` engine. Default to standalone per ADR-0003.

### Decision 2: Wasserstein template tracking layer
- Maintain `self._templates: list[GaussianTemplate]` where each template stores `(mean, cov, regime_label)`.
- At each `classify()` call: fit GaussianHMM → compute W_2 distance matrix between new components and templates → Hungarian assignment for matching → propagate labels.
- Wasserstein distance between two Gaussians N(μ₁,Σ₁) and N(μ₂,Σ₂) has closed form: W₂² = ||μ₁-μ₂||² + Tr(Σ₁ + Σ₂ - 2(Σ₁½ Σ₂ Σ₁½)½).
- Unmatched components spawn new templates; stale templates (unmatched for N refits) expire.
- Template count naturally bounds effective state count → adaptive complexity without explicit BIC.

### Decision 3: Robust M-step utility
- Add `robust_fit_gaussian_hmm()` to `_hmm_shared.py` that accepts `robust: bool = False` and `robust_method: Literal["huber", "mcd"] = "huber"`.
- Huber IRLS: Iteratively reweight observations by Mahalanobis distance. 3-5 iterations sufficient.
- MinCovDet: Use `sklearn.covariance.MinCovDet` with resampling by responsibilities (since sklearn doesn't support sample weights directly).
- Fallback: If MinCovDet fails (too few points), fall back to standard weighted covariance.

### Decision 4: RegimeEngine protocol compatibility
- All new engines must implement `precompute()` and `classify()` per existing protocol.
- `classify()` must return `ClassifyResult(regime, means, posteriors)` where `regime ∈ {0,1,2}`.
- `prev_means` parameter must be supported for state matching continuity.

### Decision 5: No changes to walk-forward layer
- `walk_forward.py`, `_apply_filters()`, dwell/hysteresis logic remain untouched.
- New engines plug in via `ENGINE_REGISTRY` only.

### Decision 6: Engine independence testing
- Extend `test_engine_independence.py` to verify `wasserstein` and `robust_hmm` produce different outputs than `messina`/`hmm` for same input.
- Each new engine gets its own test file following existing patterns (`test_regime_engine.py`, `test_messina_integration.py`).

### Decision 7: CLI integration
- Add `"wasserstein"` and `"robust_hmm"` to allowed `--engine` choices in `cli.py`.
- Add `--robust-method {huber,mcd}` flag (only meaningful for `robust_hmm` engine).
- Add `--wasserstein-templates N` flag for max template count (default: dynamic).
- Existing flags (`--n-states`, `--pca-variance`, `--dwell-bars`, `--hysteresis`) apply where relevant.

### Decision 8: Out of scope for this PRD (future work)
- NHSMM engine (PyTorch dependency, alpha library)
- AH-HMM meta-regime layer (requires macro data pipeline)
- Streaming HMM (requires online inference architecture redesign)
- Multi-timeframe feature fusion (uncertain benefit at daily frequency)

## Testing Decisions

### What makes a good test
- Tests external behavior (regime labels, posteriors, means) not implementation details (internal template matching algorithm).
- Uses synthetic data with known regimes for ground-truth validation.
- Tests outlier resilience by injecting extreme observations and verifying regime parameters don't explode.

### Modules to test
1. `wasserstein` engine: Template matching correctness, label stability across refits, adaptive complexity.
2. `robust_hmm` engine: Outlier resistance (compare robust vs. standard covariance on contaminated data).
3. `_hmm_shared.py` additions: `robust_fit_gaussian_hmm()`, Wasserstein distance function.
4. CLI argument parsing: New flags accepted and forwarded correctly.
5. Engine independence: `wasserstein` and `robust_hmm` outputs differ from `messina`/`hmm`.

### Prior art
- `test_engine_independence.py`: Existing pattern for verifying engine self-containment.
- `test_regime_engine.py`: Existing pattern for engine behavior tests.
- `test_messina_integration.py`: Existing pattern for end-to-end integration tests.

## Out of Scope

- NHSMM/Neural HSMM full implementation (tracked separately)
- AH-HMM meta-regime layer (requires VIX/macro data integration)
- Streaming/online HMM inference (architectural redesign)
- AGA-Neural HMM multi-resolution fusion (HFT-focused, not daily bars)
- BR-iHMM full port (no code, online-only mismatch)
- SAHMM-VAE source separation (research phase only)
- LLM ICL diagnostic as production engine (diagnostic only)

## Further Notes

- The Wasserstein HMM paper (arXiv:2603.04441) reports Sharpe 2.18 vs 1.18 buy-and-hold and max DD -5.43% vs -14.62% on daily cross-asset data — directly comparable to this project's use case.
- The Huber IRLS code in `docs/research/robust-hmm-emissions.md` §4 is ready to adapt.
- Wasserstein between Gaussians closed form is well-known; implementation should reference `scipy.linalg.sqrtm` for matrix square root.
- Both new engines should reuse `select_n_states()` for BIC-based auto state count where applicable.
- Consider whether `robust_hmm` should support both `messina` and `generic` feature sets (like existing engines) or just one. Recommendation: start with generic features (simpler), then add messina variant if needed.
