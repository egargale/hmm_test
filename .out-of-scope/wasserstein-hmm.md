# Wasserstein HMM Engine

This project does not implement a Wasserstein-distance-based engine for regime identity tracking across walk-forward refits.

## Why this is out of scope

The Wasserstein engine proposed using 2-Wasserstein distance (W₂) between Gaussian emission distributions for template-based label stability across refits, replacing the existing Euclidean `_match_states()`.

The project uses `covariance_type="diag"` in all HMM engines. With diagonal covariances, the Wasserstein distance between two Gaussians collapses to:

```
W₂² = ‖μ₁−μ₂‖² + Σᵢ(σ₁ᵢ − σ₂ᵢ)²
```

This is barely more expressive than the existing Euclidean distance on means alone. The entire theoretical appeal of Wasserstein (matching full covariance structures) is neutered by the diag constraint.

Additionally:
- No evidence exists that label switching via `_match_states()` is a *demonstrated* user problem. The existing approach + BIC auto-selection + dwell/hysteresis filters adequately addresses label instability.
- The Boukardagha (2026) Sharpe 2.18 claim is on cross-asset daily data, not single-instrument futures, and has not been independently replicated.
- Template expiration as "adaptive complexity" is untested vs. BIC, which already provides data-driven state count selection.

## Prior requests

- #21 — "PRD: Wasserstein HMM Engine — Template-Based Label Stability"

## Decision record

Closed 2026-05-29 after critical complexity review of issues #20–#28. Full analysis posted on #20.

## Empirical follow-up (2026-11-29)

Two checks were run before finally discarding the branch that implemented this
engine (`egargale/prd-new-hmm-engines-wasserstein-robust-hmm`).

**1. The W₂ identity holds exactly.** With `covariance_type="diag"`, W₂² equals
the squared Euclidean distance between `[μ; σ]` vectors. Verified numerically
over 1000 random pairs of 2–50 dimensional Gaussians: maximum relative
difference **0**.

**2. Adding σ to state matching changes essentially nothing.** A σ-augmented
greedy assignment (the same algorithm `_match_states()` uses, on `[μ; σ]`
instead of `[μ]`) was compared against the current means-only matching across
walk-forward refits on five instruments — SPY, BTC, NVDA, KO, XLE, 113 refit
comparisons total:

```
identical assignments: 112 / 113   (99.1%)
```

The single divergence was one BTC refit. The Wasserstein engine would therefore
have added ~510 lines (223 engine + 84 shared utilities + 203 tests) and a whole
new engine surface for an assignment that differs from existing behaviour about
1% of the time.

**Conclusion:** the decision stands. If σ ever proves useful, extend
`_match_states()` to accept standard deviations — do not add an engine.
