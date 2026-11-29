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

# Robust Gaussian Estimation for HMM Emissions

> Survey of open-source libraries and techniques for making HMM emission-parameter updates resistant to outliers. Focused on compatibility with `hmmlearn`-style EM training.

---

## 1. The Core Problem

In standard Gaussian HMMs (including `hmmlearn`'s `GaussianHMM`), the M-step updates emission parameters via **maximum likelihood estimation**:

```
μ_k = Σ_t γ_t(k) · x_t / Σ_t γ_t(k)
Σ_k = Σ_t γ_t(k) · (x_t - μ_k)(x_t - μ_k)ᵀ / Σ_t γ_t(k)
```

This is **unbounded-influence**: a single extreme observation can arbitrarily distort `μ_k` and `Σ_k` for its assigned regime. In financial data, this means one flash-crash day "poisons" the Bull regime's covariance for the entire training window.

---

## 2. scikit-learn: `MinCovDet` (Minimum Covariance Determinant)

**The gold standard for robust multivariate Gaussian estimation.**

```python
from sklearn.covariance import MinCovDet

# Fit on data assigned to regime k (weighted by responsibilities γ_t(k))
mcd = MinCovDet(random_state=42, support_fraction=0.75).fit(X_k)
robust_mean = mcd.location_          # shape: (n_features,)
robust_cov = mcd.covariance_         # shape: (n_features, n_features)
```

### How It Works
- Finds the subset of `h = ⌊(n + p + 1)/2⌋` observations whose empirical covariance has the **smallest determinant**.
- Computes mean/covariance from this "pure" subset.
- Applies a re-weighting and consistency correction step.

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `support_fraction` | `None` (auto) | Fraction of data to use for the pure subset. Lower = more robust but higher variance. |
| `assume_centered` | `False` | If True, assumes mean ≈ 0 (useful for returns data). |

### Critical Caveat for HMM Use
> **"It is not meant to be used with multi-modal data."** — sklearn docs

`MinCovDet` expects a **single Gaussian cluster**. In an HMM M-step, each regime's data is (weighted) multi-modal only if the regime itself is well-separated. For a regime with `n_samples` points, `MinCovDet` works well. But if a regime has very few points (especially early in EM), it may fail.

### Integration with `hmmlearn`-style EM

Replace the M-step covariance update:

```python
import numpy as np
from sklearn.covariance import MinCovDet

def robust_m_step_cov(X, responsibilities, min_covdet=True, support_fraction=0.75):
    """
    X: (n_samples, n_features)
    responsibilities: (n_samples, n_states) — posterior γ_t(k)
    """
    n_states = responsibilities.shape[1]
    n_features = X.shape[1]
    means = np.zeros((n_states, n_features))
    covars = np.zeros((n_states, n_features, n_features))
    
    for k in range(n_states):
        # Weighted mean (can also use MCD location for full robustness)
        weights = responsibilities[:, k]
        means[k] = np.average(X, axis=0, weights=weights)
        
        if min_covdet and weights.sum() > 5 * n_features:
            # Resample by weights to create weighted dataset
            # Or use weighted MCD (see below)
            n_eff = int(weights.sum())
            idx = np.random.choice(len(X), size=n_eff, p=weights/weights.sum())
            mcd = MinCovDet(support_fraction=support_fraction).fit(X[idx])
            covars[k] = mcd.covariance_
        else:
            # Fallback to standard weighted covariance
            diff = X - means[k]
            covars[k] = np.dot(weights * diff.T, diff) / weights.sum()
            # Add small regularization
            covars[k] += 1e-3 * np.eye(n_features)
    
    return means, covars
```

**Note**: sklearn's `MinCovDet` does not support sample weights directly. Workarounds:
- **Resampling** by weights (as above) — stochastic, approximate.
- **Use `sklearn.covariance.EmpiricalCovariance` with Huber weights** — see Section 4.

---

## 3. scipy: `stats.trim_mean` + `stats.mstats` (Univariate/Element-wise)

For **univariate or element-wise robustness** (e.g., per-feature robust scaling before HMM training):

```python
from scipy import stats

# Trimmed mean: ignores outer 10% of data
robust_mean = stats.trim_mean(X, proportiontocut=0.1)

# Winsorization: caps extreme values instead of removing
from scipy.stats.mstats import winsorize
X_winsorized = winsorize(X, limits=[0.05, 0.05])
```

**Use case**: Pre-process features with Winsorization before HMM training. This is a **quick win** that doesn't require modifying the EM algorithm, but it's superficial — outliers in the original price space still leak through.

---

## 4. Robust M-Estimation (Custom Implementation)

For a **weighted Huber M-estimator** that integrates cleanly with HMM responsibilities:

```python
import numpy as np
from scipy.optimize import minimize

def huber_weight(r, c=1.345):
    """Huber weight function."""
    abs_r = np.abs(r)
    return np.where(abs_r <= c, 1.0, c / abs_r)

def robust_weighted_cov(X, weights, mean, c=1.345, n_iter=5):
    """
    Iteratively reweighted least squares for robust covariance.
    X: (n_samples, n_features)
    weights: (n_samples,) — HMM responsibilities γ_t(k)
    mean: (n_features,) — current regime mean
    """
    n_features = X.shape[1]
    cov = np.cov(X.T, aweights=weights)  # Initial estimate
    
    for _ in range(n_iter):
        # Mahalanobis distances
        try:
            inv_cov = np.linalg.inv(cov + 1e-6 * np.eye(n_features))
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(cov + 1e-6 * np.eye(n_features))
        
        diff = X - mean
        d2 = np.sum(diff @ inv_cov * diff, axis=1)  # squared Mahalanobis dist
        
        # Huber weights on distances
        h_weights = huber_weight(np.sqrt(d2), c=c)
        combined_weights = weights * h_weights
        
        # Recompute covariance
        diff = X - mean
        cov = np.dot(combined_weights * diff.T, diff) / combined_weights.sum()
        cov += 1e-6 * np.eye(n_features)  # Regularization
    
    return cov
```

**Pros**: Integrates directly with HMM responsibilities; no resampling needed.  
**Cons**: Requires custom EM loop; not as robust as MCD for high contamination.

---

## 5. PyTorch: `torch.nn.functional.huber_loss` + Custom Neural Emissions

If you are using a **neural HMM** (e.g., `dynamax`, `torchHMM`, or custom PyTorch):

```python
import torch
import torch.nn as nn

# Huber loss for emission parameter updates
def huber_emission_loss(pred, target, delta=1.0):
    return torch.nn.functional.huber_loss(pred, target, delta=delta)

# Student-t emission (naturally robust to outliers)
class StudentTEmission(nn.Module):
    def __init__(self, n_states, n_features, df=4.0):
        super().__init__()
        self.means = nn.Parameter(torch.randn(n_states, n_features))
        self.log_scales = nn.Parameter(torch.zeros(n_states, n_features))
        self.df = df  # degrees of freedom (lower = heavier tails)
    
    def log_prob(self, x, state):
        # Student-t log-likelihood
        return torch.distributions.StudentT(
            self.df, self.means[state], torch.exp(self.log_scales[state])
        ).log_prob(x).sum(-1)
```

**Key insight**: Student-t emissions with low degrees of freedom (e.g., `df=4`) naturally down-weight outliers without requiring an explicit robustness mechanism. This is the probabilistic equivalent of WoLF's weighted likelihood.

---

## 6. `dynamax` (JAX): Modern SSM Library with Robust Extensions

[`dynamax`](https://github.com/probml/dynamax) is a JAX-based library for state-space models that supports:
- Linear Gaussian SSMs (Kalman filter)
- Non-Gaussian emissions (Poisson, Bernoulli, etc.)
- Custom emission distributions

While it doesn't have built-in robust estimation, its JAX foundation makes it easy to implement:
- **Robust Kalman filtering** (Huber-weighted updates)
- **Student-t emissions**
- **Generalised Bayesian updates** (WoLF-style weighted likelihoods)

```python
# dynamax supports custom emission distributions
from dynamax.hidden_markov_model import GaussianHMM
# You can subclass and override the M-step
```

**Maturity**: Active development, well-documented, but still research-oriented.

---

## 7. Comparison Table

| Approach | Library | Effort | Robustness | HMM-EM Compatible | Notes |
|----------|---------|--------|------------|-------------------|-------|
| **MinCovDet** | `sklearn.covariance` | Low-Medium | Very High | Partial (no sample weights) | Best for per-regime covariance; requires resampling or wrapper. |
| **Huber IRLS** | Custom | Medium | Medium-High | Yes | Direct integration with responsibilities; iterative reweighting. |
| **Winsorization** | `scipy.stats.mstats` | Very Low | Low | N/A (preprocessing) | Quick win; doesn't fix root cause. |
| **Student-t emissions** | `torch`/`dynamax` | Medium | Medium | Yes (neural HMMs) | Heavy tails naturally down-weight outliers; replaces Gaussian. |
| **Robust Kalman** | Custom/`dynamax` | High | High | No (online setting) | For online/streaming; overkill for batch EM. |

---

## 8. Recommended Implementation Path

Given your existing `hmmlearn`-based stack with BIC state selection and PCA whitening:

### Phase 1: Quick Win (1 day)
Apply **Winsorization** to features before HMM training:
```python
from scipy.stats.mstats import winsorize
X_robust = winsorize(X, limits=[0.02, 0.02])  # Cap at 2%/98% percentiles
```

### Phase 2: Core Fix (1-2 weeks)
Implement **Huber-weighted M-step** in your EM loop:
1. Replace standard weighted covariance with iterative reweighted Huber (Section 4).
2. Tune the Huber threshold `c` via cross-validation on regime stability metrics.
3. Compare: standard HMM vs. robust HMM on outlier-contaminated synthetic data.

### Phase 3: Advanced (if needed)
- **Student-t emissions**: Replace Gaussian with Student-t (requires switching to a neural HMM framework like `dynamax` or custom PyTorch).
- **Full BR-iHMM port**: Only if you move to online/streaming inference.

---

## 9. References

- `sklearn.covariance.MinCovDet`: https://scikit-learn.org/stable/modules/generated/sklearn.covariance.MinCovDet.html
- `scipy.stats.mstats.winsorize`: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mstats.winsorize.html
- `dynamax` (JAX SSMs): https://github.com/probml/dynamax
- Duran-Martin et al. (2024): "Outlier-robust kalman filtering through generalised Bayes" — WoLF method referenced in BR-iHMM.
