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

# BR-iHMM Technical Analysis

> **Paper**: *Doubly Outlier-Robust Online Infinite Hidden Markov Model*  
> **Authors**: Horace Yiu, Leandro Sánchez-Betancourt, Álvaro Cartea, Gerardo Duran-Martin  
> **Venue**: ICML 2026  
> **arXiv**: [2604.14322v2](https://arxiv.org/abs/2604.14322)  
> **Code**: Not publicly available

---

## 1. What Problem Does BR-iHMM Solve?

Standard online iHMMs (infinite Hidden Markov Models) suffer from **two distinct failure modes** when faced with outliers or model misspecification:

| Failure Mode | Mechanism | Symptom |
|-------------|-----------|---------|
| **Observation-space fragility** | A single extreme observation can arbitrarily distort the posterior over emission parameters (means, covariances) via standard Bayesian updating. | Distorted regime parameters; poor forecasts from "poisoned" states. |
| **State-space fragility** | The HDP (Hierarchical Dirichlet Process) prior reinforcement mechanism causes outliers to spawn new, spurious regimes. | **State fragmentation** — e.g., 30+ spurious regimes on synthetic data where only 3 true regimes exist. |

BR-iHMM addresses **both** problems simultaneously — hence "doubly robust."

---

## 2. The Two Mechanisms

### 2.1 Observation-Space Robustness: WoLF

**WoLF** = **W**eighted **O**bservation **L**ikelihood **F**ilter (Duran-Martin et al., 2024)

- Replaces the standard likelihood in Bayesian updates with a **weighted likelihood** in a generalised Bayesian update (Bissiri et al., 2016).
- The weight for each observation is based on the prediction error: observations with large Mahalanobis distance get down-weighted.
- **Effect**: Bounds the Posterior Influence Function (PIF) for observation parameters. A single outlier cannot arbitrarily distort the posterior mean/covariance of any existing state.

```
Standard update:   θ_t ∝ p(y_t | θ) · p(θ | y_{1:t-1})
WoLF update:       θ_t ∝ p(y_t | θ)^{w_t} · p(θ | y_{1:t-1})
                   where w_t ↓ as prediction error ↑
```

### 2.2 State-Space Robustness: Batched Inference

- Processes observations in **batches of size B**.
- **Critical constraint**: All observations within a batch must be assigned to the **same latent state**.
- State transitions are only permitted at **batch boundaries**.

**Why this works:**
- An isolated outlier contributes little to the pooled batch likelihood (due to WoLF weighting), while the remaining uncontaminated observations stabilize the posterior.
- A single extreme observation **cannot** induce a state switch — there must be consistent evidence across the entire batch.
- Also mitigates the "rapid-switching pathology" of iHMMs where redundant states with similar posteriors alternate frequently.

**The trade-off**: Batching induces an **adaptation lag** for true regime switches. If a changepoint occurs mid-batch, the algorithm must wait until the next batch boundary to recognize it.

---

## 3. The Two Tunable Parameters

| Parameter | Symbol | Controls | Trade-off |
|-----------|--------|----------|-----------|
| **Batch size** | B | State-space robustness / adaptation lag | Larger B → more robust to outliers, but slower to detect true regime changes. |
| **WoLF weighting parameter** | (implicit in weight function) | Observation-space robustness | Higher robustness → more conservative parameter updates, potential under-reaction to genuine shifts. |

Both are optimized via Bayesian optimization on a training partition.

---

## 4. Inference: Particle Learning (PL)

BR-iHMM uses **Particle Learning** (Rodriguez, 2011), a Rao-Blackwellised particle filter:
- **Particles** represent candidate state trajectories.
- **Sufficient statistics** for observation parameters are propagated in closed form within each particle (exploiting conjugacy).
- The batched extension modifies the state-path proposal: instead of proposing one state at a time, it proposes a state for the entire upcoming batch.

---

## 5. Key Experimental Results

### 5.1 Synthetic Linear Regression with Regime Changes
- BR-iHMM rapidly stabilizes, recovers the true number of regimes.
- iHMM and WoLF-iHMM exhibit **severe state fragmentation** (>30 spurious regimes driven by outliers).
- BR-iHMM achieves forecasting accuracy **comparable to offline beam sampler**.

### 5.2 Limit Order Book (MSFT, March 2020)
- Task: Forecast order flow imbalance (OFI) in a prequential setting.
- **Key finding**: Bayesian optimization selected **B=1** for BR-iHMM.
- This means BR-iHMM **fell back to WoLF-iHMM** — batching provided no additional benefit.
- Reason: "Regime changes can occur rapidly and are not primarily driven by outliers."
- The authors frame this as a feature: "BR-iHMM falls back to WoLF-iHMM when batching does not provide gains... in the worst case, BR-iHMM performs at least as well as WoLF-iHMM and iHMM."

### 5.3 Electricity Demand
- Up to **67% reduction** in one-step-ahead forecasting error vs competing online Bayesian methods.

---

## 6. Theoretical Guarantees

- **Bounded PIF** (Posterior Influence Function) for both observation parameters and latent state posteriors under the batched + WoLF framework.
- The PIF is defined as the KL divergence between posteriors updated with vs. without a contaminated observation.
- Theorem 4.1 and 4.2 provide conditions under which the PIF is uniformly bounded.

---

## 7. Relevance to Our HMM Trading Project

### 7.1 Direct Applicability

| Aspect | Assessment |
|--------|------------|
| **Problem fit** | **High** — Financial returns have fat tails, flash crashes, and gap opens that act as outliers. Our existing `--dwell-bars` and `--hysteresis` are crude post-hoc fixes for exactly the state-fragmentation problem BR-iHMM solves structurally. |
| **Data type** | BR-iHMM is tested on limit order book data (microstructure) and electricity demand. Our project uses daily/weekly close data with ~50 features. The outlier patterns differ. |
| **Online setting** | BR-iHMM is designed for **online/streaming** updates. Our current `hmm` engine is **batch/offline** (retrain on expanding window). This is a fundamental mismatch. |
| **Inference framework** | BR-iHMM uses Particle Learning with HDP stick-breaking priors. Our stack uses `hmmlearn`/`pomegranate` with EM/Viterbi. Migration would be significant. |

### 7.2 Key Insights Transferable Without Full Implementation

1. **Doubly-robust principle**: Observation-space robustness alone (WoLF) is insufficient — you also need state-space robustness (batching/dwell). Our current `--dwell-bars` is a post-hoc state-space fix, but our observation updates (Gaussian MLE) have **unbounded influence**. A single flash-crash day can distort a Bull regime's mean/variance for the entire training window.

2. **B=1 insight for rapid-switching data**: For financial data where regime changes are frequent (not outlier-driven), large batch sizes hurt. This validates our existing approach of not enforcing overly long minimum regime durations.

3. **State fragmentation is real**: The paper shows standard iHMM creating 30+ spurious regimes. This likely happens in our `hmm` engine too, especially with BIC-selected high state counts and PCA whitening making features more Gaussian (and thus more prone to spurious state creation when outliers occur).

### 7.3 Practical Integration Paths

| Path | Effort | Value |
|------|--------|-------|
| **A. Full BR-iHMM port** | Very High — Rewrite inference engine; implement Particle Learning; HDP priors; no reference code. | High theoretical ceiling, but high risk. |
| **B. WoLF-style robust updates only** | Medium — Replace Gaussian MLE updates with weighted likelihood / M-estimates within existing EM. | Medium — Addresses observation fragility without changing the state-inference architecture. |
| **C. Improve existing dwell/hysteresis** | Low — Make `--dwell-bars` and `--hysteresis` more principled (e.g., adaptive based on outlier detection). | Low-Medium — Quick wins, but doesn't fix root cause. |
| **D. Outlier-robust feature preprocessing** | Low — Apply robust scaling, Winsorization, or Huber loss to features before HMM training. | Low — Superficial; outliers in original price space still leak through. |

### 7.4 Recommended Next Step

Given:
- No public code exists for BR-iHMM.
- Our current `hmm` engine is batch/offline, not online.
- The LOB experiment showed B=1 (no batching benefit) for rapid-switching financial data.

**The highest-ROI path is (B)**: Research how to add **observation-space robustness** to our existing EM-trained HMM pipeline. Specifically:

- Replace the Gaussian MLE update in the M-step with a **robust covariance estimation** (e.g., MCD — Minimum Covariance Determinant, or Huber-weighted MLE).
- This addresses the "single outlier poisons a regime" problem without requiring a full inference-framework rewrite.
- The `--dwell-bars` and `--hysteresis` parameters already provide crude state-space robustness.

If we later move to an **online/streaming** inference architecture, BR-iHMM becomes much more directly applicable.

---

## 8. Open Questions

1. **Is there an open-source implementation coming?** The paper is ICML 2026 (not yet held). Authors may release code post-conference. Worth monitoring.
2. **How does BR-iHMM scale to ~50 features?** The paper's experiments are on scalar or low-dimensional data. The particle filter's complexity grows with state-space dimensionality.
3. **Could the batching idea be applied offline?** Yes — conceptually, one could enforce minimum regime durations during Viterbi decoding as a post-processing step. But this loses the probabilistic coherence of built-in batching.
4. **What is the relationship to our `--dwell-bars` parameter?** `--dwell-bars` is a hard post-hoc constraint (minimum bars in a regime). BR-iHMM batching is a soft, probabilistic constraint built into the inference. The latter is more principled but harder to implement.

---

## 9. Summary

BR-iHMM is a **theoretically elegant and practically motivated** contribution that directly addresses outlier robustness in regime-switching models. For our project:

- **The core insight** (need doubly-robust: observation + state space) is highly relevant and should inform our architecture thinking.
- **The full method** is not directly integrable without a major inference-engine rewrite (online particle learning, HDP priors, no reference code).
- **The most actionable takeaway**: Add robust parameter estimation to our existing HMM M-step to prevent outlier-poisoning of regime parameters.

The paper's finding that **B=1 was optimal for LOB data** is particularly noteworthy — it suggests that for financial data with rapid regime changes, the observation-space robustness (WoLF) is the valuable component, while the state-space batching is less critical (and may already be adequately approximated by our existing `--dwell-bars` filter).
