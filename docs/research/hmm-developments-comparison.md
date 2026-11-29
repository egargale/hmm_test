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

# Comparative Analysis: Five Recent HMM Developments

> Side-by-side evaluation of BR-iHMM, AGA-Neural HMM, Neural HSMM (NHSMM), SAHMM-VAE, and LLM In-Context HMM learning. Assessed for relevance to a futures trading regime-detection system.

---

## 1. At a Glance

| Paper | Core Innovation | Setting | Code Available | Venue |
|-------|---------------|---------|---------------|-------|
| **BR-iHMM** | Doubly robust (observation + state space) via WoLF + batching | Online / Streaming | ❌ No | ICML 2026 |
| **AGA-Neural HMM** | Adaptive granularity attention; multi-resolution encoder + normalizing flow | Batch / Offline | ❌ No | arXiv 2026 |
| **Neural HSMM (NHSMM)** | Context-aware transitions, durations, emissions via neural encoders | Batch (PyTorch) | ✅ Yes | GitHub library |
| **SAHMM-VAE** | Per-dimension adaptive HMM priors inside VAE for source separation | Batch / VAE training | ❌ No | arXiv 2026 |
| **LLM ICL for HMM** | Pre-trained LLMs predict HMM sequences via in-context learning | Diagnostic / Offline | ✅ Yes | arXiv 2026 |

---

## 2. Detailed Comparison

### 2.1 BR-iHMM: Batched Robust iHMM

**What it does**: Makes online iHMMs robust to outliers by controlling both observation-parameter updates (WoLF weighted likelihood) and state-path inference (batched transitions).

**Strengths**:
- Provably bounded Posterior Influence Function (PIF).
- Reduces forecasting error up to 67% vs. standard online methods.
- Gracefully degrades: when batching doesn't help (B=1), it falls back to WoLF-iHMM.

**Weaknesses**:
- No public code.
- Requires online Particle Learning inference (major architectural change from batch EM).
- On LOB data, optimal batch size was B=1 — suggesting observation-space robustness is the main value for financial data.

**For your project**:
- **High theoretical relevance**, but **high integration cost**.
- Most actionable insight: Add robust covariance estimation to your existing M-step (see `docs/research/robust-hmm-emissions.md`).

---

### 2.2 AGA-Neural HMM: Adaptive Granularity Attention

**What it does**: Dynamically switches between tick-level (dilated causal convolutions) and minute-level (learnable wavelet + LSTM) feature resolutions based on local volatility and transaction frequency. Uses conditional normalizing flows for flexible emissions.

**Architecture**:
```
Raw LOB Data
    ├── Fine Path: Dilated Causal Convolutions (tick-level)
    ├── Coarse Path: Learnable Wavelet + LSTM (minute-level)
    └── AGA Gate: σ(volatility, transaction_freq) → blend weights
         └── Neural HMM with Conditional Normalizing Flow emissions
```

**Strengths**:
- Multi-resolution modeling is highly relevant to futures (tick noise vs. daily trends).
- Gating mechanism is **explainable** — learns sigmoidal threshold aligned with volatility regimes.
- Trading simulation: Sharpe ratios 2.78 (equities), 2.41 (crypto) vs. ~1.89 for baselines.
- Normalizing flows handle non-Gaussian emissions.

**Weaknesses**:
- No public code.
- Designed for **high-frequency LOB data** (100ms intervals). Unclear if benefits transfer to daily/weekly bars.
- Heavy architecture: parallel encoders + attention + normalizing flow. Requires significant data and compute.
- The Feb 30, 2026 date on the paper raises questions about review rigor.

**For your project**:
- **Medium-High relevance**. The multi-resolution idea aligns with your three-engine architecture (`threshold` for fast, `messina`/`hmm` for slower).
- Could inspire a "multi-timeframe feature fusion" approach, but the full architecture is overkill for daily bars.

---

### 2.3 Neural HSMM (NHSMM)

**What it does**: Extends HMMs to Hidden Semi-Markov Models where states have **explicit duration distributions**, and all parameters (initial, transition, duration, emission) are conditioned on external covariates via neural encoders.

**Key capabilities**:
- **Context-dependent durations**: A "Bull" regime lasts longer when VIX is low.
- **Context-dependent transitions**: Transition probabilities adapt to macro features.
- **Emissions**: Gaussian, Student-t, or discrete; all context-aware.
- **PyTorch-based**: GPU-ready, fully batched, differentiable training.

**Architecture**:
```
External Input (covariates, features, embeddings)
    ├── Neural Initial Module (π)
    ├── Neural Transition Module (A)  ← gating + temperature scaling
    ├── Neural Duration Module (D)
    └── Emission Module (Gaussian/Student-t/Discrete)
         └── Forward-Backward / Viterbi → Backprop
```

**Strengths**:
- **Public code available**: https://github.com/awa-si/NHSMM
- Explicit duration modeling directly addresses a gap in standard HMMs (your `--dwell-bars` is a post-hoc fix; NHSMM builds it in).
- Student-t emissions provide **natural outlier robustness**.
- Context-aware transitions allow macro data integration (Fed announcements, VIX, etc.).

**Weaknesses**:
- **Alpha stage** — "proof-of-concept and actively evolving. Public APIs may change."
- Only 1 GitHub star; limited community usage.
- Requires PyTorch and neural training (gradient-based), which is a paradigm shift from your `hmmlearn` EM stack.
- Documentation is minimal.

**For your project**:
- **High relevance** — duration-dependent states and macro-conditioned transitions are directly applicable.
- Could be prototyped as an **alternative engine** alongside your existing three.
- Student-t emissions address the outlier robustness problem without requiring a full BR-iHMM port.

---

### 2.4 SAHMM-VAE: Source-Wise Adaptive HMM Prior VAE

**What it does**: Instead of a single generic prior over latent variables, assigns **each latent dimension its own adaptive regime-switching HMM prior**. Different latent dimensions are pulled toward different source-specific temporal organizations during variational training.

**Three branches**:
1. **Gaussian-emission HMM prior**: Switching among state-dependent marginal distributions.
2. **Markov-switching autoregressive prior**: State-dependent linear temporal dynamics.
3. **HMM state-flow prior**: State-wise invertible flow transformations for non-Gaussian innovations.

**Use case**: Unsupervised blind source separation — e.g., disentangling "regime" vs "volatility" vs "microstructure" factors from mixed observations.

**Strengths**:
- Elegant theoretical framework for **disentangling latent sources** with different temporal dynamics.
- Source separation is embedded into training, not post-hoc.
- Learned priors provide interpretable regime structures.

**Weaknesses**:
- No public code.
- VAE training is **data-hungry** and adds significant complexity.
- Designed for source separation, not direct regime prediction.
- The "co-evolution" of encoder/decoder/prior makes training unstable and requires careful tuning.

**For your project**:
- **Medium relevance** — the "source separation" idea could disentangle different drivers of market regimes.
- Best suited for a **research phase** to understand what latent structures exist in your features.
- Not practical for production trading signals in the near term.

---

### 2.5 LLM In-Context Learning for HMMs

**What it does**: Shows that pre-trained LLMs (GPT-4, LLaMA) can predict HMM-generated sequences via **in-context learning** (ICL) — no parameter updates, just prompts with examples.

**Key findings**:
- ICL achieves **near-optimal accuracy** (comparable to Viterbi with ground-truth parameters) when HMM entropy is low and mixing is fast.
- Convergence speed depends on HMM properties: higher entropy and slower mixing → longer context needed.
- On real-world animal decision-making data, ICL matches domain-specific GLM-HMM models.

**Practical guideline**: Use LLM ICL as a **diagnostic tool** for sequential data:
> "If an LLM's ICL prediction accuracy steadily improves and saturates with increased context length, your data likely has low-entropy, fast-mixing latent structure suitable for HMM modeling."

**Strengths**:
- **Code available**: https://github.com/DaiYijia02/icl-hmm
- Zero-training diagnostic — useful for model selection.
- Novel theoretical insights on scaling laws for ICL.

**Weaknesses**:
- LLM inference cost and latency make it **unsuitable for production trading**.
- Only demonstrated on synthetic HMMs and small biological datasets.
- The "diagnostic" use case is limited — it tells you if HMM structure exists, but doesn't give you a model.

**For your project**:
- **Low practical relevance** for production signals.
- Could be used as a **research diagnostic**: test if your futures return sequences exhibit predictable HMM structure by prompting an LLM.

---

## 3. Cross-Cutting Themes

### 3.1 Robustness to Outliers

| Method | Approach | Integration Difficulty |
|--------|----------|----------------------|
| BR-iHMM | WoLF weighted likelihood + batched state inference | High (online PL) |
| NHSMM | Student-t emissions | Low-Medium (PyTorch) |
| Huber IRLS (custom) | Iteratively reweighted covariance | Low (modify M-step) |
| Winsorization (preprocessing) | Cap extreme values | Very Low |

### 3.2 Multi-Scale / Multi-Resolution

| Method | Approach | Data Frequency |
|--------|----------|----------------|
| AGA-Neural HMM | Dilated conv + wavelet + gating | High-frequency (100ms) |
| Your current stack | Three independent engines (threshold/messina/hmm) | Daily |
| NHSMM | Context-dependent durations | Any (flexible) |

### 3.3 Duration Modeling

| Method | Approach |
|--------|----------|
| Standard HMM (yours) | Geometric duration implicitly; `--dwell-bars` post-hoc filter |
| NHSMM | Explicit neural duration distributions conditioned on covariates |
| BR-iHMM | Batching enforces minimum persistence (but not full duration model) |

### 3.4 Non-Gaussian Emissions

| Method | Distribution |
|--------|-------------|
| Standard HMM (yours) | Gaussian (or Gaussian Mixture via GMMHMM) |
| AGA-Neural HMM | Conditional normalizing flow |
| NHSMM | Gaussian or Student-t |
| SAHMM-VAE | Gaussian, AR, or flow-based per-state |

---

## 4. Recommended Priority Matrix

| Method | Short-term Value | Long-term Value | Implementation Effort | Recommended Action |
|--------|-----------------|-----------------|----------------------|-------------------|
| **BR-iHMM** | Medium | High | Very High | Monitor for code release; adopt robust M-step insights now. |
| **AGA-Neural HMM** | Low | Medium | High | Interesting for HFT research; not applicable to daily bars. |
| **NHSMM** | **High** | **High** | **Medium** | **Prototype as 4th engine** — duration-aware, macro-conditioned, Student-t robust. |
| **SAHMM-VAE** | Low | Medium | Very High | Research-phase only; use for latent structure discovery. |
| **LLM ICL** | Low | Low | Low | Optional diagnostic experiment; not production-relevant. |

---

## 5. Strategic Recommendation

### Immediate (next 2-4 weeks)
1. **Implement Huber-weighted M-step** in your existing `hmm` engine to address outlier-poisoning (see `docs/research/robust-hmm-emissions.md`).
2. **Prototype NHSMM** as a fourth engine (alongside `threshold`, `messina`, `hmm`). Its explicit duration modeling and Student-t emissions directly address two weaknesses of your current stack.

### Medium-term (1-3 months)
3. Evaluate whether **multi-timeframe feature fusion** (inspired by AGA) improves your `messina` engine — e.g., combine daily features with weekly aggregated trends via a gating mechanism.
4. Use **LLM ICL** as a one-off diagnostic: prompt GPT-4 with your return sequences to see if it can predict next-bar direction better than random — this validates whether HMM structure is learnable.

### Long-term (3-6 months)
5. If you move to **online/streaming inference**, revisit BR-iHMM for a full port.
6. Experiment with **SAHMM-VAE** for latent source separation if you suspect your features mix multiple independent drivers (e.g., macro regime + sentiment + technicals).

---

## 6. Sources

- BR-iHMM: Yiu et al. (2026), arXiv:2604.14322
- AGA-Neural HMM: Hu (2026), arXiv:2603.20456
- NHSMM: https://github.com/awa-si/NHSMM
- SAHMM-VAE: Wei (2026), arXiv:2603.25776
- LLM ICL: Dai et al. (2026), arXiv:2506.07298
