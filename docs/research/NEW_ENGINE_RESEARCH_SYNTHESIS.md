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

# HMM New-Engine Research Synthesis — Handoff to PRD

> **Purpose**: Compile a complete map of recent HMM developments (from existing docs + web research) ranked by implementability as new engines for the hmm_futures_analysis project. This document is the input to `/PRD` for creating a PRD + GitHub issue.

---

## 1. Current Project Architecture (Baseline)

### Existing Engines (3)

| Engine | File | Method | Features | Key Parameters |
|--------|------|--------|----------|----------------|
| `threshold` | `engines/threshold.py` | Rolling return threshold | Close-only | `window`, `threshold` |
| `messina` | `engines/hmm_messina.py` | Gaussian HMM + 19 Messina features | OHLCV | `n_states`, `pca_variance` |
| `hmm` | `engines/hmm_generic.py` | Gaussian HMM + ~50 generic features | OHLCV | `n_states`, `pca_variance` |

### Shared Infrastructure
- `_hmm_shared.py`: `_fit_hmm_on_slice()`, `select_n_states()` (BIC-based), `_match_states()`
- `engine_protocol.py`: `RegimeEngine` protocol, `ClassifyResult`, `ENGINE_REGISTRY`
- `walk_forward.py`: Walk-forward backtest with `--dwell-bars` and `--hysteresis` filters (ADR-0007)
- Self-containment contract (ADR-0003): each engine owns all 7 top-level outputs

### Known Weaknesses
1. **Outlier fragility**: Gaussian MLE updates in M-step have unbounded influence. One flash-crash day poisons regime covariance for the entire training window.
2. **State fragmentation**: BIC-selected high state counts + PCA whitening make features more Gaussian → prone to spurious state creation on outliers.
3. **Crude duration modeling**: `--dwell-bars` is a post-hoc hard constraint, not a probabilistic duration model.
4. **Fixed transition probabilities**: No adaptation to macro environment (VIX, Fed policy, uncertainty).
5. **Label switching**: `_match_states()` via Euclidean distance on means is fragile across refits.
6. **No outlier-robust emissions**: Only Gaussian emissions supported. No Student-t, no Huber weighting.

---

## 2. Full Map of HMM Developments

### 2.1 Already Documented in `docs/research/`

| Method | Paper/Source | Core Innovation | Effort | Production Ready? |
|--------|-------------|-----------------|--------|-------------------|
| **BR-iHMM** | Yiu et al., ICML 2026, arXiv:2604.14322 | Doubly robust online iHMM: WoLF weighted likelihood + batched state inference | Very High | ❌ No code |
| **AGA-Neural HMM** | Hu, arXiv:2603.20456 | Multi-resolution attention (tick/minute) + normalizing flow emissions | High | ❌ No code |
| **Neural HSMM (NHSMM)** | github.com/awa-si/NHSMM | Context-aware durations, transitions, emissions via neural encoders. Student-t available. | Medium | ⚠️ Alpha (1 star) |
| **SAHMM-VAE** | Wei, arXiv:2603.25776 | Per-dimension adaptive HMM priors inside VAE for source separation | Very High | ❌ No code |
| **LLM ICL for HMM** | Dai et al., arXiv:2506.07298 | LLM predicts HMM sequences via in-context learning (diagnostic only) | Low | ✅ Code available |

### 2.2 Discovered via Web Research (Missing from Comparison)

| Method | Paper/Source | Core Innovation | Effort | Production Ready? |
|--------|-------------|-----------------|--------|-------------------|
| **Wasserstein HMM** | Boukardagha, arXiv:2603.04441 | 2-Wasserstein distance anchors Gaussian templates → solves label switching + regime instability. Adaptive complexity. | Medium | ⚠️ Paper only, tractable |
| **Streaming HMM** | Duran-Martin, arXiv:2604.09208 | Predictive-first, deterministic recursive updates. Beam-search truncation. No EM, no sampling. | Medium-High | ⚠️ Paper only, well-specified |
| **Adaptive Hierarchical HMM (AH-HMM)** | MDPI JRFM 2026 | Latent meta-regime layer (e.g., low/high uncertainty) reconfigures entire transition matrix. EM-estimable. | Medium | ⚠️ Method clear, no code |
| **HMM-SVM/MKL Hybrid** | Springer 2025, LSE | HMM generates regime embeddings → SVM/kernel classifier for trade direction | Medium | ✅ Concept well-established |
| **GARCH-RNN / Unified GARCH-Recurrent** | arXiv:2504.09380, 2506.02796 | GARCH(1,1) embedded in LSTM/GRU gating. Captures volatility clustering with neural flexibility. | Medium-High | ✅ Concept well-established |
| **Non-Homogeneous HMM (NHHMM)** | Multiple sources | Transition probabilities vary with exogenous covariates (volume, sentiment, macro) | Low-Medium | ✅ Well-established in literature |
| **Semi-parametric Switching** | arXiv:2604.04963 | Replaces fixed parametric transitions with learned nonlinear functions (RKHS/splines) | Medium-High | ⚠️ Research |

---

## 3. Ranking by Implementability & Value

### Tier 1: High Value, Medium Effort — Prototype as 4th/5th Engine

#### 3.1 🥇 Wasserstein HMM Engine (`wasserstein`)

**What it does**: Uses 2-Wasserstein distance between Gaussian components to anchor regime templates across refits. Solves label switching structurally instead of via `_match_states()`. Also includes predictive model-order selection (adaptive state count).

**Why for this project**:
- Directly solves **label switching** — the current `_match_states()` Euclidean-distance hack is a known weakness.
- Reduces **turnover and drawdown** — paper reports Sharpe 2.18 vs 1.18 buy-and-hold, max DD -5.43% vs -14.62%.
- **Adaptive complexity** — regime count adapts dynamically (complements existing BIC auto-selection).
- **Explainable** — regime probabilities embedded into mean-variance optimization.
- Tested on **daily cross-asset universe** — same frequency as this project.

**Implementation path**:
```
1. Add Wasserstein distance computation between Gaussian components
2. Maintain "template" components from previous refit
3. At each refit, match new components to templates via W_2 distance
4. Use template-anchored identities for regime labeling
5. Add adaptive complexity: allow n_states to vary within [2, max_states]
```

**Effort**: Medium (~2-3 weeks)
**Risk**: Paper has no code, but method is mathematically tractable (Wasserstein between Gaussians has closed form).
**Integration**: Fits `RegimeEngine` protocol. Reuses `_fit_hmm_on_slice()` for base HMM, adds template tracking layer.

---

#### 3.2 🥈 Robust HMM Engine (`robust_hmm`)

**What it does**: Replaces standard Gaussian MLE M-step with Huber-weighted iterative reweighted least squares (IRLS) or Minimum Covariance Determinant (MCD) estimation.

**Why for this project**:
- Directly addresses **outlier fragility** — highest ROI fix for existing engines.
- Can be **retrofitted into existing `messina`/`hmm` engines** or created as standalone.
- `docs/research/robust-hmm-emissions.md` already contains ready-to-adapt code.
- Prevents single flash-crash from poisoning regime parameters.

**Implementation path**:
```
1. Add `robust_m_step_cov()` to `_hmm_shared.py` (Huber IRLS or MinCovDet)
2. Add `--robust` CLI flag to toggle robust estimation
3. In `_fit_hmm_on_slice()`, override GaussianHMM's M-step or subclass it
4. Tune Huber threshold c via cross-validation on regime stability metrics
```

**Effort**: Low-Medium (~1-2 weeks)
**Risk**: Low. sklearn's `MinCovDet` is mature. Custom Huber IRLS is straightforward.
**Integration**: Can be a new engine OR a parameter on existing engines. As standalone engine = cleaner per ADR-0003.

---

#### 3.3 🥉 NHSMM Engine (`neural_hsmm`)

**What it does**: Neural Hidden Semi-Markov Model with explicit duration distributions, context-aware transitions, and Student-t emissions.

**Why for this project**:
- **Explicit duration modeling** replaces `--dwell-bars` post-hoc filter with probabilistic durations.
- **Student-t emissions** provide natural outlier robustness (heavier tails than Gaussian).
- **Context-aware transitions** allow macro features (VIX, Fed data) to influence regime persistence.
- Public PyTorch code exists.

**Implementation path**:
```
1. Install/depend on NHSMM library (github.com/awa-si/NHSMM)
2. Create wrapper implementing RegimeEngine protocol
3. Map NHSMM's state outputs to 3-regime buckets (bear/sideways/bull)
4. Integrate macro covariates as context inputs
5. Handle PyTorch tensor ↔ numpy conversion
```

**Effort**: Medium (~2-4 weeks)
**Risk**: Library is alpha-stage (1 star, minimal docs). May need patches.
**Integration**: New engine in `engines/neural_hsmm.py`. Adds PyTorch dependency.

---

### Tier 2: Medium Value, Medium Effort — Enhance Existing Engines

#### 3.4 AH-HMM Meta-Regime Layer (`ah_hmm`)

**What it does**: Latent meta-regime (e.g., low/high uncertainty) reconfigures the entire transition matrix across market states.

**Why for this project**:
- Addresses **fixed transition probability** weakness.
- Macro-conditioned transitions align with macro trading signals.
- EM-estimable — can extend existing `_fit_hmm_on_slice()`.
- Empirically validated on S&P 500, EURO STOXX 50, DAX 2000-2024.

**Implementation path**:
```
1. Detect meta-regime via VIX threshold or volatility regime
2. Fit separate GaussianHMMs per meta-regime on partitioned data
3. At inference: classify meta-regime first, then use corresponding HMM
4. Track meta-regime transitions separately
```

**Effort**: Medium (~2-3 weeks)
**Risk**: Reduced-form implementation (proxy-identified meta-regimes) is tractable. Full joint estimation is harder.
**Integration**: New engine or enhancement to existing HMM engines.

---

#### 3.5 Student-t Emissions Engine (`student_t_hmm`)

**What it does**: Replaces Gaussian emissions with Student-t (heavier tails, natural outlier down-weighting).

**Why for this project**:
- Student-t with df=4 naturally down-weights outliers without explicit robustness mechanism.
- Can be implemented via `hmmlearn`'s `GMMHMM` with t-distribution or via `pomegranate`.
- Lower effort than full NHSMM port.

**Implementation path**:
```
1. Use pomegranate's HMM with Student-t distributions
   OR subclass hmmlearn's GaussianHMM with t-distribution log-likelihood
2. Add degrees-of-freedom parameter (fixed or estimated)
3. Map to RegimeEngine protocol
```

**Effort**: Low-Medium (~1-2 weeks)
**Risk**: `hmmlearn` doesn't natively support Student-t. May need `pomegranate` or custom implementation.

---

### Tier 3: Research / Long-term — Monitor or Prototype

#### 3.6 Streaming HMM Engine (`streaming_hmm`)

**What it does**: Online/streaming inference with deterministic recursive updates. No EM, no MCMC. Beam-search truncation.

**Why for this project**:
- Would enable **online regime detection** (currently all engines are batch).
- Predictive-first objective aligns with trading.
- Major architectural shift — not a drop-in engine.

**Why NOT now**:
- Current walk-forward architecture is batch-based (retrain on expanding window).
- Streaming would require redesigning `walk_forward.py`.
- No public code yet.

**Action**: Monitor for code release. Prototype only if project moves to online inference.

---

#### 3.7 Multi-Timeframe Feature Fusion (`multi_tf`)

**What it does**: Inspired by AGA-Neural HMM — gating mechanism blends daily vs. weekly aggregated features based on local volatility.

**Why for this project**:
- Your three-engine architecture already has fast (`threshold`) and slow (`messina`/`hmm`) engines.
- Formalizing with learned gating could improve `messina`.
- Can reuse existing feature engineering.

**Implementation path**:
```
1. Engineer weekly-aggregated features (sma, atr, etc. on weekly bars)
2. Learn gating weights σ(volatility) → blend daily vs. weekly feature sets
3. Feed blended features into existing HMM engine
```

**Effort**: Medium (~2-3 weeks)
**Risk**: Benefit uncertain for daily bars. AGA paper is HFT-focused.

---

#### 3.8 LLM ICL Diagnostic

**What it does**: Use GPT-4/LLaMA in-context learning to predict next-bar regime from historical sequences. Diagnostic only.

**Why for this project**:
- Zero-training diagnostic for whether HMM structure exists in your data.
- If ICL accuracy saturates with context length → your data has learnable latent structure.

**Why NOT an engine**:
- LLM inference cost/latency unsuitable for production trading.
- No regime parameters for trading signal generation.

**Action**: One-off experiment, not an engine.

---

## 4. Cross-Cutting Implementation Themes

### Theme A: Robustness to Outliers

| Approach | Integration | Effort | Where Documented |
|----------|-------------|--------|------------------|
| Huber-weighted M-step | Modify `_hmm_shared.py` | Low | `docs/research/robust-hmm-emissions.md` §4 |
| MinCovDet covariance | Modify `_hmm_shared.py` | Low-Medium | `docs/research/robust-hmm-emissions.md` §2 |
| Student-t emissions | New engine or `pomegranate` | Low-Medium | `docs/research/robust-hmm-emissions.md` §5 |
| NHSMM Student-t | New engine (PyTorch) | Medium | `docs/research/hmm-developments-comparison.md` §2.3 |

### Theme B: Regime Identity Stability (Label Switching)

| Approach | Integration | Effort | Where Documented |
|----------|-------------|--------|------------------|
| Wasserstein template anchoring | New engine | Medium | arXiv:2603.04441 |
| Improved `_match_states()` | Modify `_hmm_shared.py` | Very Low | Current code |
| Hierarchical matching (state→meta-regime) | New engine (AH-HMM) | Medium | MDPI JRFM 2026 |

### Theme C: Duration Modeling

| Approach | Integration | Effort | Where Documented |
|----------|-------------|--------|------------------|
| `--dwell-bars` (current) | `walk_forward.py` | N/A | ADR-0007 |
| NHSMM explicit durations | New engine | Medium | `docs/research/hmm-developments-comparison.md` §2.3 |
| Batched inference (BR-iHMM) | Not applicable (online) | High | `docs/research/BR-iHMM-analysis.md` §2.2 |

### Theme D: Transition Adaptivity

| Approach | Integration | Effort | Where Documented |
|----------|-------------|--------|------------------|
| AH-HMM meta-regimes | New engine | Medium | MDPI JRFM 2026 |
| NHHMM covariate-dependent transitions | Modify existing engines | Low-Medium | Literature (Filardo 1994) |
| NHSMM context-aware transitions | New engine | Medium | `docs/research/hmm-developments-comparison.md` §2.3 |

---

## 5. Recommended Implementation Roadmap

### Phase 1: Immediate (Weeks 1-2) — Robustness
- **Implement `robust_hmm` engine** with Huber-weighted M-step or MinCovDet
- Can also add `--robust` flag to existing `messina`/`hmm` engines
- Addresses #1 user-visible weakness (outlier fragility)
- Code already exists in `docs/research/robust-hmm-emissions.md`

### Phase 2: Short-term (Weeks 3-5) — Identity Stability
- **Implement `wasserstein` engine** with Wasserstein template anchoring
- Replaces fragile `_match_states()` with principled geometric matching
- Complements existing BIC auto-selection with adaptive complexity
- Directly improves turnover and drawdown metrics

### Phase 3: Medium-term (Weeks 6-10) — Duration + Context
- **Prototype `neural_hsmm` engine** (NHSMM wrapper)
- Provides explicit duration modeling + Student-t emissions + macro-conditioned transitions
- Risk: alpha library — may need forks/patches
- Alternative: Implement `student_t_hmm` with `pomegranate` as lower-risk path

### Phase 4: Long-term (Weeks 11+) — Structural Adaptivity
- **Prototype `ah_hmm` engine** with meta-regime layer
- Partition data by VIX/volatility regime, fit separate HMMs
- Evaluate whether macro-conditioned transitions improve forecasts

---

## 6. New Engine Specification Template

Per ADR-0003, any new engine must:

```python
class NewEngine:
    def __init__(self, ...) -> None:
        ...

    def precompute(self, data: pd.DataFrame) -> pd.DataFrame | None:
        ...

    def classify(
        self, data: pd.DataFrame, prev_means: np.ndarray | None = None
    ) -> ClassifyResult:
        ...  # must return regime (0/1/2), means, posteriors
```

And must produce all 7 top-level outputs:
1. Regime sequence
2. Transition matrix
3. Stationary distribution
4. Persistence diagonal
5. Signal
6. Regime counts
7. Forecasts

Registration in `ENGINE_REGISTRY` in `engine_protocol.py`.

---

## 7. Open Questions for PRD

1. Should `robust_hmm` be a standalone engine or a `--robust` flag on existing engines? (ADR-0003 favors standalone)
2. Should `wasserstein` engine support `n_states='auto'` alongside template anchoring? (Yes — complementary)
3. PyTorch dependency for NHSMM — acceptable or should we prefer `pomegranate` Student-t path?
4. Should AH-HMM meta-regime use VIX threshold (reduced-form) or full joint estimation?
5. What's the target number of engines? 5? 6? (Currently 3, proposal adds 3-4)

---

## 8. Source Index

| Source | Path/URL | Relevance |
|--------|----------|-----------|
| BR-iHMM paper | `docs/research/BR-iHMM-analysis.md` | Theoretical foundation for doubly-robust |
| HMM comparison (5 methods) | `docs/research/hmm-developments-comparison.md` | Baseline comparison |
| Robust emissions guide | `docs/research/robust-hmm-emissions.md` | Ready-to-use code snippets |
| Wasserstein HMM | arXiv:2603.04441 | New — label switching solution |
| Streaming HMM | arXiv:2604.09208 | New — online inference |
| AH-HMM | MDPI JRFM 19(1) 2026 | New — meta-regime transitions |
| Engine protocol | `hmm_futures_analysis/regime/engine_protocol.py` | Contract for new engines |
| Self-containment ADR | `docs/adr/0003-engine-self-containment.md` | Architecture constraint |
| Hysteresis/dwell ADR | `docs/adr/0007-hysteresis-dwell-time-filters.md` | Filtering design |
| BIC selection ADR | `docs/adr/0006-bic-state-count-selection.md` | Auto state count |

---

*Compiled: 2026-05-29*
*Next step: Feed this document to `/PRD` to create a PRD and GitHub issue for new engine implementation.*
