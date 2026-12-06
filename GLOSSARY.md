# HMM Futures Analysis

Regime detection and walk-forward backtesting for the hmm-futures-analysis package.

## Language

**Trade (round trip)**:
A position opened from flat and closed by returning to flat.
_Avoid_: Switch, flip, position change

**Position change**:
A bar in the traded window where the position differs from the previous bar; the first entry from flat counts. Measured by `n_position_changes`.
_Avoid_: Trade, signal change

**Activity**:
The number of position changes an engine produces over the traded window.
_Avoid_: Trade count, switching rate

**Metrics reliability**:
Whether trade-derived metrics (win rate, profit factor) rest on at least ten round trips. Exposed as `metrics_reliable` with an accompanying `metrics_caveat` when unreliable.
_Avoid_: Confidence, certainty

**Regime transition**:
A bar where the classified regime differs from the previous bar, before dwell/hysteresis filtering and across the full series. Exposed as `regime_transitions`.
_Avoid_: Trade, position change

**Path agreement**:
Whether engines classify the same regime bar by bar over the traded window, measured as pooled per-bar Fleiss' kappa.
_Avoid_: Cross-engine agreement, kappa (unqualified)

**End-state agreement**:
Whether engines agree on the single final `current_regime`; the agreement metric superseded by path agreement.
_Avoid_: Path agreement
