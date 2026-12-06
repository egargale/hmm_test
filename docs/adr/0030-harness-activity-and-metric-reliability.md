# Harness activity and metric reliability: trades are not activity

**Status**: Accepted
**Date**: 2026-12-06
**Issue**: #124

## Context

After the lookahead and degenerate-downgrade fixes, the 5x5 statistical panel
([[ADR-0027]]) reported one to two trades per ticker for every HMM engine. The
engines had not frozen: hmm/SPY produced ten position flips in the traded
window. `n_trades` counts flat-to-flat round trips, so a strategy that stays
invested while flipping long/short reports a single trade, and win-rate and
profit-factor degenerate into one observation. `walk_forward_backtest` already
computed `metrics_reliable` / `metrics_caveat`, but the serialized pipeline
output dropped both, and the panel asserted no activity floor.

## Decision

1. `n_position_changes` is the activity measure: bars in the traded window
   where the position differs from the previous bar, with the position before
   `min_train` treated as flat (the first entry counts). It is part of the
   walk-forward result and the JSON surface.
2. `n_trades` keeps its round-trip meaning; it is not an activity measure.
3. `metrics_reliable` and `metrics_caveat` are part of the walk-forward JSON
   surface (they were already computed, then dropped by serialization).
4. The panel asserts per-engine median `n_position_changes >= 2` and every
   cell `>= 1`, plus `metrics_reliable == (n_trades >= 10)` and a caveat
   exactly when unreliable. Win-rate and profit-factor stay display-only.

## Considered options

Redefining `n_trades` to count every direction change was rejected: it would
silently change a public metric, win-rate/profit-factor semantics, and the
historical comparability of the reports. Adding a separate activity field
keeps every existing definition intact.

## Consequences

- A frozen engine (zero position changes) and a permanently one-sided engine
  (one change per ticker) now fail the build instead of passing silently.
- Near-frozen cells (robust_hmm BTC/KO and fshmm KO measured one change) still
  pass the per-cell floor; they stay visible in the report and are tracked in
  the follow-up issue on the 2-state downgrade.
- [[ADR-0027]]'s metric definitions and floors (kappa, delta-Sharpe,
  persistence) are unchanged.
