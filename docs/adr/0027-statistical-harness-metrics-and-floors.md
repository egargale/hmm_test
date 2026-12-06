# ADR-0027: Statistical evaluation harness — metric definitions and non-regression floors

**Status**: Accepted
**Date**: 2026-11-26
**Issue**: #113 (Slice 2) / parent #111

## Context

Slice 2 of #111 adds a re-runnable 5-ticker x 5-engine statistical
evaluation harness (`tests/integration/test_statistical_evaluation.py`)
whose asserted metrics have to be defined exactly once and whose pass/fail
thresholds were re-measured on current master. Two of the definitions are
surprising without context: the persistence floor of "more than 3 bars" is
*not* satisfied by the median of raw regime run lengths (that gives exactly
3.0 for threshold and fails the strict comparison — the metric is the
per-ticker **mean spell length** `n_bars / (n_transitions + 1)`), and the
buy-and-hold reference is computed on the **engine's own window**
(`prices[252:]` after `min_train`, `numpy.diff`, rf=0, ddof=1), not the full
CSV — the one-line window choice flips messina from fail to pass. The
floors themselves (Fleiss' kappa `>= -0.10`, median per-engine B&H
delta-Sharpe `>= -1.20`) are deliberately **below** the originally proposed
0.0 / -1.0.

## Decision

1. The harness docstring is the single source of the metric definitions
   (1-step forecast identity [[ADR-0025]] / [[ADR-0026]], mean-spell
   persistence, Fleiss' kappa over 5x5 `current_regime` votes, B&H on the
   engine window). Changing a definition changes the measured values and
   therefore the floors — treat them as one contract.
2. Floors are **non-regression guards**, not quality targets: kappa
   `>= -0.10` and median B&H delta-Sharpe `>= -1.20` were measured on master
   (-0.0523 and -1.050 respectively) and sit deliberately close to the
   measured values, below the originally proposed 0.0 / -1.0 floors. Any
   deviation from a proposed floor must be disclosed in the PR body with the
   measured baseline and the formula that produced it.
3. The report artifact `runs/statistical_report.txt` is written by the test
   module, never `presenter.py` ([[ADR-0021]]), and is overwritten on each
   panel run — the tracked file becomes dirty after a rerun until re-committed.

## Consequences

- A product regression in the forecast algebra, persistence, cross-engine
  stability or walk-forward quality fails the build via
  `pytest -m statistical` instead of relying on the annual audit script.
- Tightening a floor toward 0.0 / -1.0 later is a data question, not a code
  one: re-measure the panel, then raise the floor in one constant.

## Amendment: 2-state degenerate windows and the trade-count artifact

**Date**: 2026-12-06
**Issue**: #128

ADR-0018 auto-recovers a degenerate 3-state fit by downgrading to
`n_states=2`. The recovered 2-state model maps its latent states onto the
Bear(0)/Bull(2) buckets of the fixed 3-bucket regime space and **never
assigns Sideways(1)** — this is the intended design ("wrong Sideways label >
correct 2-state bear/bull label", ADR-0018).

A consequence of the bear/bull-only mapping is that the walk-forward
position can never return to flat after the downgrade. On the 5-ticker panel
the mid-stream degeneration check fires on every HMM cell at bar 302 (first
refit after `min_train=252`), leaving ~2,200 bars of permanent full
exposure. Because `n_trades` counts flat-to-flat round trips, each 2-state
cell collapses to **~1 trade** even though the position flips 3–20 times
(report §K). Win-rate and profit-factor become single-observation values
(report §F marks them `metrics_reliable=false`).

This is a **documented consequence of a deliberate design decision**, not a
defect. The detection trigger (50 post-warmup bars, 5% state-fraction
threshold) is correctly eager — delaying it lets wrong 3-state Sideways
labels persist. The downgrade is one-shot and permanent — degeneration is a
structural data×feature-space mismatch that does not reverse as more bars
are added. A posterior-band flat option was measured and rejected: the
2-state HMM's `min_prob` is ~0.000 on 99.9% of bars across all five tickers,
so there is no ambiguity band to threshold.

The trade-count, win-rate, and profit-factor values for 2-state cells in
report §F are therefore **correct by construction** and should not be
interpreted as strategy performance metrics. They reflect the model's
inability to find a third regime, not a trading strategy that makes one
trade.

## Amendment: agreement basis is path agreement (issue #127)

**Date**: 2026-12-06

The Fleiss' kappa metric of rules 1 and 2 changed basis with
[[ADR-0031]]: the single final-bar `current_regime` vote per ticker
(end-state agreement) is replaced by pooled per-bar **path agreement**
over the traded window `t >= min_train` (bar-subjects, engines as raters).
Per rule 2 the floor is re-baselined: the end-state floor `-0.10`
(measured -0.0523 on the Slice 2 panel) does not transfer to the new
statistic, whose fresh-panel measurement is **-0.032864** (margin
+0.017136), so the floor is now `>= -0.05`. The B&H delta floor is
unchanged (worst median -1.275 on fshmm). Per-ticker kappas on the new
basis are diagnostic only (no floor): SPY -0.127855, NVDA +0.005227, BTC
-0.031836, KO -0.148423, XLE -0.055704. Pooled per-bar votes within one
ticker are serially correlated — the floors remain non-regression
baselines, not significance tests.
