# ADR-0031: Path agreement replaces the end-state agreement metric (issue #127)

**Date**: 2026-12-06
**Issue**: egargale/hmm_test#127
**Status**: Accepted

## Context

[[ADR-0027]] defined the cross-engine agreement metric as Fleiss' kappa
over a single final-bar `current_regime` vote per ticker (5 subjects x 5
raters x 3 categories). That is end-state agreement (GLOSSARY.md): one bar
decides per ticker, so the metric is brittle at the end position — 39.4%
of fresh-panel end positions reproduce the `-0.10` floor breach — and any
regime change away from the final bar is invisible. Issue #127 confirmed
the reproduction and specified the replacement basis: pooled per-bar
Fleiss' kappa over the traded window (`t >= min_train`), per-ticker values
-0.128/+0.005/-0.032/-0.148/-0.056 and pooled -0.032864 on the fresh
25-cell panel.

## Decision

The `fleiss_kappa` panel scalar is **path agreement**: pooled per-bar
Fleiss' kappa over the traded window `t >= min_train`, with one Fleiss
subject per bar per ticker, the engines as raters, over bear/sideways/bull.
The per-bar regime-name series is reconstructed from the full
`regime_transitions` event list (sorted by `bar_index`, seeded from the
earliest event's `from_regime`) and validated against `regime_counts` and
`current_regime` — a truncated (`presenter.limit_transitions`) or
otherwise inconsistent event list raises `ValueError` instead of
fabricating a path. Per-ticker kappas are diagnostic only. The final-bar
vote basis is retired as a metric (end-state agreement); the final-bar
regime grid and the `majority` column remain **descriptive only**, never
an ensemble signal (`.out-of-scope/ensemble-engine.md`). Per [[ADR-0027]]
rule 2 the floor is re-baselined from `>= -0.10` to `>= -0.05` (measured
-0.032864, margin +0.017136, disclosed in the PR body). The JSON field
name `fleiss_kappa`, its panel-wide identical value on every row, and the
`null`/`None`-when-undefined contract are unchanged ([[ADR-0028]]).

## Why

- The issue mandates the pooled per-bar basis; it matches the GLOSSARY
  "Path agreement" term and measures agreement over the whole traded
  path, not one arbitrary bar.
- Reconstructing the series from `regime_transitions` + `regime_counts`
  reuses what `pipeline.run()` already emits; no engine, walk-forward, or
  `RegimeEngine` protocol change is needed ([[ADR-0003]], [[ADR-0009]]).
- Fail-loud validation matches the harness convention (undefined kappa
  raises / renders `None`, never coerced to 1.0 or silently skipped), so
  a truncated transition list can never silently fabricate agreement.
- Keeping the `-0.10` floor would leave a deceptively large margin
  calibrated to a *different* statistic; re-baselining to `-0.05`
  preserves the non-regression guard's sensitivity ([[ADR-0027]] rule 2).

## Consequences

- Section H of `runs/statistical_report.txt` shows per-ticker and pooled
  per-bar kappas from the next harness run; the old section-H value
  (-0.0901, end-state) is not comparable to the new basis.
- Per-bar votes within one ticker are serially correlated, so the
  effective sample is smaller than the bar count; floors stay
  non-regression baselines, not significance tests.
- Descriptive final-bar surfaces outside the metric contract
  (`runs/analyze.py`, `scripts/benchmark_engines.py`) keep their own
  final-regime sections; refreshing them is maintainer follow-up
  (`runs/` is a tracked-artifact directory).

## Related

- [[ADR-0027]] — metric definitions and floors (rule 2: floor re-baseline).
- [[ADR-0028]] — `--eval-statistical` surface and report contract.
- [[ADR-0021]] — presenter stays pure; report IO lives in the harness.
- [[ADR-0003]] / [[ADR-0009]] — engine seams untouched by this change.
