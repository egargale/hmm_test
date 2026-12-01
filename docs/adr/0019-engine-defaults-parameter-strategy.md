# Engine default parameters anchored to sweep evidence

Default parameters for the four HMM engines were originally set conservatively (no PCA, high hysteresis). Parameter sweeps across ~10 years of daily data on 4-5 tickers showed that the original defaults were actively harmful on several engines. We now anchor each engine's defaults to the sweep evidence, and make engine configs the single source of truth for defaults rather than CLI flag defaults.

## Changes

| Engine | Parameter | Old default | New default | Evidence |
|---|---|---|---|---|
| `hmm` | `default_hysteresis_delta` | `0.1` | `0.0` | Hysteresis ≥ 0.05 locks to 1 trade; 0.0 enables active trading |
| `messina` | `default_hysteresis_delta` | `0.1` | `0.0` | Same — 1 trade/ticker with any non-zero hysteresis |
| `messina` | `pca_variance` | `None` | `0.95` | Avg Sharpe -0.31 → +0.32; only config with positive avg Sharpe across tickers |
| `robust_hmm` | `default_hysteresis_delta` | `0.1` | `0.0` | Not varied in sweep; 0.0 consistent with hmm/messina evidence |
| `robust_hmm` | `pca_variance` | `None` | `0.90` | Avg Sharpe -0.185 → +0.050; SPY -0.71 → +0.56; ranked #1 out of 12 configs |
| `fshmm` | *(all)* | *(unchanged)* | — | Sweep confirmed defaults near-optimal |
| `hmm` (generic) | `pca_variance` | `None` | `None` | No universal winner; PCA helps specific tickers but hurts others |

CLI defaults for `--dwell-bars` and `--hysteresis` changed from `0` and `0.0` to `"auto"`, which resolves to each engine's `default_dwell_bars` and `default_hysteresis_delta`. Explicit numeric values still override.

## n_states=2 bug fix

The sweep discovered that BIC selecting 2 states caused a crash: `posteriors_all = np.zeros((n, 3))` in `_hmm_pipeline.py` was hardcoded to 3 columns, but 2-state HMMs produced 2-element posteriors. Fixed by always aggregating posteriors to 3 regime buckets (bear/sideways/bull) regardless of `n_states`. Two states now map to bear (lowest mean) and bull (highest mean) with no sideways — a valid regime decomposition for strongly trending assets.

## Unresolved interaction gaps

Sweeps used surgical 1-at-a-time parameter variation due to computational cost (~25s per HMM walk-forward run). Interaction effects between PCA and non-zero hysteresis were not tested. Specifically: robust_hmm with PCA=0.90 + hyst=0.01/0.02 may further improve results. These are future work.

## Sources

- `test_data/eval-results/messina_sweep/HMMMessina_report.md`
- `test_data/eval-results/hmm_sweep/hmm_report.md`
- `test_data/eval-results/fshmm_sweep/fshmm_report.md`
- `test_data/eval-results/robust_hmm_sweep/HMMRobust_report.md`

## Amendment (2026-11-30, issue #123) — fshmm defaults re-anchored

The original `fshmm` row above ("*all* unchanged — sweep confirmed defaults near-optimal") does not hold, for two independent reasons:

- The sweep it cites was committed by this ADR's own anchoring commit, and the behaviour-changing fixes landed **after** it: BIC state selection restricted to the initial training window, plus mid-stream `_n_states_resolved` propagation. The sweep therefore measured a superseded code path.
- The sweep's stated baseline was `dwell_bars=2, hysteresis_delta=0.05`, while the shipped config is `0` / `0.0`. It never measured the configuration that ships.

Re-measured on the 5-ticker statistical panel (SPY, NVDA, BTC, KO, XLE; `min_train=252`; dwell `0`; hysteresis `0.0`; `OMP_NUM_THREADS=1`), median Δ-Sharpe versus buy-and-hold, with fshmm panel wall time measured in the same session:

| pca_variance | saliency | refit | median Δ-Sharpe | median Sharpe | panel s |
|---|---|---|---|---|---|
| `None` | 0.5 | 20 | −1.275 | −0.572 | 320 |
| **`None`** | **0.5** | **50** | **−1.263** | −0.517 | **132** |
| `None` | 0.5 | 100 | −1.307 | −0.448 | 68 |
| `0.90` | 0.5 | 50 | −0.557 | −0.054 | 557 |
| `0.90` | 0.5 | 100 | −1.433 | −0.730 | 315 |
| `0.95` | 0.5 | 50 | −0.356 | +0.409 | 566 |
| `0.95` | 0.5 | 100 | −0.520 | −0.016 | 288 |
| `0.99` | 0.5 | 50 | −1.007 | −0.504 | 580 |
| `0.99` | 0.5 | 100 | −0.736 | +0.122 | 330 |

Cells: `test_data/eval-results/fshmm_reanchor/cells.csv`; sweep: `scripts/fshmm_reanchor_sweep.py`, which derives its baseline from `FSHMMConfig()` so it cannot drift stale against the config again. Every command below is resumable — cells already in the CSV are skipped:

```
OMP_NUM_THREADS=1 python scripts/fshmm_reanchor_sweep.py --wave refit
OMP_NUM_THREADS=1 python scripts/fshmm_reanchor_sweep.py --wave pca --refit 50
OMP_NUM_THREADS=1 python scripts/fshmm_reanchor_sweep.py --wave pca --refit 100
OMP_NUM_THREADS=1 python scripts/fshmm_reanchor_sweep.py --wave saliency --pca 0.95 --refit 100
python scripts/fshmm_reanchor_sweep.py --summary
```

**Adopted:** `default_refit_every` `20` → `50` only. `pca_variance` stays `None` and `saliency_threshold` stays `0.5`. This is a cost re-anchor: fshmm panel wall time falls from 320 s to 132 s with median Δ-Sharpe flat (−1.263 vs −1.275).

**Not adopted, and why:** `pca_variance=0.95` is the strongest skill lever fshmm has — median Δ-Sharpe −0.520 at refit 100, which lifts fshmm off the bottom of the panel — but it breaches the cross-engine agreement floor: Fleiss' kappa fell from −0.0901 to **−0.1265** against `KAPPA_FLOOR = -0.10`, because fshmm's current-regime vote flipped on BTC (bull → bear) and KO (bear → bull). At the one-trade-per-ticker activity level described in issue #124, Δ-Sharpe skill and cross-engine agreement pull in opposite directions, so PCA cannot be adopted until that metric conflict is resolved. The PCA axis is also not monotone: `0.90` at refit 100 scores −1.433, below `BH_DELTA_FLOOR`, while `0.99` scores −0.736 with a higher median Sharpe than `0.95`. Any future adoption needs both floors re-checked, not just the Δ-Sharpe median. The evidence is kept here so the decision can be revisited without re-running the sweep.

**`saliency_threshold` stays `0.5`:** under PCA it is inert — `0.3`/`0.5`/`0.7`/`0.9` produced byte-identical Sharpe on all five tickers, so no component ever falls below the mask threshold. The original sweep's recommendation of `0.7` cannot hold under PCA.

**Also corrected:** `FSHMMEngine`'s constructor defaulted `default_refit_every` to `100` while `FSHMMConfig` said `20`. `resolve_engine` forwards the config value, so the constructor default was only misleading to direct callers and readers. Both are now `50`, pinned by a config-versus-constructor agreement test.
