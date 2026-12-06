"""Multi-ticker evaluation harness.

Runs one or more engines against multiple tickers or CSV files and
produces a comparison table (markdown to stderr) or JSON (to stdout).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from tqdm import tqdm

from .data_processing.csv_auto_detect import load_prices
from .presenter import format_eval as _format_eval
from .regime.engine_configs import (
    FSHMMConfig,
    HMMGenericConfig,
    HMMMMessinaConfig,
    RobustHMMConfig,
    ThresholdConfig,
)
from .regime.pipeline import run as pipeline_run

ALL_ENGINES = ("threshold", "messina", "hmm", "robust_hmm", "fshmm")

_ENGINE_CONFIG_DEFAULTS: dict[str, type] = {
    "threshold": ThresholdConfig,
    "messina": HMMMMessinaConfig,
    "hmm": HMMGenericConfig,
    "robust_hmm": RobustHMMConfig,
    "fshmm": FSHMMConfig,
}


# Re-export for backwards compatibility — format_table has moved to presenter.format_eval.
def format_table(results: list[dict[str, Any]]) -> str:
    """Format results as a markdown table.

    .. deprecated::
       Use :func:`presenter.format_eval(results, fmt="table")` instead.
    """
    return _format_eval(results, fmt="table")


def _make_config(engine_name: str) -> object:
    """Create a default engine config for the given engine name."""
    return _ENGINE_CONFIG_DEFAULTS[engine_name]()


def _extract_summary(result: Any, wall_seconds: float) -> dict[str, Any]:
    """Extract evaluation-relevant fields from a PipelineResult."""
    wf = result.walk_forward
    return {
        "ticker": result.source,
        "engine": result.engine,
        "regime": result.current_regime["name"],
        "signal": round(result.signal, 4),
        "sharpe": wf["sharpe"],
        "max_drawdown": wf["max_drawdown"],
        "n_trades": wf["n_trades"],
        "win_rate": wf["win_rate"],
        "profit_factor": wf["profit_factor"],
        "total_return": wf["total_return"],
        "wall_seconds": round(wall_seconds, 3),
    }


def run_eval_csv(
    csv_dir: str,
    engines: tuple[str, ...] = ALL_ENGINES,
    min_train: int = 252,
) -> list[dict[str, Any]]:
    """Run evaluation from a directory of CSV files.

    Each file's stem (without extension) is used as the ticker name.
    Returns a list of summary dicts.
    """
    csv_path = Path(csv_dir)
    if not csv_path.is_dir():
        raise ValueError(f"Not a directory: {csv_dir}")

    csv_files = sorted(csv_path.glob("*.csv"))
    if not csv_files:
        raise ValueError(f"No CSV files found in {csv_dir}")

    results: list[dict[str, Any]] = []
    for csv_file in tqdm(csv_files, desc="CSVs", position=0, leave=True):
        ticker = csv_file.stem
        prices, ohlcv, source = load_prices(csv=str(csv_file))
        for engine_name in tqdm(engines, desc=f"  {ticker}", position=1, leave=False):
            config = _make_config(engine_name)
            t0 = time.monotonic()
            output = pipeline_run(
                prices=prices,
                source=ticker,
                engine_config=config,
                min_train=min_train,
                ohlcv=ohlcv,
            )
            elapsed = time.monotonic() - t0
            results.append(_extract_summary(output, elapsed))

    return results


def run_eval_tickers(
    tickers: tuple[str, ...],
    cache_dir: str | None = None,
    refresh: bool = False,
    no_cache: bool = False,
    engines: tuple[str, ...] = ALL_ENGINES,
    min_train: int = 252,
) -> list[dict[str, Any]]:
    """Run evaluation from yfinance tickers.

    Fetches data, using the disk cache when available, then runs all
    requested engines.
    """
    results: list[dict[str, Any]] = []
    for ticker in tqdm(tickers, desc="Tickers", position=0, leave=True):
        prices, ohlcv, _source = load_prices(
            ticker=ticker,
            cache_dir=cache_dir,
            refresh=refresh,
            no_cache=no_cache,
        )

        for engine_name in tqdm(engines, desc=f"  {ticker}", position=1, leave=False):
            config = _make_config(engine_name)
            t0 = time.monotonic()
            output = pipeline_run(
                prices=prices,
                source=ticker,
                engine_config=config,
                min_train=min_train,
                ohlcv=ohlcv,
            )
            elapsed = time.monotonic() - t0
            results.append(_extract_summary(output, elapsed))

    return results


# Statistical metrics (issue #114, Slice 3) ---------------------------------
#
# The metric *definitions* are pinned by the Slice 2 harness docstring
# (tests/integration/test_statistical_evaluation.py) per ADR-0027.  The
# implementations below are the single code path shared by that harness and
# the --eval-statistical CLI surface (ADR-0028), so the two can never drift.

_CATEGORIES = ("bear", "sideways", "bull")


def fleiss_components(
    counts: list[list[int]],
) -> tuple[float, float, float]:
    """Return ``(p_bar, p_e, kappa)`` for a subjects x categories matrix.

    ``counts[i][j]`` = number of raters assigning subject *i* to category *j*.
    Raises ``ValueError`` when kappa is undefined (fewer than two raters per
    subject, or chance agreement exactly 1) — the Slice 2 harness contract.
    """
    counts_arr = np.asarray(counts, dtype=float)
    if counts_arr.ndim != 2 or counts_arr.size == 0:
        raise ValueError("counts must be a non-empty 2D matrix")
    n_raters = counts_arr.sum(axis=1)
    if not np.all(n_raters == n_raters[0]):
        raise ValueError("each subject must be rated by the same number of raters")
    n = n_raters[0]
    if n < 2:
        raise ValueError("kappa needs at least two raters per subject")

    # Per-subject agreement: (sum_j n_ij^2 - n) / (n*(n-1))
    p_i = (counts_arr**2).sum(axis=1) - n
    p_i = p_i / (n * (n - 1))
    p_bar = float(p_i.mean())

    # Category prevalence across all ratings
    p_cat = counts_arr.sum(axis=0) / (counts_arr.sum())
    p_e = float((p_cat**2).sum())

    if p_e == 1.0:
        raise ValueError("kappa undefined: chance agreement is exactly 1")
    kappa = (p_bar - p_e) / (1.0 - p_e)
    return p_bar, p_e, float(kappa)


def fleiss_kappa(counts_matrix: list[list[int]]) -> float:
    """Fleiss' kappa for a subjects x categories vote-count matrix.

    For path agreement (issue #127) each subject is one bar of one
    ticker's traded window and the 5 engines are the raters over the 3
    categories (bear/sideways/bull).  Raises ``ValueError`` when kappa
    is undefined.
    """
    return fleiss_components(counts_matrix)[2]


def reconstruct_regime_series(
    transitions: Sequence[Mapping[str, Any]] | None,
    *,
    current_regime: str,
    regime_counts: Mapping[str, int],
) -> list[str]:
    """Rebuild the per-bar regime-name series from transition events.

    Inverse of ``regime.regime_transitions.extract_transitions`` for the
    full (untruncated) transition list that ``pipeline.run()`` stores on
    ``PipelineResult.regime_transitions`` and the CLI JSON emits by
    default.  Events may arrive newest-first (``serialize_pipeline``
    reverses them); they are sorted by ``bar_index`` here.

    The series starts at bar 0 with the earliest event's ``from_regime``
    (or ``current_regime`` when there are no events) and every event
    switches the series at its ``bar_index``.  Input is validated, never
    guessed: a broken event chain, an out-of-range ``bar_index``, a final
    segment that disagrees with ``current_regime``, or a reconstructed
    histogram that disagrees with ``regime_counts`` (e.g. a transition
    list truncated by ``presenter.limit_transitions``) raises
    ``ValueError`` instead of fabricating a path (issue #127).
    """
    for name, count in regime_counts.items():
        if name not in _CATEGORIES or not isinstance(count, int) or count < 0:
            raise ValueError(f"invalid regime_counts entry: {name!r}={count!r}")
    n_bars = sum(regime_counts.values())
    if n_bars < 1:
        raise ValueError("regime_counts must cover at least one bar")
    if current_regime not in _CATEGORIES:
        raise ValueError(f"unknown current_regime: {current_regime!r}")

    events = sorted(transitions or [], key=lambda ev: ev["bar_index"])
    starts: list[tuple[int, str]] = [
        (0, events[0]["from_regime"] if events else current_regime)
    ]
    prev_to: str | None = None
    for ev in events:
        try:
            bar = int(ev["bar_index"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid transition bar_index: {ev['bar_index']!r}"
            ) from exc
        if bar < 1 or bar >= n_bars:
            raise ValueError(
                f"transition bar_index {bar} outside 1..{n_bars - 1}"
            )
        if bar == starts[-1][0]:
            raise ValueError(f"duplicate transition bar_index: {bar}")
        for key in ("from_regime", "to_regime"):
            if ev[key] not in _CATEGORIES:
                raise ValueError(
                    f"unknown regime name in transition: {ev[key]!r}"
                )
        if prev_to is not None and ev["from_regime"] != prev_to:
            raise ValueError(
                f"transition chain broken at bar {bar}: "
                f"{ev['from_regime']!r} follows {prev_to!r}"
            )
        starts.append((bar, ev["to_regime"]))
        prev_to = ev["to_regime"]
    if events and prev_to != current_regime:
        raise ValueError(
            f"final segment {prev_to!r} disagrees with "
            f"current_regime {current_regime!r}"
        )

    series: list[str] = []
    for i, (bar, name) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else n_bars
        series.extend([name] * (end - bar))

    counts = {name: series.count(name) for name in _CATEGORIES}
    expected = {name: int(regime_counts.get(name, 0)) for name in _CATEGORIES}
    if counts != expected:
        raise ValueError(
            f"reconstructed regime counts {counts} disagree with "
            f"regime_counts {expected}; the transition list must be the "
            "complete (untruncated) one"
        )
    return series


def per_bar_vote_counts(
    engine_series: Mapping[str, Sequence[str]],
    min_train: int = 0,
) -> list[list[int]]:
    """Per-bar vote-count rows over the traded window ``t >= min_train``.

    One Fleiss subject per bar: row ``t - min_train`` counts, over the
    engines (raters) in *engine_series*, how many labelled bar *t*
    bear/sideways/bull.  This is the path-agreement basis (issue #127):
    every series must have the same length ``n_bars`` with
    ``min_train < n_bars`` and only regime names from ``_CATEGORIES``.
    """
    if not engine_series:
        raise ValueError("engine_series must name at least one engine")
    lengths = {len(series) for series in engine_series.values()}
    if len(lengths) != 1:
        raise ValueError("all engine series must have the same length")
    (n_bars,) = lengths
    if not 0 <= min_train < n_bars:
        raise ValueError(
            f"min_train={min_train} leaves no bars in a {n_bars}-bar series"
        )
    rows = [[0 for _ in _CATEGORIES] for _ in range(n_bars - min_train)]
    for engine, series in engine_series.items():
        for t, name in enumerate(series):
            if name not in _CATEGORIES:
                raise ValueError(
                    f"{engine}: unknown regime name at bar {t}: {name!r}"
                )
            if t >= min_train:
                rows[t - min_train][_CATEGORIES.index(name)] += 1
    return rows


def buy_and_hold_stats(
    prices: np.ndarray, min_train: int = 252
) -> dict[str, float]:
    """Buy-and-hold Sharpe / return / max drawdown on the engine window.

    Metrics use the engine's own window (``prices[min_train:]``): return is
    measured vs the first point of that window; rf=0 in all Sharpe ratios;
    vol uses sample std (ddof=1); annualisation is ``sqrt(252)``; max
    drawdown is running peak-to-trough on the window.  (ADR-0027.)
    """
    px = np.asarray(prices, dtype=float)[min_train:]
    if px.size < 2:
        raise ValueError(
            "buy_and_hold_stats needs >= 2 prices after "
            f"min_train={min_train}, got {px.size}"
        )
    rets = np.diff(px) / px[:-1]
    # Flat window → undefined Sharpe; report 0.0 (same convention as
    # calculate_sharpe_ratio) so downstream JSON stays finite.
    std = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    sharpe = float(np.mean(rets) / std * np.sqrt(252)) if std > 0 else 0.0
    return {
        "sharpe": sharpe,
        "total_return": float(px[-1] / px[0] - 1),
        "max_drawdown": float(np.min(px / np.maximum.accumulate(px) - 1)),
    }


def _statistical_fixture_csv(ticker: str) -> Path | None:
    """Resolve *ticker* to a committed ``test_data/<TICKER>.csv`` fixture.

    Statistical mode is defined on the Slice 2 harness data, so a committed
    fixture wins over the yfinance path.  Search order: ``./test_data``
    (working directory, as the harness maps it on a clean clone), then the
    repository root next to this package.  ``None`` means "no fixture" and
    the caller falls back to the ticker path (ADR-0004).
    """
    if Path(ticker).name != ticker:
        return None
    repo_root = Path(__file__).resolve().parent.parent
    for root in (Path.cwd() / "test_data", repo_root / "test_data"):
        candidate = root / f"{ticker}.csv"
        if candidate.is_file():
            return candidate
    return None


def run_eval_statistical(
    tickers: tuple[str, ...],
    engines: tuple[str, ...] = ALL_ENGINES,
    min_train: int = 252,
    cache_dir: str | None = None,
    refresh: bool = False,
    no_cache: bool = False,
) -> list[dict[str, Any]]:
    """Run the statistical evaluation panel (issue #114, Slice 3).

    Same row shape as :func:`run_eval_tickers`, plus two fields per row:

    - ``fleiss_kappa`` — single panel-wide float (identical on every row):
      path agreement — pooled per-bar Fleiss' kappa over the traded
      window ``t >= min_train`` with the engines as raters (issue #127,
      ADR-0027); ``None`` when undefined (fewer than two engines, or
      chance agreement 1).
    - ``bnh_delta`` — engine walk-forward Sharpe minus the buy-and-hold
      Sharpe on the engine window ``prices[min_train:]`` (ADR-0027).
      ``None`` when either Sharpe is undefined (window too short, or the
      engine produced no trades).

    ``pipeline_run`` is invoked with the CLI single-run filter defaults
    (``dwell_bars="auto"``, ``hysteresis_delta="auto"``) so the row values,
    regime paths and ``bnh_delta`` match the Slice 2 harness cells (ADR-0028).

    Each ticker resolves against committed ``test_data/<TICKER>.csv``
    fixtures first, falling back to the yfinance ticker path.
    """
    tickers = tuple(tickers)
    engines = tuple(engines)
    results: list[dict[str, Any]] = []
    bar_counts: dict[str, list[list[int]]] = {}
    for ticker in tqdm(tickers, desc="Tickers", position=0, leave=True):
        fixture = _statistical_fixture_csv(ticker)
        if fixture is not None:
            prices, ohlcv, _source = load_prices(csv=str(fixture))
        else:
            prices, ohlcv, _source = load_prices(
                ticker=ticker,
                cache_dir=cache_dir,
                refresh=refresh,
                no_cache=no_cache,
            )
        try:
            bh_sharpe: float | None = buy_and_hold_stats(
                prices.to_numpy(), min_train=min_train
            )["sharpe"]
        except ValueError:
            bh_sharpe = None  # window too short — delta stays None

        series_by_engine: dict[str, list[str]] = {}
        for engine_name in tqdm(engines, desc=f"  {ticker}", position=1, leave=False):
            config = _make_config(engine_name)
            t0 = time.monotonic()
            output = pipeline_run(
                prices=prices,
                source=ticker,
                engine_config=config,
                min_train=min_train,
                ohlcv=ohlcv,
                dwell_bars="auto",
                hysteresis_delta="auto",
            )
            elapsed = time.monotonic() - t0
            row = _extract_summary(output, elapsed)
            row["bnh_delta"] = (
                row["sharpe"] - bh_sharpe
                if bh_sharpe is not None and row["sharpe"] is not None
                else None
            )
            results.append(row)
            series_by_engine[engine_name] = reconstruct_regime_series(
                output.regime_transitions,
                current_regime=output.current_regime["name"],
                regime_counts=output.regime_counts,
            )
        bar_counts[ticker] = per_bar_vote_counts(
            series_by_engine, min_train=min_train
        )

    # Panel-wide path agreement (issue #127): pooled per-bar Fleiss'
    # kappa over the traded window — one Fleiss subject per bar per
    # ticker, the engines as raters.  The single final-bar vote per
    # ticker is no longer the agreement basis.  Undefined kappa -> None.
    pooled = [row for ticker in tickers for row in bar_counts[ticker]]
    try:
        kappa: float | None = fleiss_kappa(pooled)
    except ValueError:
        kappa = None
    for row in results:
        row["fleiss_kappa"] = kappa

    return results
