"""Conformal regime calibration via Adaptive Conformal Inference (issue #126).

Opt-in, engine-agnostic post-processing layer that turns per-bar regime
scores into distribution-free **next-bar regime prediction sets**, calibrated
online with Adaptive Conformal Inference (ACI, Gibbs & Candès 2021).
HMM-family engines supply posteriors (LAC score ``1 - p``); the threshold
engine's rolling-return margin is scored by distance to the classification
intervals (Option A, ADR-0029). No engine internals are read or modified
(ADR-0003); the layer mirrors the ``duration_forecast`` opt-in pattern
(ADR-0015). Numpy only — no new dependencies.

Index/alignment convention (returns space, ``n = len(returns) = len(regimes)``):

- At bar ``t in [start, n-2]`` a set ``C_t`` is built from the score row at
  ``t``; the realized label is ``y_{t+1} = regimes[t+1]``;
  ``err_t = 1{y_{t+1} not in C_t}`` and
  ``alpha_{t+1} = clip(alpha_t + gamma * (alpha_mis - err_t))``.
- The threshold ``q_t`` used at bar ``t`` comes **only** from scores and
  errors of bars ``< t`` — bias-free online conformal sequencing by
  construction.
- ``start = max(min_train, window)`` covers both the HMM posterior warmup and
  the threshold rolling warmup.
- The final prediction set is ``C_{n-1}``, built from the last score row and
  the ACI state after bar ``n-2`` — it targets the regime one bar beyond the
  data.

Coverage is measured against the **engine's own next-bar label**, not external
ground truth, and ACI guarantees it in the long run (window average), not per
bar. Mean set size is reported alongside so the number is not over-read as
accuracy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pandas is only touched through the Series API
    import pandas as pd

_STATE_NAMES = ("bear", "sideways", "bull")

# Clipping keeps the quantile level in (0, 1) (Lemma 4.1 of Gibbs & Candès
# gives alpha_t in [-gamma, 1 + gamma]; we clip tighter for numeric safety).
_ALPHA_MIN = 0.001
_ALPHA_MAX = 0.999


def _empirical_quantile(buffer: np.ndarray, level: float) -> float:
    """Finite-sample-corrected empirical quantile of *buffer* at *level*.

    The requested level is corrected to ``ceil((n_b + 1) * level) / n_b``
    (clipped to 1) and evaluated with ``np.quantile(..., method="higher")``,
    so the set rule ``S <= q_t`` is a valid finite-sample conformal
    threshold. An empty buffer yields ``-inf``: the set degenerates to the
    argmin class (first bar of the calibration window).
    """
    n_b = buffer.shape[0]
    if n_b == 0:
        return -np.inf
    corrected = min(1.0, float(np.ceil((n_b + 1) * level)) / n_b)
    return float(np.quantile(buffer, corrected, method="higher"))


def run_aci(
    score_rows: np.ndarray,
    labels: np.ndarray,
    *,
    alpha_mis: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run ACI over a score stream (pure core, unit-testable).

    Parameters
    ----------
    score_rows : np.ndarray
        ``(T, 3)`` nonconformity scores per candidate regime, one row per bar.
    labels : np.ndarray
        Realized regime index for the NEXT bar (``y_{t+1}``) at each row.
        ``labels[T-1]`` is never read, so passing a length ``T-1`` shifted
        array (``regimes[1:]``) is idiomatic.
    alpha_mis : float
        Target miscoverage rate ``1 - coverage``, in ``(0, 1)``.
    gamma : float
        ACI adaptation step size, in ``(0, 1]``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``(sets_mask (T, 3) bool, q_t (T,), alpha_t (T,), err (T-1,))``.
        ``err[t]`` is the miscoverage flag for the set emitted at bar ``t``
        against ``labels[t]``; the last bar has no realized label and emits
        no error.
    """
    T = score_rows.shape[0]
    n_classes = score_rows.shape[1]
    sets_mask = np.zeros((T, n_classes), dtype=bool)
    q_t = np.full(T, np.nan)
    alpha_t = np.full(T, np.nan)
    err = np.zeros(max(T - 1, 0), dtype=float)

    alpha = alpha_mis
    buffer: list[float] = []
    for t in range(T):
        alpha_t[t] = alpha
        q = _empirical_quantile(np.asarray(buffer, dtype=float), 1.0 - alpha)
        q_t[t] = q
        row = score_rows[t]
        sets_mask[t] = row <= q
        # Argmin union forbids the empty set (LAC rows can score every class
        # above the threshold); for LAC scores argmin == argmax posterior.
        sets_mask[t, int(np.argmin(row))] = True
        if t < T - 1:
            y = int(labels[t])
            err[t] = 0.0 if sets_mask[t, y] else 1.0
            alpha = float(
                np.clip(
                    alpha + gamma * (alpha_mis - err[t]),
                    _ALPHA_MIN,
                    _ALPHA_MAX,
                )
            )
            # The buffered score is the score of the realized label:
            # S_t = score_rows[t][y_{t+1}].
            buffer.append(float(score_rows[t][y]))
    return sets_mask, q_t, alpha_t, err


def _lac_scores(posteriors: np.ndarray) -> np.ndarray:
    """LAC (least-ambiguous-set) scores: ``S_t(y) = 1 - p_t(y)``."""
    return 1.0 - np.asarray(posteriors, dtype=float)


def _threshold_margin_scores(
    returns: "pd.Series", window: int, threshold: float
) -> np.ndarray:
    """Distance-to-interval scores for the threshold engine (Option A).

    ``m_t = returns.rolling(window).sum()``. The intervals **must** match
    ``classify_regimes`` (markov_chain.py, strict comparisons):

    - bull  <=> ``m > +theta``  -> ``S(bull) = max(0, theta - m)``
      (distance to ``(theta, inf)``)
    - bear  <=> ``m < -theta``  -> ``S(bear) = max(0, m + theta)``
      (distance to ``(-inf, -theta)``)
    - side  <=> otherwise       -> ``S(side) = max(0, |m| - theta)``
      (distance to ``[-theta, theta]``)

    The realized class always scores 0, and ``S(side)`` is the median score
    (``S_side <= max(S_bear, S_bull)`` elementwise), so threshold sets are
    contiguous for this ordered statistic. Returns ``(n, 3)`` in
    ``(bear, sideways, bull)`` order.
    """
    m = returns.rolling(window=window).sum().to_numpy(dtype=float)
    theta = float(threshold)
    bear = np.maximum(0.0, m + theta)
    side = np.maximum(0.0, np.abs(m) - theta)
    bull = np.maximum(0.0, theta - m)
    scores = np.column_stack([bear, side, bull])
    # Warmup bars (margin NaN, ``classify_regimes`` defaults them to
    # sideways): no information -> every class admissible (score 0). These
    # bars sit before ``start >= window`` and never enter the ACI window.
    scores[np.isnan(m)] = 0.0
    return scores


def conformal_regime_sets(
    regimes: np.ndarray,
    posteriors: np.ndarray | None,
    *,
    returns: "pd.Series | None" = None,
    engine_name: str = "",
    window: int = 20,
    threshold: float = 0.05,
    min_train: int = 252,
    coverage: float = 0.9,
    gamma: float = 0.01,
    state_names: tuple[str, ...] = _STATE_NAMES,
) -> dict | None:
    """Calibrate next-bar regime prediction sets with ACI.

    Dispatch: ``posteriors is not None`` -> LAC scores; else ``returns`` ->
    threshold margin scores; else ``None`` (documented no-op fallback — the
    caller emits the warning). ``engine_name`` is reserved for future score
    variants and is not used for dispatch.

    Parameters
    ----------
    regimes : np.ndarray
        Regime sequence (values 0, 1, 2) from any engine, length ``n``.
    posteriors : np.ndarray | None
        ``(n, 3)`` posterior rows (HMM engines) or ``None`` (threshold).
    returns : pd.Series | None
        Returns series (length ``n``) for the threshold score. The rolling
        statistic is re-derived here from public data, not engine internals.
    window, threshold : int, float
        Threshold-engine config (public ``ThresholdConfig`` fields).
    min_train : int
        Walk-forward warmup; ``start = max(min_train, window)``.
    coverage : float
        Target coverage in ``(0, 1)`` (the CLI's ``--conformal-alpha``).
        The internal ACI miscoverage rate is ``1 - coverage``.
    gamma : float
        ACI step size in ``(0, 1]``.
    state_names : tuple[str, ...]
        Labels for regime indices (index order: bear, sideways, bull).

    Returns
    -------
    dict | None
        The JSON block (keys pinned by ADR-0029): ``method``, ``score``,
        ``target_coverage``, ``alpha_miscoverage``, ``gamma``,
        ``prediction_set`` (final set for the bar beyond the data),
        ``score_threshold`` (final ``q_{n-1}``), ``probability_threshold``
        (``1 - q_{n-1}``, LAC path only, else ``None``), ``alpha_t`` (final
        adapted miscoverage level), ``empirical_coverage``
        (``1 - mean(err)`` over ``[start, n-2]``), ``mean_set_size`` (mean
        set cardinality over ``[start, n-1]``, final set included), and
        ``n_calibration_bars`` (``n - 1 - start``).
        ``None`` when there is no score source or when
        ``n - start < 2`` (no evaluable bars).

    Raises
    ------
    ValueError
        If ``coverage`` is not in ``(0, 1)``, ``gamma`` is not in ``(0, 1]``,
        or ``posteriors``/``returns`` lengths do not match ``regimes``.
    """
    if not 0.0 < coverage < 1.0:
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    if not 0.0 < gamma <= 1.0:
        raise ValueError(f"gamma must be in (0, 1], got {gamma}")

    regimes_arr = np.asarray(regimes)
    n = regimes_arr.shape[0]

    if posteriors is not None:
        scores = _lac_scores(posteriors)
        if scores.ndim != 2 or scores.shape != (n, len(state_names)):
            raise ValueError(
                f"posteriors must have shape ({n}, {len(state_names)}), "
                f"got {scores.shape}"
            )
        method = "aci_lac"
        score_name = "one_minus_probability"
    elif returns is not None:
        if len(returns) != n:
            raise ValueError(f"returns must have length {n}, got {len(returns)}")
        scores = _threshold_margin_scores(returns, window, threshold)
        method = "aci_threshold_margin"
        score_name = "distance_to_interval"
    else:
        # Documented no-op fallback: no posteriors and no threshold score.
        return None

    start = max(int(min_train), int(window))
    if n - start < 2:
        return None

    alpha_mis = 1.0 - coverage
    sets_mask, q_t, alpha_t, err = run_aci(
        scores[start:],
        regimes_arr[start + 1 :],
        alpha_mis=alpha_mis,
        gamma=gamma,
    )

    q_final = float(q_t[-1])
    probability_threshold = round(1.0 - q_final, 4) if method == "aci_lac" else None
    return {
        "method": method,
        "score": score_name,
        "target_coverage": round(float(coverage), 4),
        "alpha_miscoverage": round(float(alpha_mis), 4),
        "gamma": round(float(gamma), 4),
        "prediction_set": [
            state_names[i] for i in range(len(state_names)) if sets_mask[-1, i]
        ],
        "score_threshold": round(q_final, 4),
        "probability_threshold": probability_threshold,
        "alpha_t": round(float(alpha_t[-1]), 4),
        "empirical_coverage": round(float(1.0 - np.mean(err)), 4),
        "mean_set_size": round(float(np.mean(sets_mask.sum(axis=1))), 4),
        "n_calibration_bars": int(err.shape[0]),
    }
