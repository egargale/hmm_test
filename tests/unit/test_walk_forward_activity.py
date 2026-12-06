"""Walk-forward activity and metric reliability (issue #124, ADR-0030).

``n_trades`` counts flat-to-flat round trips, so a strategy that flips
long/short while staying invested reports a single trade.  Activity is
measured by ``n_position_changes``: bars where the traded position differs
from the previous bar, with the position before ``min_train`` treated as flat
(the first entry counts).

Trade-derived metrics (win rate, profit factor) are flagged unreliable below
ten round trips; the flag and caveat are part of the result contract.
"""

import numpy as np
import pandas as pd

from hmm_futures_analysis.regime.walk_forward import walk_forward_backtest

MIN_TRAIN = 10
N_BARS = 40
WINDOW = N_BARS - 1 - MIN_TRAIN  # returns length minus warm-up


def _flat_prices(n=N_BARS):
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(100.0, index=dates, name="close")


def _regimes(window_labels):
    """Regime labels of length ``len(prices) - 1``, traded window spelled out."""
    labels = list(window_labels)
    assert len(labels) == WINDOW
    return np.array([1] * MIN_TRAIN + labels, dtype=int)


def _result(window_labels):
    return walk_forward_backtest(
        _flat_prices(), regimes=_regimes(window_labels), min_train=MIN_TRAIN
    )


def test_all_sideways_has_no_activity_and_no_trades():
    result = _result([1] * WINDOW)
    assert result["n_position_changes"] == 0
    assert result["n_trades"] == 0


def test_single_entry_counts_as_one_position_change():
    result = _result([1] * 5 + [2] * (WINDOW - 5))
    assert result["n_position_changes"] == 1
    assert result["n_trades"] == 1


def test_direction_flips_are_position_changes_but_not_trades():
    # flat -> long -> short -> long -> flat
    labels = [1] * 3 + [2] * 5 + [0] * 5 + [2] * 5 + [1] * (WINDOW - 18)
    result = _result(labels)
    assert result["n_position_changes"] == 4
    assert result["n_trades"] == 1


def test_metrics_reliability_flags_thin_trade_samples():
    result = _result([1] * 5 + [2] * (WINDOW - 5))
    assert result["metrics_reliable"] is False
    assert "n_trades=1" in result["metrics_caveat"]


def test_metrics_reliability_passes_ten_trades():
    labels = ([1, 2] * WINDOW)[:WINDOW]
    result = _result(labels)
    assert result["n_trades"] >= 10
    assert result["metrics_reliable"] is True
    assert result["metrics_caveat"] is None


def test_empty_result_reports_zero_activity_and_unreliable():
    prices = _flat_prices(5)
    result = walk_forward_backtest(
        prices, regimes=np.ones(4, dtype=int), min_train=MIN_TRAIN
    )
    assert result["n_position_changes"] == 0
    assert result["metrics_reliable"] is False
    assert result["metrics_caveat"] is not None
