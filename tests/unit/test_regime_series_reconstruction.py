"""Unit tests for the issue #127 path-agreement plumbing.

``reconstruct_regime_series`` rebuilds the per-bar regime-name series from
the full ``regime_transitions`` event list (inverse of
``regime.regime_transitions.extract_transitions``); ``per_bar_vote_counts``
turns per-engine series into per-bar Fleiss vote rows over the traded
window ``t >= min_train``.  Together they define the path-agreement basis —
pooled per-bar Fleiss' kappa — that replaced the single final-bar vote per
ticker (end-state agreement).
"""

import pytest

from hmm_futures_analysis.eval import (
    per_bar_vote_counts,
    reconstruct_regime_series,
)

# 6-bar series: bear x2, bull x3, sideways x1.
SERIES = ["bear", "bear", "bull", "bull", "bull", "sideways"]
TRANSITIONS = [
    {"date": "2024-01-03", "from_regime": "bear", "to_regime": "bull",
     "bar_index": 2},
    {"date": "2024-01-06", "from_regime": "bull", "to_regime": "sideways",
     "bar_index": 5},
]
COUNTS = {"bear": 2, "sideways": 1, "bull": 3}
CURRENT = "sideways"


class TestReconstructRegimeSeries:
    def test_multi_transition_series(self):
        series = reconstruct_regime_series(
            TRANSITIONS, current_regime=CURRENT, regime_counts=COUNTS
        )
        assert series == SERIES

    def test_no_transitions_is_constant(self):
        series = reconstruct_regime_series(
            None, current_regime="bull", regime_counts={"bull": 4}
        )
        assert series == ["bull"] * 4
        assert (
            reconstruct_regime_series(
                [], current_regime="bull", regime_counts={"bull": 4}
            )
            == ["bull"] * 4
        )

    def test_newest_first_input_matches_chronological(self):
        """serialize_pipeline reverses transitions; order must not matter."""
        series = reconstruct_regime_series(
            list(reversed(TRANSITIONS)),
            current_regime=CURRENT,
            regime_counts=COUNTS,
        )
        assert series == SERIES

    def test_single_transition(self):
        series = reconstruct_regime_series(
            [TRANSITIONS[0]], current_regime="bull",
            regime_counts={"bear": 2, "bull": 4},
        )
        assert series == ["bear", "bear", "bull", "bull", "bull", "bull"]

    def test_truncated_transition_list_rejected(self):
        """A limit_transitions-suffixed list must raise, not fabricate."""
        with pytest.raises(ValueError, match="complete"):
            reconstruct_regime_series(
                [TRANSITIONS[1]], current_regime=CURRENT, regime_counts=COUNTS
            )

    def test_counts_disagreement_rejected(self):
        with pytest.raises(ValueError, match="disagree"):
            reconstruct_regime_series(
                None, current_regime="bull", regime_counts=COUNTS
            )

    def test_broken_chain_rejected(self):
        broken = [
            TRANSITIONS[0],
            {"from_regime": "sideways", "to_regime": "bear",
             "bar_index": 4, "date": "x"},
        ]
        with pytest.raises(ValueError, match="chain broken"):
            reconstruct_regime_series(
                broken, current_regime="bear",
                regime_counts={"bear": 3, "bull": 3},
            )

    def test_final_regime_mismatch_rejected(self):
        with pytest.raises(ValueError, match="current_regime"):
            reconstruct_regime_series(
                TRANSITIONS, current_regime="bull", regime_counts=COUNTS
            )

    @pytest.mark.parametrize("bad_bar", [0, 6, -1])
    def test_bar_index_out_of_range_rejected(self, bad_bar):
        bad = [
            {"from_regime": "bear", "to_regime": "bull", "bar_index": 2,
             "date": "x"},
            {"from_regime": "bull", "to_regime": "sideways",
             "bar_index": bad_bar, "date": "x"},
        ]
        with pytest.raises(ValueError, match="bar_index"):
            reconstruct_regime_series(
                bad, current_regime=CURRENT, regime_counts=COUNTS
            )

    def test_duplicate_bar_index_rejected(self):
        bad = TRANSITIONS + [
            {"from_regime": "bull", "to_regime": "bull", "bar_index": 5,
             "date": "x"},
        ]
        with pytest.raises(ValueError, match="duplicate"):
            reconstruct_regime_series(
                bad, current_regime=CURRENT, regime_counts=COUNTS
            )

    def test_unknown_regime_names_rejected(self):
        with pytest.raises(ValueError, match="unknown"):
            reconstruct_regime_series(
                TRANSITIONS, current_regime="trend", regime_counts=COUNTS
            )
        with pytest.raises(ValueError, match="unknown"):
            reconstruct_regime_series(
                [{"from_regime": "bear", "to_regime": "up", "bar_index": 1,
                  "date": "x"}],
                current_regime="bear", regime_counts={"bear": 3},
            )
        with pytest.raises(ValueError, match="unknown"):
            reconstruct_regime_series(
                [{"from_regime": "up", "to_regime": "bear", "bar_index": 1,
                  "date": "x"}],
                current_regime="bear", regime_counts={"bear": 3},
            )

    def test_invalid_regime_counts_rejected(self):
        with pytest.raises(ValueError, match="invalid regime_counts"):
            reconstruct_regime_series(
                None, current_regime="bear", regime_counts={"bear": -1}
            )
        with pytest.raises(ValueError, match="at least one bar"):
            reconstruct_regime_series(
                None, current_regime="bear", regime_counts={}
            )


class TestPerBarVoteCounts:
    def test_window_and_counts(self):
        rows = per_bar_vote_counts(
            {"a": SERIES, "b": ["bear"] * 6}, min_train=2
        )
        # Bars 2..5: (bull,bear), (bull,bear), (bull,bear), (sideways,bear).
        assert rows == [
            [1, 0, 1],
            [1, 0, 1],
            [1, 0, 1],
            [1, 1, 0],
        ]

    def test_default_min_train_includes_all_bars(self):
        rows = per_bar_vote_counts({"a": SERIES})
        assert len(rows) == 6
        assert rows[0] == [1, 0, 0]
        assert rows[-1] == [0, 1, 0]

    def test_unequal_lengths_rejected(self):
        with pytest.raises(ValueError, match="same length"):
            per_bar_vote_counts({"a": SERIES, "b": SERIES[:-1]})

    def test_empty_mapping_rejected(self):
        with pytest.raises(ValueError, match="at least one engine"):
            per_bar_vote_counts({})

    @pytest.mark.parametrize("bad_min_train", [-1, 6, 7])
    def test_min_train_out_of_range_rejected(self, bad_min_train):
        with pytest.raises(ValueError, match="min_train"):
            per_bar_vote_counts({"a": SERIES}, min_train=bad_min_train)

    def test_unknown_regime_name_rejected(self):
        with pytest.raises(ValueError, match="unknown regime name"):
            per_bar_vote_counts({"a": ["bear"] * 5 + ["up"]}, min_train=2)
