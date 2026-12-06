"""Tests for conformal regime calibration via ACI (issue #126, ADR-0029).

Covers the pure ACI core (update rule, quantile construction, bias-free
sequencing), both score builders (LAC and threshold margin), the public
wrapper's output contract, and the presenter/serialization seam.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from hmm_futures_analysis.regime.conformal import (
    _empirical_quantile,
    _lac_scores,
    _threshold_margin_scores,
    conformal_regime_sets,
    run_aci,
)
from hmm_futures_analysis.regime.markov_chain import classify_regimes


# ── ACI core ─────────────────────────────────────────────────────────


class TestAciUpdateRule:
    """alpha_{t+1} = alpha_t + gamma * (alpha_mis - err_t), clipped."""

    def test_miscoverage_raises_alpha_drops(self):
        """err=1 -> alpha decreases; clipped at the 0.001 floor."""
        scores = np.array(
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=float
        )
        labels = np.array([1, 1, 1])  # realized class never the argmin (0)

        sets_mask, q_t, alpha_t, err = run_aci(scores, labels, alpha_mis=0.1, gamma=0.5)

        np.testing.assert_array_equal(err, [1.0, 0.0])
        # t0: alpha=0.1, err=1 -> 0.1 + 0.5*(0.1-1) = -0.35 -> clipped 0.001
        # t1: alpha=0.001, err=0 -> 0.001 + 0.5*(0.1-0) = 0.051
        np.testing.assert_allclose(alpha_t, [0.1, 0.001, 0.051])
        # t0: empty buffer -> q = -inf, set = {argmin} = {0} only
        assert q_t[0] == -np.inf
        np.testing.assert_array_equal(sets_mask[0], [True, False, False])
        # t1: q=1.0 (single-element buffer at level 0.999) -> full set
        assert q_t[1] == 1.0
        np.testing.assert_array_equal(sets_mask[1], [True, True, True])

    def test_covered_bar_raises_alpha(self):
        """err=0 -> alpha increases by gamma * alpha_mis."""
        scores = np.array(
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=float
        )
        labels = np.array([0, 0, 0])  # argmin covers every label

        _, _, alpha_t, err = run_aci(scores, labels, alpha_mis=0.1, gamma=0.5)

        np.testing.assert_array_equal(err, [0.0, 0.0])
        np.testing.assert_allclose(alpha_t, [0.1, 0.15, 0.2])

    def test_upper_clip_at_0_999(self):
        """Repeated coverage pushes alpha up to the 0.999 ceiling."""
        scores = np.array(
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=float
        )
        labels = np.array([0, 0, 0])

        _, _, alpha_t, _ = run_aci(scores, labels, alpha_mis=0.9, gamma=0.5)

        # t0: err=0 -> 0.9 + 0.5*0.9 = 1.35 -> clipped 0.999
        assert alpha_t[1] == 0.999
        assert alpha_t[2] == 0.999


class TestEmpiricalQuantile:
    """Finite-sample-corrected level: ceil((n_b+1)*(1-alpha))/n_b."""

    def test_finite_sample_correction_clips_to_one(self):
        """level 0.95 on 4 points -> ceil(5*0.95)/4 = 5/4 -> clipped to 1."""
        buffer = np.array([0.1, 0.4, 0.6, 0.9])
        q = _empirical_quantile(buffer, 0.95)
        assert q == 0.9  # quantile at level 1.0 = max

    def test_corrected_level_and_higher_method(self):
        """level 0.4 on 4 points -> ceil(5*0.4)/4 = 0.5 -> 0.6 (higher)."""
        buffer = np.array([0.1, 0.4, 0.6, 0.9])
        q = _empirical_quantile(buffer, 0.4)
        # np.quantile(0.5, method="higher") = X[ceil(0.5 * 3)] = X[2]
        assert q == 0.6

    def test_small_level_returns_second_smallest(self):
        """Tiny level -> corrected 1/n_b -> ceil((n_b-1)/n_b) -> X[1]."""
        buffer = np.array([0.1, 0.4, 0.6, 0.9])
        assert _empirical_quantile(buffer, 0.001) == 0.4

    def test_empty_buffer_returns_neg_inf(self):
        """Empty buffer -> -inf so the set degenerates to {argmin}."""
        assert _empirical_quantile(np.array([]), 0.9) == -np.inf


def _moderately_sharp_stream(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """IID moderately sharp score rows with labels drawn from the rows.

    Each row favors one class with probability f ~ U(0.75, 0.95); the label
    is drawn from the row distribution, so rows are calibrated-ish. Scores
    are LAC (1 - p).
    """
    rng = np.random.default_rng(seed)
    f = rng.uniform(0.75, 0.95, n)
    favored = rng.integers(0, 3, n)
    rows = np.empty((n, 3))
    for t in range(n):
        row = (1.0 - f[t]) / 2.0 * np.ones(3)
        row[favored[t]] = f[t]
        rows[t] = row
    labels = np.array([rng.choice(3, p=rows[t]) for t in range(n)])
    return 1.0 - rows, labels


class TestCoverageOnSyntheticData:
    """Long-run coverage converges to 1 - alpha_mis; sane set sizes."""

    def test_empirical_coverage_and_set_size(self):
        """N=2000 iid rows -> coverage ~0.9 and mean set size in 1.0-1.6."""
        scores, labels = _moderately_sharp_stream(2000, seed=42)
        sets_mask, _, _, err = run_aci(scores, labels, alpha_mis=0.1, gamma=0.01)

        coverage = 1.0 - err.mean()
        mean_size = sets_mask.sum(axis=1).mean()

        assert abs(coverage - 0.9) < 0.03, f"coverage={coverage:.4f}"
        assert 1.0 <= mean_size < 1.6, f"mean set size={mean_size:.3f}"

    def test_final_bar_emits_no_error(self):
        """err has T-1 entries: the last set targets the bar beyond data."""
        scores, labels = _moderately_sharp_stream(50, seed=1)
        sets_mask, _, _, err = run_aci(scores, labels, alpha_mis=0.1, gamma=0.01)
        assert sets_mask.shape == (50, 3)
        assert err.shape == (49,)


class TestBiasFreedom:
    """Calibration at t uses only bars < t (issue AC: bias-freedom)."""

    def test_truncation_invariance(self):
        """Removing bars >= k cannot change sets/q/alpha for bars < k."""
        rng = np.random.default_rng(3)
        scores = rng.random((60, 3))
        labels = rng.integers(0, 3, 60)

        full = run_aci(scores, labels, alpha_mis=0.1, gamma=0.01)
        k = 30
        trunc = run_aci(scores[:k], labels[:k], alpha_mis=0.1, gamma=0.01)

        np.testing.assert_array_equal(full[0][:k], trunc[0])
        np.testing.assert_array_equal(full[1][:k], trunc[1])
        np.testing.assert_array_equal(full[2][:k], trunc[2])
        np.testing.assert_array_equal(full[3][: k - 1], trunc[3])

    def test_label_shift_is_next_bar_not_current(self):
        """err_t is scored against labels[t] = y_{t+1}, not the row's argmin.

        A self-label alignment (comparing the set against its own argmin
        class) would trivially give coverage 1.0 with singleton argmax sets.
        Here the realized label never equals the argmin class on the first
        bar, so err_0 must be 1 — proving the shifted label is consumed.
        """
        scores = np.array(
            [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=float
        )
        labels = np.array([1, 1, 1])

        sets_mask, _, _, err = run_aci(scores, labels, alpha_mis=0.1, gamma=0.5)

        # First set is {argmin}={0}; realized label is 1 -> miss.
        assert err[0] == 1.0
        # The degenerate self-label alignment would report err[0]=0 and
        # coverage 1.0; the shifted-label implementation reports 2/3.
        assert 1.0 - err.mean() < 1.0
        assert sets_mask[0, 0] and not sets_mask[0, 1]


# ── Score builders ───────────────────────────────────────────────────


class TestLacScores:
    def test_lac_scores_one_minus_probability(self):
        posteriors = np.array([[0.1, 0.3, 0.6], [0.8, 0.1, 0.1]])
        np.testing.assert_allclose(
            _lac_scores(posteriors),
            [[0.9, 0.7, 0.4], [0.2, 0.9, 0.9]],
        )


class TestThresholdMarginScores:
    """Option A: distance-to-interval re-derivation pins classify_regimes."""

    RETURNS = pd.Series(
        [0.01, 0.01, -0.01, -0.01, 0.02, -0.02, 0.03, -0.03, 0.0, 0.005]
    )
    WINDOW = 2
    THRESHOLD = 0.02

    def test_rederived_regime_map_equals_classify_regimes(self):
        """Score-derived classes == classify_regimes on every bar.

        The fixture includes exact boundary hits (rolling sums of +0.02 and
        -0.02, i.e. m == +-threshold): classify_regimes uses strict
        comparisons, so those bars are sideways — the score map must agree
        (the research note's inclusive-interval notation would fail here).
        """
        scores = _threshold_margin_scores(self.RETURNS, self.WINDOW, self.THRESHOLD)
        # Side-first map: side wins on [-theta, theta] (the strict-comparison
        # else-branch), bull/bear win strictly outside.
        derived = np.where(scores[:, 1] == 0, 1, np.where(scores[:, 2] == 0, 2, 0))
        ref = classify_regimes(
            self.RETURNS, window=self.WINDOW, threshold=self.THRESHOLD
        )
        np.testing.assert_array_equal(derived, ref)

    def test_realized_class_scores_zero(self):
        """The realized class always sits at distance 0 from its interval."""
        scores = _threshold_margin_scores(self.RETURNS, self.WINDOW, self.THRESHOLD)
        ref = classify_regimes(
            self.RETURNS, window=self.WINDOW, threshold=self.THRESHOLD
        )
        realized = scores[np.arange(len(ref)), ref]
        np.testing.assert_allclose(realized, 0.0)

    def test_sets_are_contiguous(self):
        """Side score is the median: {bear, bull} without side is impossible."""
        scores = _threshold_margin_scores(self.RETURNS, self.WINDOW, self.THRESHOLD)
        assert np.all(scores[:, 1] <= np.maximum(scores[:, 0], scores[:, 2]))

    def test_warmup_bars_all_classes_admissible(self):
        """NaN margins (before the rolling window) score 0 for every class."""
        scores = _threshold_margin_scores(self.RETURNS, self.WINDOW, self.THRESHOLD)
        np.testing.assert_allclose(scores[0], [0.0, 0.0, 0.0])


# ── Public wrapper ───────────────────────────────────────────────────


def _synthetic_lac_inputs(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    posteriors = rng.dirichlet([2, 2, 2], size=n)
    regimes = np.array([rng.choice(3, p=p) for p in posteriors])
    return regimes, posteriors


class TestConformalRegimeSetsOutput:
    """Public wrapper: dispatch, block keys, guards."""

    def test_lac_path_returns_all_block_keys(self):
        regimes, posteriors = _synthetic_lac_inputs()
        block = conformal_regime_sets(regimes, posteriors, min_train=100)
        assert block is not None
        assert set(block) == {
            "method",
            "score",
            "target_coverage",
            "alpha_miscoverage",
            "gamma",
            "prediction_set",
            "score_threshold",
            "probability_threshold",
            "alpha_t",
            "empirical_coverage",
            "mean_set_size",
            "n_calibration_bars",
        }
        assert block["method"] == "aci_lac"
        assert block["score"] == "one_minus_probability"
        assert block["target_coverage"] == 0.9
        assert block["alpha_miscoverage"] == 0.1
        assert block["gamma"] == 0.01
        assert 1 <= len(block["prediction_set"]) <= 3
        assert set(block["prediction_set"]) <= {"bear", "sideways", "bull"}
        assert block["probability_threshold"] == round(
            1.0 - block["score_threshold"], 4
        )
        assert 0.001 <= block["alpha_t"] <= 0.999
        assert 0.0 <= block["empirical_coverage"] <= 1.0
        assert block["mean_set_size"] >= 1.0
        # n=300, start=max(100, 20)=100 -> calibration bars = 300-1-100
        assert block["n_calibration_bars"] == 199

    def test_threshold_path_no_probability_threshold(self):
        rng = np.random.default_rng(5)
        n = 400
        returns = pd.Series(rng.normal(0.0, 0.02, n))
        regimes = classify_regimes(returns, window=20, threshold=0.05)
        block = conformal_regime_sets(
            regimes,
            None,
            returns=returns,
            window=20,
            threshold=0.05,
            min_train=252,
        )
        assert block is not None
        assert block["method"] == "aci_threshold_margin"
        assert block["score"] == "distance_to_interval"
        assert block["probability_threshold"] is None

    def test_returns_none_without_score_source(self):
        regimes = np.array([0, 1, 0, 1, 0])
        assert conformal_regime_sets(regimes, None) is None

    def test_returns_none_on_too_short_input(self):
        regimes = np.ones(30, dtype=int)
        posteriors = np.full((30, 3), 1.0 / 3.0)
        assert conformal_regime_sets(regimes, posteriors, min_train=29) is None

    def test_invalid_coverage_raises(self):
        regimes = np.zeros(50, dtype=int)
        posteriors = np.full((50, 3), 1.0 / 3.0)
        for bad in (0.0, 1.0, -0.1, 1.5):
            with pytest.raises(ValueError, match="coverage"):
                conformal_regime_sets(regimes, posteriors, coverage=bad)

    def test_invalid_gamma_raises(self):
        regimes = np.zeros(50, dtype=int)
        posteriors = np.full((50, 3), 1.0 / 3.0)
        for bad in (0.0, -0.5, 1.5):
            with pytest.raises(ValueError, match="gamma"):
                conformal_regime_sets(regimes, posteriors, gamma=bad)

    def test_posterior_shape_mismatch_raises(self):
        regimes = np.zeros(50, dtype=int)
        with pytest.raises(ValueError, match="posteriors"):
            conformal_regime_sets(regimes, np.zeros((10, 3)))


class TestConformalCliValidation:
    """Parser validation for the conformal flags (mirrors test_signal_sizing)."""

    def test_cli_alpha_requires_conformal(self, btc_csv):
        from tests.conftest import run_regime

        result = run_regime("--csv", btc_csv, "--conformal-alpha", "0.8", "--json")
        assert result.returncode == 2
        assert "--conformal-alpha requires --conformal" in result.stderr

    def test_cli_explicit_default_alpha_still_requires_conformal(self, btc_csv):
        """Passing the default value explicitly is still 'the user asked for it'."""
        from tests.conftest import run_regime

        result = run_regime("--csv", btc_csv, "--conformal-alpha", "0.9", "--json")
        assert result.returncode == 2
        assert "--conformal-alpha requires --conformal" in result.stderr

    def test_cli_explicit_default_gamma_still_requires_conformal(self, btc_csv):
        from tests.conftest import run_regime

        result = run_regime("--csv", btc_csv, "--conformal-gamma", "0.01", "--json")
        assert result.returncode == 2
        assert "--conformal-gamma requires --conformal" in result.stderr

    def test_cli_rejects_conformal_in_eval_mode(self):
        from tests.conftest import run_regime

        result = run_regime(
            "--eval-csv", "test_data", "--eval-engines", "threshold", "--conformal"
        )
        assert result.returncode == 2
        assert "conformal calibration is not supported in eval mode" in result.stderr


class TestWrapperLabelShiftAlignment:
    """The wrapper's label shift (``regimes[start+1:]``) is pinned end-to-end.

    A self-aligned regression (``regimes[start:]``) would feed each bar its
    own argmax class: on this fixture every block field changes (coverage
    0.8 -> 1.0, alpha_t, score_threshold, prediction_set), so the manual
    ``run_aci`` reference below fails loudly on either slicing convention.
    """

    def test_block_matches_manual_run_aci_with_shifted_labels(self):
        """Wrapper output == run_aci(_lac_scores(p)[start:], regimes[start+1:]).

        Hand-built fixture: n=26 bars, start = max(min_train=20, window=20)
        = 20. Rows 20..25 are sharp (posterior 0.98 on regimes[t], 0.01
        elsewhere) with regimes alternating 0,1,0,1,0,1, so the shifted
        realized label (y_{t+1} = regimes[t+1]) never equals the row's
        argmax. The first set is argmin-only ({bear}); the shifted label
        (sideways) misses it -> err[0] = 1, coverage = 1 - 1/5 = 0.8.
        Self-alignment would score every bar against its own argmax and
        report coverage 1.0 with singleton sets.
        """
        n = 26
        start = 20  # = max(min_train, window)
        pattern = [0, 1, 0, 1, 0, 1]
        regimes = np.zeros(n, dtype=int)
        regimes[start:] = pattern
        posteriors = np.full((n, 3), 0.01)
        for t, c in enumerate(pattern, start=start):
            posteriors[t, c] = 0.98

        block = conformal_regime_sets(regimes, posteriors, min_train=start)

        # Manual reference: the wrapper's exact internal computation.
        scores = _lac_scores(posteriors)
        sets_mask, q_t, alpha_t, err = run_aci(
            scores[start:], regimes[start + 1 :], alpha_mis=0.1, gamma=0.01
        )

        assert block is not None
        assert block["n_calibration_bars"] == len(err) == 5
        # The shifted label misses the argmin-only first set, then every
        # later set is the full set (buffer of 0.99 scores -> q = 0.99).
        np.testing.assert_array_equal(err, [1.0, 0.0, 0.0, 0.0, 0.0])
        assert block["empirical_coverage"] == round(float(1.0 - err.mean()), 4) == 0.8
        assert block["alpha_t"] == round(float(alpha_t[-1]), 4)
        assert block["score_threshold"] == round(float(q_t[-1]), 4) == 0.99
        assert block["probability_threshold"] == round(1.0 - float(q_t[-1]), 4)
        assert block["prediction_set"] == ["bear", "sideways", "bull"]
        # Final set is all three classes: the last row (argmin sideways)
        # plus bear/bull at the 0.99 threshold.
        np.testing.assert_array_equal(sets_mask[-1], [True, True, True])


# ── Pipeline wiring + presenter/serialization ────────────────────────


def _synthetic_prices(n: int = 120, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    values = 100.0 * np.cumprod(1 + rng.normal(0.0005, 0.02, n))
    return pd.Series(values, index=dates)


class TestPipelineConformalWiring:
    """pipeline.run(conformal=True) emits the block on the threshold path."""

    def test_pipeline_threshold_conformal_block(self):
        from hmm_futures_analysis.regime.engine_configs import ThresholdConfig
        from hmm_futures_analysis.regime.pipeline import run as pipeline_run

        result = pipeline_run(
            _synthetic_prices(),
            source="test",
            engine_config=ThresholdConfig(window=10, threshold=0.02),
            min_train=20,
            conformal=True,
            profile=False,
        )

        block = result.conformal
        assert block is not None
        assert block["method"] == "aci_threshold_margin"
        assert block["score"] == "distance_to_interval"
        assert block["probability_threshold"] is None

    def test_pipeline_default_conformal_null(self):
        from hmm_futures_analysis.regime.engine_configs import ThresholdConfig
        from hmm_futures_analysis.regime.pipeline import run as pipeline_run

        result = pipeline_run(
            _synthetic_prices(),
            source="test",
            engine_config=ThresholdConfig(window=10, threshold=0.02),
            min_train=20,
            profile=False,
        )
        assert result.conformal is None

    def test_pipeline_invalid_coverage_raises(self):
        from hmm_futures_analysis.regime.engine_configs import ThresholdConfig
        from hmm_futures_analysis.regime.pipeline import run as pipeline_run

        with pytest.raises(ValueError, match="coverage"):
            pipeline_run(
                _synthetic_prices(),
                source="test",
                engine_config=ThresholdConfig(window=10, threshold=0.02),
                min_train=20,
                conformal=True,
                conformal_coverage=0.0,
                profile=False,
            )


class TestConformalSerialization:
    """serialize_pipeline round-trips; format_pipeline renders the section."""

    def _run(self):
        from hmm_futures_analysis.regime.engine_configs import ThresholdConfig
        from hmm_futures_analysis.regime.pipeline import run as pipeline_run

        return pipeline_run(
            _synthetic_prices(),
            source="test",
            engine_config=ThresholdConfig(window=10, threshold=0.02),
            min_train=20,
            conformal=True,
            profile=False,
        )

    def test_json_round_trip_allow_nan_false(self):
        from hmm_futures_analysis.presenter import serialize_pipeline

        result = self._run()
        payload = serialize_pipeline(result)
        dumped = json.dumps(payload, allow_nan=False)
        assert '"conformal"' in dumped
        assert '"method": "aci_threshold_margin"' in dumped

    def test_format_pipeline_renders_conformal_section(self):
        from hmm_futures_analysis.presenter import format_pipeline

        out = format_pipeline(self._run())
        assert "CONFORMAL PREDICTION SET (ACI)" in out
        assert "Next-bar set" in out
        assert "Coverage (emp)" in out
        assert "Mean set size" in out
        assert "Score thresh" in out
        assert "engine's own next-bar label" in out

    def test_format_pipeline_omits_section_when_null(self):
        from hmm_futures_analysis.presenter import format_pipeline
        from hmm_futures_analysis.regime.engine_configs import ThresholdConfig
        from hmm_futures_analysis.regime.pipeline import run as pipeline_run

        result = pipeline_run(
            _synthetic_prices(),
            source="test",
            engine_config=ThresholdConfig(window=10, threshold=0.02),
            min_train=20,
            profile=False,
        )
        assert "CONFORMAL PREDICTION SET" not in format_pipeline(result)
