"""Integration tests for conformal regime calibration (issue #126, ADR-0029).

Runs the opt-in ACI post-processing layer end-to-end on committed fixtures:
the threshold engine (raw-margin distance score) and one HMM-family engine
(hmm, LAC score on a reduced slice, same reduction style as test_fshmm.py),
plus a CLI smoke test asserting the JSON contract.
"""

from __future__ import annotations

import json

from hmm_futures_analysis.data_processing.csv_auto_detect import load_prices
from hmm_futures_analysis.regime.engine_configs import (
    HMMGenericConfig,
    ThresholdConfig,
)
from hmm_futures_analysis.regime.pipeline import run as pipeline_run
from tests.conftest import run_regime

BLOCK_KEYS = {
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


class TestThresholdConformalPipeline:
    """Threshold engine: distance-to-interval score on committed BTC.csv."""

    def test_threshold_conformal_block_on_btc(self, btc_csv):
        prices, _, source = load_prices(csv=btc_csv)
        result = pipeline_run(
            prices,
            source=source,
            engine_config=ThresholdConfig(),
            conformal=True,
            profile=False,
        )

        block = result.conformal
        assert block is not None
        assert set(block) == BLOCK_KEYS
        assert block["method"] == "aci_threshold_margin"
        assert block["score"] == "distance_to_interval"
        assert block["probability_threshold"] is None
        assert 0.0 <= block["empirical_coverage"] <= 1.0
        # Loose sanity band around the 0.9 target (issue AC #2): report the
        # number; ACI guarantees long-run coverage, not per-bar coverage.
        assert block["empirical_coverage"] >= 0.75, block["empirical_coverage"]
        assert block["mean_set_size"] >= 1.0
        assert block["n_calibration_bars"] > 0
        assert 1 <= len(block["prediction_set"]) <= 3

    def test_threshold_conformal_null_when_disabled(self, btc_csv):
        prices, _, source = load_prices(csv=btc_csv)
        result = pipeline_run(
            prices,
            source=source,
            engine_config=ThresholdConfig(),
            profile=False,
        )
        assert result.conformal is None


class TestHmmConformalPipeline:
    """One HMM-family engine (hmm): LAC score on a committed fixture."""

    def test_hmm_conformal_block_on_btc_slice(self, btc_csv):
        prices, ohlcv, source = load_prices(csv=btc_csv)
        # Reduced slice keeps the walk-forward fits fast; min_train stays at
        # the 252 default (same reduction style as test_fshmm.py).
        prices = prices.iloc[-600:]
        ohlcv = ohlcv.iloc[-600:]

        result = pipeline_run(
            prices,
            source=source,
            engine_config=HMMGenericConfig(),
            ohlcv=ohlcv,
            min_train=252,
            conformal=True,
            profile=False,
        )

        block = result.conformal
        assert block is not None
        assert set(block) == BLOCK_KEYS
        assert block["method"] == "aci_lac"
        assert block["score"] == "one_minus_probability"
        assert block["probability_threshold"] is not None
        assert 0.0 <= block["empirical_coverage"] <= 1.0
        assert block["mean_set_size"] >= 1.0
        assert block["n_calibration_bars"] > 0
        assert set(block["prediction_set"]) <= {"bear", "sideways", "bull"}


class TestCLIConformalSmoke:
    """End-to-end CLI: --conformal --json emits the block; default is null."""

    def test_cli_conformal_json_block(self, btc_csv):
        proc = run_regime(
            "--csv", btc_csv, "--engine", "threshold", "--conformal", "--json"
        )
        assert proc.returncode == 0, f"stderr: {proc.stderr}"
        data = json.loads(proc.stdout)
        block = data["conformal"]
        assert block is not None
        assert block["method"] == "aci_threshold_margin"
        for key in BLOCK_KEYS:
            assert key in block, f"missing conformal key {key!r}"

    def test_cli_default_conformal_null(self, btc_csv):
        proc = run_regime("--csv", btc_csv, "--engine", "threshold", "--json")
        assert proc.returncode == 0, f"stderr: {proc.stderr}"
        data = json.loads(proc.stdout)
        # The block is always present in JSON (null when disabled), matching
        # the duration_forecast convention.
        assert "conformal" in data
        assert data["conformal"] is None
