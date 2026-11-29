"""Saliency axis semantics: rho indexes whatever X_norm's columns are.

Under PCA whitening (ADR-0005) the FSHMM EM runs on principal components,
so ``rho`` has one entry per component, not per input feature. Zipping those
weights against the original feature names would report e.g. "log_ret is
salient" when the weight actually belongs to PC0. These tests pin the
contract: names are only reported when no PCA ran.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from hmm_futures_analysis.regime.engines.fshmm import FSHMMEngine


def _make_df(n_samples: int = 300, n_features: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    cols = [f"feat_{i}" for i in range(n_features)]
    return pd.DataFrame(rng.normal(0, 1, (n_samples, n_features)), columns=cols)


class TestSaliencyWithoutPCA:
    def test_reports_feature_names(self):
        df = _make_df()
        engine = FSHMMEngine(n_states=3, pca_variance=None, saliency_threshold=0.5)
        result = engine.classify(df)

        assert len(result.feature_saliency) == df.shape[1]
        info = engine._build_engine_info()
        assert info["saliency_axis"] == "features"
        assert "selected_components" not in info
        if result.selected_features is not None:
            assert set(result.selected_features) <= set(df.columns)


class TestSaliencyWithPCA:
    def test_selected_features_is_none(self):
        """rho indexes components, so reporting feature names would be a lie."""
        df = _make_df()
        engine = FSHMMEngine(n_states=3, pca_variance=0.90, saliency_threshold=0.5)
        result = engine.classify(df)

        # rho shrank to the component count...
        assert len(result.feature_saliency) < df.shape[1]
        # ...so no feature names are claimed.
        assert result.selected_features is None

    def test_reports_selected_components_instead(self):
        df = _make_df()
        engine = FSHMMEngine(n_states=3, pca_variance=0.90, saliency_threshold=0.5)
        result = engine.classify(df)

        info = engine._build_engine_info()
        assert info["saliency_axis"] == "principal_components"
        components = info.get("selected_components")
        assert components, "at least one component should clear the threshold"
        # Component labels are indices into rho, so they must be in range.
        n_components = len(result.feature_saliency)
        indices = [int(c.removeprefix("pc")) for c in components]
        assert all(0 <= i < n_components for i in indices)

    def test_component_flags_match_threshold(self):
        """selected_components must agree with rho and the threshold."""
        threshold = 0.5
        df = _make_df()
        engine = FSHMMEngine(
            n_states=3, pca_variance=0.90, saliency_threshold=threshold
        )
        result = engine.classify(df)
        info = engine._build_engine_info()

        expected = [
            f"pc{i}" for i, r in enumerate(result.feature_saliency) if r >= threshold
        ]
        assert info["selected_components"] == (expected or None)
