"""Issue #64 — README.md and SKILL.md must reflect all five engines.

Tests verify that documentation accurately lists the five engines
(threshold, messina, hmm, robust_hmm, fshmm) and mentions duration
forecasting, with current usage examples and output contracts.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path

from hmm_futures_analysis.presenter import limit_transitions
from hmm_futures_analysis.regime._result_assembly import _FRAMEWORK_VERSION
from hmm_futures_analysis.regime.engine_configs import (
    FSHMMConfig,
    HMMGenericConfig,
    HMMMMessinaConfig,
    RobustHMMConfig,
    ThresholdConfig,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _readme() -> str:
    return (REPO_ROOT / "README.md").read_text()


def _skill() -> str:
    return (REPO_ROOT / "SKILL.md").read_text()


# ── Engine count ─────────────────────────────────────────────────────────


FIVE_ENGINES = ["threshold", "messina", "hmm", "robust_hmm", "fshmm"]


class TestEngineCount:
    """READ#1: first-paragraph engine count says five, not three."""

    def test_readme_says_five_engines(self):
        """README must say 'five' (or 'all') engines, not 'three'."""
        text = _readme()
        # The first paragraph or description must reference all five engines
        # Accept: "five independent engines" or similar
        assert "five" in text.lower()[:3000], (
            "README first ~3K chars should mention 'five' engines"
        )
        assert "three" not in text.lower()[:500], (
            "README should not say 'three' engines near the top"
        )

    def test_skill_says_five_engines(self):
        """SKILL.md must also say 'five' (or 'all') engines, not 'three'."""
        text = _skill()
        assert "five" in text.lower()[:3000], (
            "SKILL.md first ~3K chars should mention 'five' engines"
        )
        assert "three" not in text.lower()[:500], (
            "SKILL.md should not say 'three' engines near the top"
        )


class TestRobustHmmUsage:
    """READ#4: robust_hmm usage example with --robust-method."""

    def test_readme_has_robust_hmm_example(self):
        """README must include a robust_hmm usage example."""
        text = _readme()
        assert "robust_hmm" in text, "README should mention robust_hmm"
        assert "--robust-method" in text, (
            "README robust_hmm example should show --robust-method"
        )

    def test_skill_has_robust_hmm_example(self):
        """SKILL.md must include a robust_hmm usage example."""
        text = _skill()
        assert "robust_hmm" in text, "SKILL.md should mention robust_hmm"
        assert "--robust-method" in text, (
            "SKILL.md robust_hmm example should show --robust-method"
        )


class TestFshmmUsage:
    """READ#5: fshmm usage example with --saliency-threshold."""

    def test_readme_has_fshmm_example(self):
        """README must include an fshmm usage example."""
        text = _readme()
        assert "fshmm" in text, "README should mention fshmm"
        assert "--saliency-threshold" in text, (
            "README fshmm example should show --saliency-threshold"
        )

    def test_skill_has_fshmm_example(self):
        """SKILL.md must include an fshmm usage example."""
        text = _skill()
        assert "fshmm" in text, "SKILL.md should mention fshmm"
        assert "--saliency-threshold" in text, (
            "SKILL.md fshmm example should show --saliency-threshold"
        )


class TestDurationForecastUsage:
    """READ#6: duration forecast usage example."""

    def test_readme_has_duration_forecast_example(self):
        """README must include a --duration-forecast usage example."""
        text = _readme()
        assert "--duration-forecast" in text, (
            "README should have a --duration-forecast usage example"
        )

    def test_skill_has_duration_forecast_example(self):
        """SKILL.md must include a --duration-forecast usage example."""
        text = _skill()
        assert "--duration-forecast" in text, (
            "SKILL.md should have a --duration-forecast usage example"
        )


class TestOutputContract:
    """READ#7-9: output contract includes new fields or references SKILL.md."""

    def test_readme_contract_has_feature_saliency(self):
        """README output JSON should include feature_saliency in engine_info."""
        text = _readme()
        assert "feature_saliency" in text or "SKILL.md" in text, (
            "README output contract should include engine_info.feature_saliency "
            "or point to SKILL.md"
        )

    def test_readme_contract_has_selected_features(self):
        """README output JSON should include selected_features in engine_info."""
        text = _readme()
        assert "selected_features" in text or "SKILL.md" in text, (
            "README output contract should include engine_info.selected_features "
            "or point to SKILL.md"
        )

    def test_readme_contract_has_duration_forecast(self):
        """README output JSON should include duration_forecast block."""
        text = _readme()
        assert "duration_forecast" in text or "SKILL.md" in text, (
            "README output contract should include duration_forecast block "
            "or point to SKILL.md"
        )

    def test_skill_contract_has_feature_saliency(self):
        """SKILL.md output JSON should include feature_saliency in engine_info."""
        text = _skill()
        assert "feature_saliency" in text, (
            "SKILL.md output contract should include engine_info.feature_saliency"
        )

    def test_skill_contract_has_selected_features(self):
        """SKILL.md output JSON should include selected_features."""
        text = _skill()
        assert "selected_features" in text, (
            "SKILL.md output contract should include engine_info.selected_features"
        )

    def test_skill_contract_has_duration_forecast(self):
        """SKILL.md output JSON should include duration_forecast block."""
        text = _skill()
        assert "duration_forecast" in text, (
            "SKILL.md output contract should include duration_forecast"
        )


class TestDurationForecast:
    """READ#3: both docs mention duration forecasting."""

    def test_readme_mentions_duration_forecast(self):
        """README must mention duration forecasting."""
        text = _readme().lower()
        assert "duration" in text, "README should mention duration forecasting"

    def test_skill_mentions_duration_forecast(self):
        """SKILL.md must mention duration forecasting."""
        text = _skill().lower()
        assert "duration" in text, "SKILL.md should mention duration forecasting"


class TestAllFiveEnginesNamed:
    """READ#2: both docs list all five engines by name."""

    def test_readme_lists_all_five_engines(self):
        """README must mention all five engine names."""
        text = _readme().lower()
        missing = [e for e in FIVE_ENGINES if e not in text]
        assert not missing, f"README missing engine name(s): {missing}"

    def test_skill_lists_all_five_engines(self):
        """SKILL.md must mention all five engine names."""
        text = _skill().lower()
        missing = [e for e in FIVE_ENGINES if e not in text]
        assert not missing, f"SKILL.md missing engine name(s): {missing}"


# ── Issue #67: configuration.md currency ────────────────────────────────


CONFIG_MD = REPO_ROOT / "references" / "configuration.md"


def _config() -> str:
    return CONFIG_MD.read_text()


EXPECTED_PARAMS = [
    "--engine",
    "--window",
    "--threshold",
    "--min-train",
    "--n-states",
    "--dwell-bars",
    "--hysteresis",
    "--duration-forecast",
    "--conformal",
    "--conformal-alpha",
    "--conformal-gamma",
    "--saliency-threshold",
    "--saliency-output",
    "--robust-method",
]


class TestConfigurationMdAllFiveEngines:
    """Issue #67: All five engines documented with CLI params."""

    def test_config_mentions_all_five_engines(self):
        """configuration.md must mention all five engine names."""
        text = _config().lower()
        missing = [e for e in FIVE_ENGINES if e not in text]
        assert not missing, f"configuration.md missing engine name(s): {missing}"

    def test_config_has_engine_dispatch_section(self):
        """configuration.md must document --engine flag."""
        text = _config()
        assert "--engine" in text, "configuration.md must document the --engine flag"


class TestConfigurationMdDefaultsWithEngine:
    """Issue #67: Recommended defaults include engine choice per asset class."""

    def test_defaults_table_has_engine_column(self):
        """Default recommendations table must include engine column."""
        text = _config()
        # Find the recommended defaults table
        rd_start = text.find("### Recommended Defaults by Asset Class")
        assert rd_start >= 0, "No Recommended Defaults section found"
        rd_section = text[rd_start : rd_start + 1500]
        assert "engine" in rd_section.lower(), (
            "Recommended defaults table should include an engine column"
        )

    def test_defaults_table_has_multiple_engines(self):
        """Defaults table should recommend different engines per asset class."""
        text = _config()
        rd_start = text.find("### Recommended Defaults by Asset Class")
        assert rd_start >= 0
        rd_section = text[rd_start : rd_start + 1500].lower()
        # Should mention at least two different engines
        engines_found = [e for e in FIVE_ENGINES if e in rd_section]
        assert len(engines_found) >= 2, (
            f"Defaults table should recommend at least 2 different engines, "
            f"found only: {engines_found}"
        )


class TestConfigurationMdGridSearchExamples:
    """Issue #67: Grid search covers both threshold and HMM tuning."""

    def test_grid_search_has_threshold_example(self):
        """Grid search section must include threshold window/threshold example."""
        text = _config()
        assert "window" in text and "threshold" in text, (
            "Grid search should include threshold tuning (window, threshold)"
        )

    def test_grid_search_has_hmm_example(self):
        """Grid search section must include HMM engine tuning example."""
        text = _config()
        # The grid search section should reference engine and n-states in tuning context
        # Find the grid search subsection
        gs_start = text.find("### Grid Search Pattern")
        assert gs_start >= 0, "No Grid Search Pattern section found"
        gs_section = text[gs_start : gs_start + 4000]
        assert "HMMGenericEngine" in gs_section or "--engine" in gs_section, (
            "Grid search should include HMM engine tuning"
        )
        assert "n_states" in gs_section, (
            "Grid search should include HMM state count tuning (n_states)"
        )

    def test_grid_search_mentions_dwell_or_hysteresis(self):
        """Grid search should mention dwell-bars or hysteresis tuning."""
        text = _config()
        assert "dwell" in text.lower() or "hysteresis" in text.lower(), (
            "Grid search should mention dwell-bars or hysteresis tuning"
        )


class TestConfigurationMdAllCLIParams:
    """Issue #67: All current CLI parameters documented."""

    def test_all_params_documented(self):
        """configuration.md must document every expected CLI parameter."""
        text = _config()
        missing = [p for p in EXPECTED_PARAMS if p not in text]
        assert not missing, f"configuration.md missing CLI parameter docs: {missing}"


class TestConfigurationMdNoStaleHmmFlags:
    """Issue #67: No stale --hmm/--no-hmm references."""

    def test_no_hmm_flag_in_section_header(self):
        """The `--hmm` / `--no-hmm` section header is removed."""
        text = _config()
        assert "--hmm" not in text, (
            "configuration.md should not contain stale '--hmm' references; "
            "use '--engine' instead"
        )

    def test_no_hmm_flag_in_descriptions(self):
        """The `--n-states` section no longer says 'Only relevant when --hmm'."""
        text = _config()
        assert "Only relevant when" not in text, (
            "configuration.md should not qualify --n-states as HMM-only"
        )
        assert "--no-hmm" not in text, "configuration.md should not contain '--no-hmm'"


# ── Drift guards: defaults pinned to code (ADR-0019) ────────────────────
#
# Commit 824256d (ADR-0019) changed runtime defaults — CLI --dwell-bars/
# --hysteresis became 'auto', per-engine filter defaults were re-anchored,
# PCA became default-on for messina/robust_hmm — but only CONTEXT.md's
# suitability table was updated. These tests read the defaults from code
# and assert the docs say the same thing.


def _usage() -> str:
    return (REPO_ROOT / "USAGE.md").read_text()


def _context() -> str:
    return (REPO_ROOT / "CONTEXT.md").read_text()


def _cli_default(flag: str) -> str | None:
    """Extract ``default=`` for *flag* from cli.py's add_argument call."""
    src = (REPO_ROOT / "hmm_futures_analysis" / "cli.py").read_text()
    for chunk in src.split("add_argument(")[1:]:
        if not chunk.lstrip().startswith(f'"{flag}"'):
            continue
        m = re.search(
            r'default=(?:"([^"]*)"|([A-Za-z_][\w.]*|[-+]?\d+(?:\.\d+)?))',
            chunk,
        )
        if m:
            return m.group(1) if m.group(1) is not None else m.group(2)
        return None
    return None


class TestFilterDefaultsMatchCode:
    """ADR-0019: CLI filter defaults are 'auto', resolved from engine configs."""

    def test_cli_defaults_are_auto(self):
        """--dwell-bars and --hysteresis must default to 'auto' in cli.py."""
        assert _cli_default("--dwell-bars") == "auto"
        assert _cli_default("--hysteresis") == "auto"

    def test_skill_rows_document_auto_default(self):
        """SKILL.md's argument table must show `auto` as both defaults."""
        rows = [
            line
            for line in _skill().splitlines()
            if line.startswith("| `--dwell-bars` |")
            or line.startswith("| `--hysteresis` |")
        ]
        assert len(rows) == 2, "SKILL.md argument table must list both filters"
        for row in rows:
            assert "`auto`" in row, f"SKILL.md row lacks `auto` default: {row}"

    def test_no_stale_disabled_by_default_claims(self):
        """No living doc may claim the filters default to off."""
        stale = ("Default 0 = disabled", "Default 0.0 = disabled", "Disabled (default)")
        for name in (
            "SKILL.md",
            "USAGE.md",
            "CONTEXT.md",
            "README.md",
            "references/configuration.md",
        ):
            text = (REPO_ROOT / name).read_text()
            for phrase in stale:
                assert phrase not in text, (
                    f"{name} still claims {phrase!r}; filters default to 'auto'"
                )

    def test_usage_per_engine_table_matches_engine_configs(self):
        """USAGE.md's per-engine defaults table must equal engine_configs.py."""
        configs = {
            "threshold": ThresholdConfig,
            "hmm": HMMGenericConfig,
            "messina": HMMMMessinaConfig,
            "robust_hmm": RobustHMMConfig,
            "fshmm": FSHMMConfig,
        }
        usage = _usage()
        for name, cls in configs.items():
            cfg = cls()
            row = next(
                (ln for ln in usage.splitlines() if ln.startswith(f"| `{name}` |")),
                None,
            )
            assert row, f"USAGE.md missing per-engine filter row for {name!r}"
            cells = [c.strip() for c in row.strip().strip("|").split("|")]
            assert int(cells[1]) == cfg.default_dwell_bars, (
                f"USAGE.md dwell_bars for {name} is {cells[1]}, "
                f"code says {cfg.default_dwell_bars}"
            )
            assert float(cells[2]) == cfg.default_hysteresis_delta, (
                f"USAGE.md hysteresis for {name} is {cells[2]}, "
                f"code says {cfg.default_hysteresis_delta}"
            )


class TestPcaDocsMatchCode:
    """ADR-0019/ADR-0005: --pca-variance is a real flag with engine defaults."""

    def test_skill_pca_row_has_cli_flag_and_defaults(self):
        """SKILL.md documents --pca-variance with the dataclass defaults."""
        text = _skill()
        assert "--pca-variance" in text, "SKILL.md must document --pca-variance"
        assert "constructor-only" not in text.lower(), (
            "SKILL.md still says PCA is constructor-only; the CLI flag exists"
        )
        row = next(
            (ln for ln in text.splitlines() if ln.startswith("| `--pca-variance` |")),
            None,
        )
        assert row, "SKILL.md argument table must list --pca-variance"
        assert str(HMMMMessinaConfig.pca_variance) in row, (
            "SKILL.md --pca-variance row must show the messina default"
        )
        assert str(RobustHMMConfig.pca_variance) in row, (
            "SKILL.md --pca-variance row must show the robust_hmm default"
        )

    def test_context_does_not_call_pca_opt_in(self):
        """CONTEXT.md must not describe PCA as opt-in (two engines default on)."""
        assert "Opt-in per engine" not in _context(), (
            "CONTEXT.md still calls PCA opt-in; messina/robust_hmm default it on"
        )


class TestFrameworkVersionContract:
    """README/SKILL output contracts must show the code's framework string."""

    def test_version_matches_result_assembly(self):
        for name, text in (("README.md", _readme()), ("SKILL.md", _skill())):
            assert f'"{_FRAMEWORK_VERSION}"' in text, (
                f'{name} contract must show framework "{_FRAMEWORK_VERSION}"'
            )

    def test_no_stale_framework_name(self):
        for name, text in (("README.md", _readme()), ("SKILL.md", _skill())):
            assert "hmm_regime_detection" not in text, (
                f"{name} still uses the stale 'hmm_regime_detection' framework name"
            )


# ── Drift guards: contract completeness and flag coverage ───────────────


class TestVerdictTimingContract:
    """Item 4: README/SKILL contracts show the always-present blocks
    (verdict, timing) with the keys the code actually emits."""

    def test_contracts_include_verdict_and_timing(self):
        for name, text in (("README.md", _readme()), ("SKILL.md", _skill())):
            assert '"verdict"' in text, f"{name} contract is missing the verdict block"
            assert '"timing"' in text, f"{name} contract is missing the timing block"

    def test_timing_uses_total_wall_seconds(self):
        """timing.total_s was renamed to timing.total_wall_seconds in code."""
        for name in ("README.md", "SKILL.md", "USAGE.md"):
            text = (REPO_ROOT / name).read_text()
            assert '"total_wall_seconds"' in text, (
                f"{name} must document timing.total_wall_seconds"
            )
            assert '"total_s"' not in text, (
                f"{name} still documents the stale timing key 'total_s'"
            )

    def test_skill_documents_verdict_fields(self):
        """SKILL.md must explain verdict.verdict / verdict.confidence."""
        text = _skill()
        assert "`verdict.verdict`" in text, "SKILL.md missing verdict.verdict row"
        assert "`verdict.confidence`" in text, "SKILL.md missing verdict.confidence row"

    def test_readme_walk_forward_bullet_has_total_return(self):
        text = _readme()
        bullet = next(
            (
                ln
                for ln in text.splitlines()
                if ln.startswith("- **Walk-forward backtest**")
            ),
            None,
        )
        assert bullet, "README missing walk-forward bullet"
        assert "total return" in bullet, (
            f"README walk-forward bullet omits total return: {bullet}"
        )


class TestUndocumentedFlags:
    """Item 5: --reverse-classify, --cache-dir and the remaining CLI
    surface must appear in the user-facing reference docs."""

    def test_reverse_classify_documented_in_skill_and_usage(self):
        for name, text in (("SKILL.md", _skill()), ("USAGE.md", _usage())):
            assert "--reverse-classify" in text, (
                f"{name} does not document --reverse-classify (ADR-0023)"
            )

    def test_cache_dir_documented_in_skill_and_usage(self):
        for name, text in (("SKILL.md", _skill()), ("USAGE.md", _usage())):
            assert "--cache-dir" in text, f"{name} does not document --cache-dir"
            assert "--eval-cache-dir" in text, (
                f"{name} does not document the --eval-cache-dir alias"
            )

    def test_skill_argument_table_covers_remaining_flags(self):
        """SKILL.md's argument table must cover transitions, cache and eval."""
        text = _skill()
        for flag in ("--transitions", "--refresh", "--no-cache", "--eval-statistical"):
            assert flag in text, f"SKILL.md does not mention {flag}"

    def test_usage_documents_lookahead_warning(self):
        """--reverse-classify docs must carry the lookahead-bias caveat."""
        text = _usage()
        assert "lookahead_bias_warning" in text, (
            "USAGE.md omits engine_info.lookahead_bias_warning for --reverse-classify"
        )
        assert "LOOKAHEAD BIAS" in text, (
            "USAGE.md omits the terminal lookahead warning for --reverse-classify"
        )


# ── Drift guards: pipeline/output/deps currency ─────────────────────────
#
# ADR-0025/0026 removed multi-step forecasts, ADR-0025 moved HMM transition
# matrices to the learned model.transmat_, commit 5135532 folded yfinance and
# lifelines into the base dependencies, and serialize_pipeline() reverses the
# transition list. SKILL.md/README.md used to describe the superseded behaviour.


def _base_dependencies() -> set[str]:
    """Package names from pyproject.toml's ``dependencies`` array."""
    text = (REPO_ROOT / "pyproject.toml").read_text()
    match = re.search(r"dependencies\s*=\s*\[(.*?)\]", text, re.S)
    assert match, "pyproject.toml has no dependencies array"
    return {name.lower() for name in re.findall(r'"([A-Za-z0-9_.-]+)', match.group(1))}


class TestForecastSurfaceMatchesCode:
    """ADR-0025: only a 1-step forecast is emitted."""

    def test_code_emits_only_one_step_key(self):
        from hmm_futures_analysis.regime._result_assembly import _assemble_result

        src = inspect.getsource(_assemble_result)
        assert set(re.findall(r'"(\d+_step)"', src)) == {"1_step"}

    def test_docs_drop_removed_horizons(self):
        for name, text in (("README.md", _readme()), ("SKILL.md", _skill())):
            assert '"1_step"' in text, f"{name} contract is missing forecast.1_step"
            for stale in ("5_step", "20_step", "5-step", "20-step", "1, 5, and 20"):
                assert stale not in text, f"{name} still advertises {stale!r} forecast"

    def test_readme_forecast_bullet_matches_contract(self):
        bullet = next(
            (ln for ln in _readme().splitlines() if ln.startswith("- **Forecast**")),
            None,
        )
        assert bullet, "README What It Does list is missing the Forecast bullet"
        assert "1_step" in bullet and "1-step" in bullet


class TestTransitionMatrixSourceMatchesCode:
    """ADR-0025: HMM engines use the learned transmat, threshold uses counts."""

    def test_code_routes_hmm_transmat_into_markov_stats(self):
        from hmm_futures_analysis.regime import pipeline

        src = inspect.getsource(pipeline.run)
        assert "hmm_transmat=classify_out.transmat" in src

    def test_skill_documents_both_matrix_sources(self):
        text = _skill()
        assert "model.transmat_" in text, (
            "SKILL.md pipeline omits the HMM learned transition matrix"
        )
        assert "counts of classified regime transitions" in text, (
            "SKILL.md pipeline omits the threshold count matrix"
        )


class TestTransitionOrderingMatchesSerializer:
    """JSON transitions are newest-first, not chronological."""

    def test_serializer_reverses_chronological_events(self):
        events = [{"bar_index": 0}, {"bar_index": 1}]
        assert [e["bar_index"] for e in limit_transitions(events, 0)] == [1, 0]

    def test_skill_says_newest_first(self):
        text = _skill()
        assert "newest first" in text, "SKILL.md must describe newest-first ordering"
        assert "Chronological list of regime change events" not in text


class TestDependencyDocsMatchPyproject:
    """yfinance/lifelines are base deps; the extras were removed."""

    def test_yfinance_and_lifelines_are_base_dependencies(self):
        deps = _base_dependencies()
        assert {"yfinance", "lifelines"} <= deps, (
            f"expected base deps in pyproject.toml, got {sorted(deps)}"
        )

    def test_skill_dependency_section_lists_all_base_deps(self):
        section = _skill().split("## Dependencies", 1)[1]
        missing = sorted(_base_dependencies() - set(re.findall(r"\w[\w-]*", section)))
        assert not missing, f"SKILL.md Dependencies omits: {missing}"

    def test_skill_does_not_call_yfinance_or_lifelines_optional(self):
        text = _skill()
        assert "yfinance (optional" not in text
        assert "requires `lifelines`" not in text
        assert "base dependency" in text


class TestBicWindowMatchesCode:
    """BIC sees only the initial training slice (no post-warmup lookahead)."""

    def test_code_caps_candidates_and_training_slice(self):
        from hmm_futures_analysis.regime.engines import _hmm_pipeline

        src = inspect.getsource(_hmm_pipeline._hmm_classify_pipeline)
        assert "precomputed.iloc[:min_train]" in src
        assert "max_states=6" in src

    def test_skill_documents_window_and_candidate_range(self):
        text = _skill()
        assert "[:min_train]" in text
        assert "2–6" in text


class TestWarmupBarsQualifierMatchesCode:
    """warmup_bars is populated by HMM engines, not by threshold."""

    def test_skill_qualifies_warmup_bars_as_hmm_only(self):
        row = next(
            (ln for ln in _skill().splitlines() if ln.startswith("| `warmup_bars` |")),
            None,
        )
        assert row, "SKILL.md engine_info table is missing warmup_bars"
        assert "HMM" in row, "SKILL.md must qualify warmup_bars as HMM-only"


# ── Drift guards: conformal calibration (issue #126, ADR-0029) ─────────


class TestConformalDocsMatchCode:
    """Conformal flags, block keys, and coverage-vs-miscoverage naming."""

    def test_cli_defaults_match_code(self):
        """--conformal-alpha/gamma defaults read from cli.py."""
        assert _cli_default("--conformal-alpha") == "0.9"
        assert _cli_default("--conformal-gamma") == "0.01"

    def test_skill_and_readme_mention_conformal(self):
        for name, text in (("SKILL.md", _skill()), ("README.md", _readme())):
            assert "conformal" in text.lower(), f"{name} does not mention conformal"
            assert "--conformal" in text, f"{name} does not document --conformal"

    def test_skill_argument_table_has_conformal_rows(self):
        """SKILL.md argument table lists all three flags with code defaults."""
        text = _skill()
        rows = {
            flag: next(
                (ln for ln in text.splitlines() if ln.startswith(f"| `{flag}` |")),
                None,
            )
            for flag in ("--conformal", "--conformal-alpha", "--conformal-gamma")
        }
        for flag, row in rows.items():
            assert row, f"SKILL.md argument table is missing {flag}"
        assert "`0.9`" in rows["--conformal-alpha"], rows["--conformal-alpha"]
        assert "`0.01`" in rows["--conformal-gamma"], rows["--conformal-gamma"]
        for flag in ("--conformal-alpha", "--conformal-gamma"):
            assert _cli_default(flag) in rows[flag], (
                f"SKILL.md {flag} row default differs from cli.py: {rows[flag]}"
            )

    def test_skill_contract_has_conformal_block_keys(self):
        """SKILL.md JSON contract lists exactly the keys the code emits."""
        import numpy as np

        from hmm_futures_analysis.regime.conformal import conformal_regime_sets

        rng = np.random.default_rng(0)
        n = 300
        regimes = rng.integers(0, 3, n)
        posteriors = rng.dirichlet([2, 2, 2], size=n)
        block = conformal_regime_sets(regimes, posteriors, min_train=100)
        assert block is not None

        contract = _skill()
        start = contract.find('"conformal": {')
        assert start >= 0, "SKILL.md contract is missing the conformal block"
        open_brace = contract.find("{", start)
        end = contract.find("}", contract.find('"n_calibration_bars"', start))
        section = contract[open_brace + 1 : end]
        documented = set(re.findall(r'"([a-z_]+)":', section))
        assert documented == set(block), (
            "SKILL.md conformal keys differ from the code: "
            f"documented-only={sorted(documented - set(block))}, "
            f"code-only={sorted(set(block) - documented)}"
        )

    def test_usage_documents_coverage_vs_miscoverage(self):
        """USAGE.md spells out target_coverage vs alpha_miscoverage."""
        text = _usage()
        assert "target_coverage" in text, (
            "USAGE.md must document conformal.target_coverage"
        )
        assert "alpha_miscoverage" in text, (
            "USAGE.md must document conformal.alpha_miscoverage"
        )

    def test_context_has_conformal_glossary_entry(self):
        """CONTEXT.md glossary defines 'Conformal prediction set'."""
        assert "Conformal prediction set" in _context()
