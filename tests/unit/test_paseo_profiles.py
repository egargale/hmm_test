"""Validate the committed Paseo agent-profiles manifest (docs/agents/paseo-profiles.json).

Deliberately does NOT read ~/.paseo/config.json: that file is host-level and
environment-dependent. This test only checks the repo's source of truth.
"""

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "docs" / "agents" / "paseo-profiles.json"

EXPECTED_NAMES = {
    "Orchestrator",
    "Planner",
    "Implementer",
    "Independent Reviewer",
    "Designer",
    "Researcher",
}
READ_ONLY_NAMES = {"Planner", "Independent Reviewer", "Designer"}

# Each role maps to the provider whose built-in tooling best fits the job:
# Codebuddy Code for orchestration, read-only reasoning, and research (built-in
# deep-research / web tools), Pi for token-efficient implementation. See
# paseo-profiles.md.
EXPECTED_PROVIDERS = {
    "Orchestrator": "codebuddy-code",
    "Planner": "codebuddy-code",
    "Independent Reviewer": "codebuddy-code",
    "Designer": "codebuddy-code",
    "Researcher": "codebuddy-code",
    "Implementer": "pi",
}


def load_profiles():
    with MANIFEST.open(encoding="utf-8") as f:
        return json.load(f)


def test_expected_roles_present():
    profiles = load_profiles()
    assert {p["name"] for p in profiles} == EXPECTED_NAMES


def test_required_fields_non_empty():
    for p in load_profiles():
        for field in ("id", "name", "provider"):
            assert isinstance(p[field], str) and p[field].strip(), (
                f"{p.get('name', '?')}: empty {field}"
            )


def test_provider_matches_role():
    for p in load_profiles():
        assert p["provider"] == EXPECTED_PROVIDERS[p["name"]], p["name"]


def test_read_only_roles_use_plan_mode():
    for p in load_profiles():
        if p["name"] in READ_ONLY_NAMES:
            assert p.get("modeId") == "plan", p["name"]


def test_notes_non_empty():
    for p in load_profiles():
        assert isinstance(p.get("notes"), str) and p["notes"].strip(), p["name"]
