# Paseo Agent Profiles

Five host-level Paseo agent profiles cover the canonical roles used by this repo's skills. The committed source of truth is [`paseo-profiles.json`](paseo-profiles.json).

| Profile                | Mode   | Use when                                                                                             |
| ---------------------- | ------ | ---------------------------------------------------------------------------------------------------- |
| Planner                | plan   | Planning an implementation before coding: architecture, root-cause investigation, comparing approaches |
| Implementer            | auto   | Implementing a fully-specified (`ready-for-agent`) task: code, tests, pytest + ruff                    |
| Independent Reviewer   | plan   | Reviewing a diff you did not write: correctness, missing tests, unnecessary complexity                 |
| Designer               | plan   | Designing API/CLI/architecture surface or UI/UX: options, trade-offs, recommendation                   |
| Researcher             | auto   | Running technology scans and literature surveys; writes findings to `docs/research/`                   |

All five use provider `codebuddy-code` with model `custom-local:alibaba/qwen3.8-max`. Read-only roles (Planner, Independent Reviewer, Designer) use the `plan` mode so they never edit files.

## Applying the profiles

Profiles live in the host's `~/.paseo/config.json` under `daemon.agentProfiles` — they are host-level, not per-workspace. To install or update:

1. Merge the objects from `paseo-profiles.json` into the `daemon.agentProfiles` array, preserving any existing entries (e.g. `DeepSeek Flash`).
2. Run `paseo reload` to apply without restarting the daemon. Never run `paseo restart` — it kills running agents.

Verify by re-reading `~/.paseo/config.json` and confirming every profile id from the manifest is present. `tests/unit/test_paseo_profiles.py` validates the manifest itself (not the host config).
