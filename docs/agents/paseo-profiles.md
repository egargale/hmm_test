# Paseo Agent Profiles

Six host-level Paseo agent profiles cover the canonical roles used by this repo's skills: one orchestrator that owns a mission end-to-end, and five workers it delegates to. The committed source of truth is [`paseo-profiles.json`](paseo-profiles.json).

Each role is matched to the provider whose strengths fit the job, not to a single default agent:

| Profile              | Provider         | Model                      | Mode | Use when                                                                                             |
| -------------------- | ---------------- | -------------------------- | ---- | ------------------------------------------------------------------------------------------------------ |
| Orchestrator         | codebuddy-code   | qwen3.8-max (gateway)      | auto | Handing a whole mission to: research → triage → plan → implement → review → completion report           |
| Planner              | codebuddy-code   | qwen3.8-max (gateway)      | plan | Planning an implementation before coding: architecture, root-cause investigation, comparing approaches    |
| Implementer          | pi               | deepseek/deepseek-v4-pro   | —    | Implementing a fully-specified (`ready-for-agent`) task: code, tests, pytest + ruff                       |
| Independent Reviewer | codebuddy-code   | qwen3.8-max (gateway)      | plan | Reviewing a diff you did not write: correctness, missing tests, unnecessary complexity                    |
| Designer             | codebuddy-code   | qwen3.8-max (gateway)      | plan | Designing API/CLI/architecture surface or UI/UX: options, trade-offs, recommendation                      |
| Researcher           | codebuddy-code   | deepseek-v4.1-flash        | auto | Running technology scans and literature surveys; writes findings to `docs/research/`                      |

Rationale:

- **Orchestrator** is the mission entry point: invoke it with a task and it decomposes at runtime, routes each subtask to a worker profile (via `list_profiles` notes → `create_agent` — Paseo has no `profile` parameter), spawns workers in worktree workspaces off `origin/main`, gates completion on tests and the Reviewer verdict, and synthesizes the final report. It never writes code itself and caps concurrency at 3 workers to protect gateway rate limits. Orchestration works because Paseo injects its MCP tools (`create_agent`, `send_agent_prompt`, …) into every agent; the Orchestrator profile is the standing role that uses them.
- **Read-only roles** (Planner, Independent Reviewer, Designer) run on Codebuddy Code with the `plan` mode so they can never edit files, and use the strong `qwen3.8-max` model for reasoning-heavy analysis.
- **Implementer** runs on **Pi**, a minimal coding agent whose execution is token-saving — no built-in tool overhead — paired with DeepSeek V4 Pro for implementation quality. Pi exposes no modes, so the profile has no `modeId`; the system prompt keeps it grounded in the repo and shell-based verification.
- **Researcher** runs on **Codebuddy Code** to leverage its built-in deep-research command and web search/fetch tools, on the fast and cheap `deepseek-v4.1-flash` model (x0.00 credits).

## Applying the profiles

Profiles live in the host's `~/.paseo/config.json` under `daemon.agentProfiles` — they are host-level, not per-workspace. To install or update:

1. Merge the objects from `paseo-profiles.json` into the `daemon.agentProfiles` array, preserving any existing entries (e.g. `DeepSeek Flash`).
2. Run `paseo reload` to apply without restarting the daemon. Never run `paseo restart` — it kills running agents.

Verify by re-reading `~/.paseo/config.json` and confirming every profile id from the manifest is present. `tests/unit/test_paseo_profiles.py` validates the manifest itself (not the host config).
