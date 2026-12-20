# Run the AMD agent through Antigravity CLI (`agy`) alongside Claude Code

The tool-driven AMD loop (`--loop tools`) now defaults to `--provider antigravity`, keeping `--provider claude-code` (ADR 0002) available alongside it. It drives the Antigravity CLI (`agy -p --no-server --output-format stream-json`) in headless mode on the user's own Antigravity subscription, defaulting to `gemini-4-neon-high` (Gemini Neon, High) and accepting any model available to `agy models`.

The harness (`utils/antigravity.py`) exposes `CandidateSession` (`read_candidate`, `apply_patch`, `quick_check`, `verify`, `reset`, plus optional `list_skill_files` and `read_skill_file`) over a local in-process Streamable HTTP MCP server (`mcp.server.mcpserver.MCPServer`, already bundled in `agent-rocm.sif`) bound to an ephemeral `127.0.0.1` port. Each run executes `agy` with a fresh temporary `HOME` containing copied auth tokens from `TAIC_ANTIGRAVITY_LOGIN_DIR` (`/login`), a `mcp_config.json` pointing only to that run's local MCP server, a custom agent prompt (`--agent taic`), and a `PreToolUse` hook.

Built-in tools are blocked at three layers:

1. `--settings` denies `command(*)`, `read_file(*)`, `write_file(*)`, `read_url(*)`, and `execute_url(*)` while allowing only `mcp(taic/*)`.
2. A `PreToolUse` hook denies every tool call except `call_mcp_tool` targeting server `taic` and the session's exact allowed tool names.
3. The Apptainer `--containall` sandbox (`containers/run.conf`) isolates the filesystem, mounts `/repo` read-only, and binds the host `agy` binary read-only at `/opt/bin/agy`.

Runs save their transcripts under `RUN_DIR/antigravity_transcripts/` (replayed by `utils/history.py`), and refreshed OAuth tokens are synced atomically back to `/login`.

## Considered Options

- **`google-antigravity` Python SDK (`CapabilitiesConfig(enabled_tools=[])`):** cleanly strips built-in tools from the prompt and calls Python functions in-process without MCP, but authenticates via `GEMINI_API_KEY` or Vertex AI ADC (pay-per-token billing) rather than the user's Antigravity subscription (`agy login`), and would require rebuilding `agent-rocm.sif`. Rejected because the user budgets by subscription quota.
- **Replacing `--provider claude-code` completely:** rejected so earlier Claude Code runs stay reproducible and both providers can be compared side by side.
- **Running `agy` directly with `HOME=/login`:** rejected because concurrent runs sharing `/login` would overwrite each other's `mcp_config.json` port, `hooks.json`, and conversation directories.

## Consequences

- **Setup difference from ADR 0002:** Claude Code's SDK strips built-in tool schemas via `tools=[]`. In `agy`, `permissions.deny` removes shell and file tools from the model's declared toolset while other built-in tools are blocked by the `PreToolUse` hook. Antigravity runs therefore count as a distinct experimental setup and must not be pooled directly with `claude-code` runs.
- **Version pinning:** `agy` is currently bind-mounted read-only from the host (`TAIC_AGY_BIN`, defaulting to `command -v agy`) rather than baked into `agent-rocm.sif`, and each run records `agy --version` in `trace.jsonl`. Updating `agy` on the host changes the harness version.
- **Login setup:** Before running inside the container, sign into a dedicated login folder outside the repository with `HOME=/path/to/agy_login agy login --no-browser`, and pass that folder as `LOGIN_DIR` to `containers/agent_mi210.sh`.
