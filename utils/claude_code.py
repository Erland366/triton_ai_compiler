"""The claude-code provider: Claude Code driven through the Claude Agent SDK.

Claude Code logs in with the user's own subscription
(docs/adr/0002-restricted-claude-code-agent.md). The model gets no built-in tools:
only the MCP tools of utils/candidate_session.py, and a session stops if Claude Code
offers any other tool. Time is counted as active time, excluding waits for usage
limits to reset. Run it only inside the agent container
(containers/agent_mi210.sh), after the user has approved the run.
"""

import asyncio
import json
import os
import re
import shutil
import time

import claude_agent_sdk
from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    CLIConnectionError,
    ProcessError,
    RateLimitEvent,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)

from utils.candidate_session import SERVER_NAME, allowed_tools, build_server

SDK_VERSION = claude_agent_sdk.__version__
DEFAULT_LIMIT_WAIT = 30 * 60
STARTUP_RETRIES = 5
STARTUP_RETRY_WAIT = 60


def is_startup_failure(exc):
    """Claude Code failed to start or to answer the SDK, as opposed to a real error."""
    return isinstance(exc, (CLIConnectionError, ProcessError)) or (
        "Control request timeout" in str(exc)
    )


def agent_options(session, settings, system_prompt, resume):
    env = {}
    if os.environ.get("TAIC_CLAUDE_CONFIG_DIR"):
        env["CLAUDE_CONFIG_DIR"] = os.environ["TAIC_CLAUDE_CONFIG_DIR"]
    return ClaudeAgentOptions(
        tools=[],
        mcp_servers={SERVER_NAME: build_server(session)},
        strict_mcp_config=True,
        allowed_tools=[f"mcp__{SERVER_NAME}__*"],
        permission_mode="dontAsk",
        setting_sources=[],
        system_prompt=system_prompt,
        model=settings["model"],
        effort=settings["effort"],
        thinking={"type": "adaptive", "display": "summarized"},
        max_turns=settings["max_turns"],
        cwd=str(session.run_dir),
        env=env,
        resume=resume,
    )


async def run_one_session(session, options, prompt, clock):
    """Run the agent until it ends its turn, hits a usage limit, or runs out of time.

    Returns (outcome, session_id, resets_at), outcome being "ended", "rate_limited",
    "time", or "error".
    """
    outcome, session_id, resets_at = "ended", options.resume, None
    async with ClaudeSDKClient(options=options) as client:

        async def stop_when_out_of_time():
            nonlocal outcome
            while clock.remaining() > 0:
                await asyncio.sleep(min(30.0, max(1.0, clock.remaining())))
            outcome = "time"
            session.log("time_limit_reached", active_seconds=clock.active())
            await client.interrupt()

        watchdog = asyncio.create_task(stop_when_out_of_time())
        try:
            await client.query(prompt)
            async for message in client.receive_response():
                if isinstance(message, SystemMessage) and message.subtype == "init":
                    session_id = message.data.get("session_id") or session_id
                    tools = message.data.get("tools") or []
                    session.log(
                        "init",
                        tools=tools,
                        model=message.data.get("model"),
                        session_id=session_id,
                    )
                    unexpected = sorted(set(tools) - set(allowed_tools(session.skills)))
                    if unexpected:
                        session.log("unexpected_tools", tools=unexpected)
                        await client.interrupt()
                        raise RuntimeError(
                            f"The agent was given tools beyond its own: {unexpected}"
                        )
                elif isinstance(message, RateLimitEvent):
                    info = message.rate_limit_info
                    session.log("rate_limit", status=info.status, resets_at=info.resets_at,
                                window=info.rate_limit_type, utilization=info.utilization)  # fmt: skip
                    if info.status == "rejected":
                        outcome, resets_at = "rate_limited", info.resets_at
                elif isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            session.log("text", text=block.text)
                        elif isinstance(block, ThinkingBlock):
                            session.log("thinking", text=block.thinking)
                        elif isinstance(block, ToolUseBlock):
                            session.log("tool_use", name=block.name,
                                        input=json.dumps(block.input))  # fmt: skip
                    if message.error == "rate_limit" and outcome != "time":
                        outcome = "rate_limited"
                    elif message.error:
                        session.log("assistant_error", error=message.error)
                elif isinstance(message, ResultMessage):
                    session_id = message.session_id
                    session.log(
                        "result", subtype=message.subtype, is_error=message.is_error,
                        num_turns=message.num_turns, duration_ms=message.duration_ms,
                        duration_api_ms=message.duration_api_ms, session_id=message.session_id,
                    )  # fmt: skip
                    if message.is_error and outcome == "ended":
                        outcome = "error"
        finally:
            watchdog.cancel()
    return outcome, session_id, resets_at


async def run_sessions(
    session, settings, system_prompt, prompt, clock, continue_prompt
):
    """Keep the agent working until its time is used or max_sessions have ended.

    continue_prompt() gives the message that restarts an agent that ended its turn.
    """
    resume = None
    for number in range(settings["max_sessions"]):
        if clock.remaining() <= 0:
            break
        session.log("session_start", number=number, resume=resume,
                    active_seconds=clock.active())  # fmt: skip
        options = agent_options(session, settings, system_prompt, resume)
        for attempt in range(STARTUP_RETRIES + 1):
            try:
                outcome, resume, resets_at = await run_one_session(
                    session, options, prompt, clock
                )
                break
            except Exception as exc:
                if not is_startup_failure(exc) or attempt == STARTUP_RETRIES:
                    raise
                wait = STARTUP_RETRY_WAIT * 2**attempt
                session.log("startup_retry", attempt=attempt + 1, wait_seconds=wait,
                            error=f"{type(exc).__name__}: {exc}"[:500])  # fmt: skip
                await clock.pause_until(time.time() + wait - 60.0)
        session.log("session_end", number=number, outcome=outcome)
        if outcome in ("time", "error"):
            return outcome
        if outcome == "rate_limited":
            wait_until = resets_at or time.time() + DEFAULT_LIMIT_WAIT
            session.log("pause", until=wait_until)
            await clock.pause_until(wait_until)
            prompt = "The usage limit has reset. Continue from where you stopped."
            continue
        prompt = continue_prompt()
    return "sessions_exhausted"


def trace_session_ids(run_dir):
    trace = run_dir / "trace.jsonl"
    if not trace.is_file():
        return set()
    ids = set()
    for line in trace.read_text().splitlines():
        if not line:
            continue
        event = json.loads(line)
        sid = event.get("session_id") or event.get("resume")
        if sid:
            ids.add(sid)
    return ids


def save_transcripts(run_dir):
    """Copy Claude Code's own session transcripts for this run into the run folder.

    Claude Code keeps them under its config folder, in a folder named after the run's
    working directory, and may delete old ones; a copy here keeps the full record.
    Only sessions recorded in trace.jsonl are copied, so runs sharing a path never
    pick up each other's transcripts.
    """
    config_dir = os.environ.get("TAIC_CLAUDE_CONFIG_DIR")
    session_ids = trace_session_ids(run_dir)
    if not config_dir or not session_ids:
        return []
    source = os.path.join(
        config_dir, "projects", re.sub(r"[^A-Za-z0-9]", "-", str(run_dir))
    )
    if not os.path.isdir(source):
        return []
    target = run_dir / "claude_transcripts"
    copied = []
    for sid in sorted(session_ids):
        transcript = f"{sid}.jsonl"
        src = os.path.join(source, transcript)
        if not os.path.isfile(src):
            continue
        target.mkdir(exist_ok=True)
        shutil.copy2(src, target / transcript)
        copied.append(transcript)
    return copied
