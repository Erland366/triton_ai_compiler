"""The antigravity provider: Antigravity CLI (`agy`) driven in headless print mode.

Antigravity logs in with the user's own subscription
(docs/adr/0004-restricted-antigravity-agent.md). Built-in tools are blocked at two
layers -- `--settings` permission deny rules and a `PreToolUse` hook -- while
utils/candidate_session.py is exposed over a local Streamable HTTP MCP server.
Time is counted as active time, excluding waits for quota windows to reset. Run it
only inside the agent container (containers/agent_mi210.sh), after user approval.
"""

import asyncio
import contextlib
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import uvicorn

from utils.candidate_session import SERVER_NAME, allowed_tool_names, build_mcp_server

DEFAULT_LIMIT_WAIT = 30 * 60
STARTUP_RETRIES = 5
STARTUP_RETRY_WAIT = 60
STREAM_LIMIT = 16 * 1024 * 1024
AUTH_FILES = (
    "antigravity-oauth-token-unified",
    "antigravity-oauth-token-unified-session",
    "antigravity_state.pbtxt",
    "jetski_state.pbtxt",
    "installation_id",
)
SYNC_AUTH_FILES = (
    "antigravity-oauth-token-unified",
    "antigravity-oauth-token-unified-session",
)
RATE_LIMIT_RE = re.compile(
    r"rate.?limit|quota|429|resource.?exhausted|limit.?reached|too many requests",
    re.IGNORECASE,
)
RESET_UTC_RE = re.compile(r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+UTC")

PRE_TOOL_HOOK_SOURCE = """import json
import sys

allowed_server = sys.argv[1]
allowed_tools = set(sys.argv[2:])
payload = json.load(sys.stdin)
tool_call = payload.get("toolCall") or {}
name = tool_call.get("name", "")
args = tool_call.get("args") or {}
if (
    name == "call_mcp_tool"
    and args.get("ServerName") == allowed_server
    and args.get("ToolName") in allowed_tools
):
    print(json.dumps({"decision": "allow"}))
else:
    print(
        json.dumps(
            {
                "decision": "deny",
                "reason": (
                    f"Only {allowed_server} MCP tools are permitted; "
                    f"{name} is disabled."
                ),
            }
        )
    )
"""


def agy_bin():
    binary = os.environ.get("TAIC_AGY_BIN") or shutil.which("agy")
    if not binary or not os.path.isfile(binary):
        raise FileNotFoundError(
            "Antigravity CLI (`agy`) not found. Set TAIC_AGY_BIN or put `agy` on PATH."
        )
    return binary


def agy_version():
    done = subprocess.run(
        [agy_bin(), "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    return done.stdout.strip()


def find_auth_dir():
    raw = os.environ.get("TAIC_ANTIGRAVITY_LOGIN_DIR")
    if not raw:
        raise RuntimeError(
            "TAIC_ANTIGRAVITY_LOGIN_DIR is not set. Mount the dedicated Antigravity "
            "login folder at /login (containers/run.conf)."
        )
    root = Path(raw)
    for candidate in (root / ".gemini" / "antigravity-cli", root):
        if (candidate / "antigravity-oauth-token-unified").is_file():
            return candidate
    raise FileNotFoundError(
        f"No Antigravity login token found under {root}. Sign in first with: "
        f"HOME={root} agy login --no-browser"
    )


def merge_no_proxy(existing):
    entries = [part.strip() for part in (existing or "").split(",") if part.strip()]
    for host in ("127.0.0.1", "localhost"):
        if host not in entries:
            entries.append(host)
    return ",".join(entries)


def permission_settings():
    return json.dumps(
        {
            "permissions": {
                "allow": [f"mcp({SERVER_NAME}/*)"],
                "deny": [
                    "command(*)",
                    "read_file(*)",
                    "write_file(*)",
                    "read_url(*)",
                    "execute_url(*)",
                ],
            }
        }
    )


class LocalMcpServer:
    """In-process Streamable HTTP MCP server bound to an ephemeral localhost port."""

    def __init__(self, session):
        self.session = session
        self.url = None
        self._sock = None
        self._server = None
        self._task = None

    async def __aenter__(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(64)
        sock.setblocking(False)
        port = sock.getsockname()[1]
        app = build_mcp_server(self.session).streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
        )
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
        self._sock = sock
        self._server = uvicorn.Server(config)
        self._task = asyncio.create_task(self._server.serve(sockets=[sock]))
        while not self._server.started:
            if self._task.done():
                self._task.result()
                raise RuntimeError("Local MCP server exited before starting.")
            await asyncio.sleep(0.02)
        self.url = f"http://127.0.0.1:{port}/mcp"
        return self

    async def __aexit__(self, *_exc):
        if self._server is not None:
            self._server.should_exit = True
        if self._task is not None:
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(self._task, timeout=5.0)
        if self._sock is not None:
            self._sock.close()


class IsolatedAgyHome:
    """Per-run isolated HOME for `agy` so concurrent runs never share config or ports."""

    def __init__(self, auth_dir, mcp_url, system_prompt, allowed_names):
        self.auth_dir = auth_dir
        self.mcp_url = mcp_url
        self.system_prompt = system_prompt
        self.allowed_names = tuple(allowed_names)
        self._tmp = None
        self.home = None
        self.cli_dir = None
        self._initial_mtimes = {}

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="taic_agy_home_")
        self.home = Path(self._tmp.name)
        self.cli_dir = self.home / ".gemini" / "antigravity-cli"
        cfg_dir = self.home / ".gemini" / "config"
        (cfg_dir / "agents").mkdir(parents=True)
        self.cli_dir.mkdir(parents=True)
        for name in AUTH_FILES:
            src = self.auth_dir / name
            if src.is_file():
                dst = self.cli_dir / name
                shutil.copy2(src, dst)
                self._initial_mtimes[name] = dst.stat().st_mtime_ns
        (cfg_dir / "mcp_config.json").write_text(
            json.dumps({"mcpServers": {SERVER_NAME: {"url": self.mcp_url}}}, indent=2)
            + "\n"
        )
        hook_script = self.home / "deny_builtin_tools.py"
        hook_script.write_text(PRE_TOOL_HOOK_SOURCE)
        hook_args = " ".join(
            shlex.quote(arg)
            for arg in (
                sys.executable,
                str(hook_script),
                SERVER_NAME,
                *self.allowed_names,
            )
        )
        (cfg_dir / "hooks.json").write_text(
            json.dumps(
                {
                    "taic-only": {
                        "PreToolUse": [
                            {
                                "matcher": "*",
                                "hooks": [{"type": "command", "command": hook_args}],
                            }
                        ]
                    }
                },
                indent=2,
            )
            + "\n"
        )
        tool_signatures = [
            '- `read_candidate`: `{"start_line": int, "end_line": int}`',
            '- `apply_patch`: `{"patch": str}`',
            "- `quick_check`: `{}`",
            "- `verify`: `{}`",
            '- `reset`: `{"candidate_id": int}`',
        ]
        if "list_skill_files" in self.allowed_names:
            tool_signatures += [
                '- `list_skill_files`: `{"skill": str, "path_prefix": str}`',
                (
                    '- `read_skill_file`: `{"skill": str, "path": str, '
                    '"start_line": int, "end_line": int}`'
                ),
            ]
        agent_doc = (
            "---\n"
            "name: taic\n"
            "description: Restricted GPU compiler agent using only taic MCP tools.\n"
            "---\n\n"
            f"{self.system_prompt}\n\n"
            "All built-in shell, file, web, and subagent tools are disabled. "
            f"Use only `call_mcp_tool` on server `{SERVER_NAME}` with these "
            "exact argument schemas (do not try to `read_file` schema files):\n"
            + "\n".join(tool_signatures)
            + "\n"
        )
        (cfg_dir / "agents" / "taic.md").write_text(agent_doc)
        return self

    def __exit__(self, *_exc):
        self.sync_auth()
        if self._tmp is not None:
            self._tmp.cleanup()

    def env(self):
        env = dict(os.environ, HOME=str(self.home))
        no_proxy = merge_no_proxy(env.get("no_proxy") or env.get("NO_PROXY"))
        env["no_proxy"] = no_proxy
        env["NO_PROXY"] = no_proxy
        return env

    def sync_auth(self):
        if self.cli_dir is None:
            return
        for name in SYNC_AUTH_FILES:
            src = self.cli_dir / name
            if not src.is_file():
                continue
            if src.stat().st_mtime_ns == self._initial_mtimes.get(name):
                continue
            tmp_dst = self.auth_dir / f".{name}.{os.getpid()}.tmp"
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, self.auth_dir / name)
            self._initial_mtimes[name] = src.stat().st_mtime_ns

    def save_transcripts(self, run_dir, conversation_ids):
        if self.cli_dir is None or not conversation_ids:
            return []
        target = run_dir / "antigravity_transcripts"
        copied = []
        for cid in sorted(conversation_ids):
            logs = self.cli_dir / "brain" / cid / ".system_generated" / "logs"
            src = logs / "transcript_full.jsonl"
            if not src.is_file():
                src = logs / "transcript.jsonl"
            if not src.is_file():
                continue
            target.mkdir(exist_ok=True)
            name = f"{cid}.jsonl"
            shutil.copy2(src, target / name)
            copied.append(name)
            pb_src = self.cli_dir / "conversations" / f"{cid}.pb"
            if pb_src.is_file():
                shutil.copy2(pb_src, target / f"{cid}.pb")
        return copied


def parse_reset_time(text, env):
    for candidate_text in (text or "",):
        match = RESET_UTC_RE.search(candidate_text)
        if match:
            dt = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
            return dt.timestamp()
    try:
        done = subprocess.run(
            [agy_bin(), "usage"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    times = []
    for match in RESET_UTC_RE.finditer(done.stdout):
        dt = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        if dt.timestamp() > time.time():
            times.append(dt.timestamp())
    return min(times) if times else None


def is_rate_limit_error(text):
    return bool(text and RATE_LIMIT_RE.search(text))


def is_startup_failure(returncode, saw_init, saw_result, stderr_text):
    if returncode == 0 or saw_result:
        return False
    if not saw_init:
        return True
    lower = (stderr_text or "").lower()
    return any(
        hint in lower
        for hint in ("connection", "timeout", "temporarily unavailable", "eof")
    )


async def terminate_process(proc):
    if proc.returncode is not None:
        return
    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    try:
        await asyncio.wait_for(proc.wait(), timeout=10.0)
    except TimeoutError:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.wait()


async def run_one_session(session, agy_env, settings, prompt, resume, clock):
    """Run one `agy -p` turn until it completes, hits a quota limit, or runs out of time.

    Returns (outcome, conversation_id, resets_at), outcome being "ended",
    "rate_limited", "time", "startup_error", or "error".
    """
    cmd = [
        agy_bin(),
        "--no-server",
        "--model",
        settings["model"],
        "--agent",
        "taic",
        "--disable-slash-commands",
        "--settings",
        permission_settings(),
        "--output-format",
        "stream-json",
    ]
    if settings.get("effort"):
        cmd += ["--effort", settings["effort"]]
    if resume:
        cmd += ["--resume", resume]
    cmd += ["-p", prompt]

    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(session.run_dir),
        env=agy_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=STREAM_LIMIT,
    )
    outcome, conversation_id, resets_at = "ended", resume, None
    saw_init, saw_result = False, False
    allowed = set(allowed_tool_names(session.skills))
    step_texts = {}
    error_detail = ""

    async def stop_when_out_of_time():
        nonlocal outcome
        while clock.remaining() > 0:
            await asyncio.sleep(min(30.0, max(1.0, clock.remaining())))
        outcome = "time"
        session.log("time_limit_reached", active_seconds=clock.active())
        await terminate_process(proc)

    stderr_task = asyncio.create_task(proc.stderr.read())
    watchdog = asyncio.create_task(stop_when_out_of_time())
    try:
        async for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                session.log("stdout_non_json", line=line[:500])
                continue
            kind = event.get("event")
            if kind == "init":
                saw_init = True
                conversation_id = event.get("conversation_id") or conversation_id
                init_info = event.get("init") or {}
                session.log(
                    "init",
                    session_id=conversation_id,
                    model=init_info.get("model"),
                    agent=init_info.get("agent"),
                    permission_mode=init_info.get("permission_mode"),
                )
            elif kind == "step_update":
                step = event.get("step_update") or {}
                step_type = step.get("step_type")
                state = step.get("state")
                idx = step.get("step_index")
                if step_type == "agent_response":
                    delta = step.get("text_delta") or ""
                    if delta:
                        step_texts[idx] = step_texts.get(idx, "") + delta
                    if state == "DONE":
                        text = step_texts.pop(idx, "")
                        if text.strip():
                            session.log("text", text=text)
                elif step_type == "tool" and state == "ACTIVE":
                    info = step.get("tool_info") or {}
                    tool_name = step.get("tool_name") or info.get("name") or ""
                    params = info.get("parameters") or {}
                    session.log(
                        "tool_use",
                        name=tool_name,
                        input=json.dumps(params),
                    )
                elif step_type == "tool" and state == "DONE":
                    info = step.get("tool_info") or {}
                    tool_name = step.get("tool_name") or info.get("name") or ""
                    params = info.get("parameters") or {}
                    is_allowed = (
                        tool_name == "call_mcp_tool"
                        and params.get("ServerName") == SERVER_NAME
                        and params.get("ToolName") in allowed
                    )
                    if not is_allowed and not info.get("error"):
                        session.log(
                            "unexpected_tool",
                            name=tool_name,
                            input=json.dumps(params),
                        )
                        await terminate_process(proc)
                        raise RuntimeError(
                            f"Antigravity executed a disallowed tool: {tool_name}"
                        )
            elif kind == "result":
                saw_result = True
                res = event.get("result") or {}
                conversation_id = res.get("conversation_id") or conversation_id
                status = res.get("status") or ""
                is_error = status != "SUCCESS"
                error_detail = str(res.get("error") or "")
                session.log(
                    "result",
                    subtype=status,
                    is_error=is_error,
                    num_turns=res.get("num_turns"),
                    duration_ms=int((res.get("duration_seconds") or 0) * 1000),
                    session_id=conversation_id,
                    usage=res.get("usage"),
                    error=error_detail or None,
                )
                if is_error and outcome != "time":
                    if is_rate_limit_error(error_detail):
                        outcome = "rate_limited"
                        resets_at = parse_reset_time(error_detail, agy_env)
                    else:
                        outcome = "error"
        await proc.wait()
        stderr_text = (await stderr_task).decode("utf-8", errors="replace").strip()
        if stderr_text:
            session.log("stderr", text=stderr_text[-2000:])
        if outcome != "time":
            if is_rate_limit_error(stderr_text) and outcome != "rate_limited":
                outcome = "rate_limited"
                resets_at = parse_reset_time(stderr_text, agy_env)
            elif is_startup_failure(proc.returncode, saw_init, saw_result, stderr_text):
                outcome = "startup_error"
            elif proc.returncode != 0 and outcome == "ended":
                outcome = "error"
    finally:
        watchdog.cancel()
        if not stderr_task.done():
            stderr_task.cancel()
        await terminate_process(proc)
    return outcome, conversation_id, resets_at


async def run_sessions(
    session, settings, system_prompt, prompt, clock, continue_prompt
):
    """Keep Antigravity working until active time or max_sessions are exhausted.

    Returns (stopped_reason, saved_transcript_filenames).
    """
    auth_dir = find_auth_dir()
    seen_ids = set()
    saved = []
    async with LocalMcpServer(session) as mcp_server:
        with IsolatedAgyHome(
            auth_dir,
            mcp_server.url,
            system_prompt,
            allowed_tool_names(session.skills),
        ) as agy_home:
            agy_env = agy_home.env()
            resume = None
            stopped = "sessions_exhausted"
            try:
                for number in range(settings["max_sessions"]):
                    if clock.remaining() <= 0:
                        stopped = "time"
                        break
                    session.log(
                        "session_start",
                        number=number,
                        resume=resume,
                        active_seconds=clock.active(),
                    )
                    outcome, resets_at = "error", None
                    for attempt in range(STARTUP_RETRIES + 1):
                        outcome, conversation_id, resets_at = await run_one_session(
                            session, agy_env, settings, prompt, resume, clock
                        )
                        if conversation_id:
                            resume = conversation_id
                            seen_ids.add(conversation_id)
                        if outcome != "startup_error" or attempt == STARTUP_RETRIES:
                            break
                        wait = STARTUP_RETRY_WAIT * 2**attempt
                        session.log(
                            "startup_retry",
                            attempt=attempt + 1,
                            wait_seconds=wait,
                            error="agy exited before completing startup",
                        )
                        await clock.pause_until(time.time() + wait - 60.0)
                    if outcome == "startup_error":
                        outcome = "error"
                    session.log("session_end", number=number, outcome=outcome)
                    agy_home.sync_auth()
                    saved = agy_home.save_transcripts(session.run_dir, seen_ids)
                    if outcome in ("time", "error"):
                        stopped = outcome
                        break
                    if outcome == "rate_limited":
                        wait_until = resets_at or time.time() + DEFAULT_LIMIT_WAIT
                        session.log("pause", until=wait_until)
                        await clock.pause_until(wait_until)
                        prompt = "The usage limit has reset. Continue from where you stopped."
                        continue
                    prompt = continue_prompt()
            finally:
                agy_home.sync_auth()
                saved = agy_home.save_transcripts(session.run_dir, seen_ids)
    return stopped, saved
