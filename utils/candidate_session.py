"""One candidate file that a model edits through tools, checked for bit equality.

The tool-driven loop (--loop tools) gives the model five tools on this session:
read_candidate, apply_patch, quick_check, verify and reset. Every verified and
quick-checked candidate is saved in the run folder with its report.

With skills enabled (--enable-amdgpu-skill), two read-only tools are added,
list_skill_files and read_skill_file, as in the original's OpenRouter path; they read
only files inside the enabled skill folders.
"""

import asyncio
import json
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from claude_agent_sdk import create_sdk_mcp_server, tool
from ptx_gym.evaluation.bit_equality_verifier import summary

SERVER_NAME = "taic"
TOOL_NAMES = ("read_candidate", "apply_patch", "quick_check", "verify", "reset")
SKILL_TOOL_NAMES = ("list_skill_files", "read_skill_file")
MAX_LINES_PER_READ = 400
MAX_SKILL_FILES_LISTED = 500
SKILL_DIRECTORIES = {
    "amdgpu": Path(__file__).resolve().parents[1]
    / "skills"
    / "ptx_skills"
    / "amdgpu_skill",
}


def allowed_tool_names(skills):
    return TOOL_NAMES + (SKILL_TOOL_NAMES if skills else ())


def allowed_tools(skills):
    return tuple(f"mcp__{SERVER_NAME}__{name}" for name in allowed_tool_names(skills))


def skill_directory(skill, skills):
    if skill not in skills:
        raise ValueError(f"Unknown skill {skill!r}; available: {sorted(skills)}.")
    return skills[skill].resolve()


def list_skill_files(skills, skill, path_prefix=""):
    root = skill_directory(skill, skills)
    if Path(path_prefix).is_absolute() or ".." in Path(path_prefix).parts:
        raise ValueError("path_prefix must be a relative path within the skill.")
    files = sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and str(path.relative_to(root)).startswith(path_prefix)
    )
    shown = files[:MAX_SKILL_FILES_LISTED]
    more = len(files) - len(shown)
    tail = f"\n... {more} more; narrow path_prefix." if more else ""
    return f"{skill}: {len(files)} files\n" + "\n".join(shown) + tail


def read_skill_file(skills, skill, path, start_line=1, end_line=None):
    root = skill_directory(skill, skills)
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError("Skill paths must stay within the skill.")
    if not candidate.is_file():
        raise ValueError(f"Skill file not found: {path}")
    lines = candidate.read_text(encoding="utf-8").splitlines()
    start = max(1, start_line)
    end = min(len(lines), end_line or len(lines), start + MAX_LINES_PER_READ - 1)
    shown = "\n".join(f"{n:6d}  {lines[n - 1]}" for n in range(start, end + 1))
    return f"{skill}/{path}: lines {start}-{end} of {len(lines)}\n{shown}"


def detail(report):
    lines = [summary(report)]
    if report["status"] == "ok":
        for result in report["visible"]["per_input"]:
            lines.append(
                f"  {result['name']}: "
                f"{result['bit_equal'] / result['values']:.4%} bit-equal, "
                f"{result['within_1_step'] / result['values']:.4%} within 1 step, "
                f"max {result['max_steps']} steps"
                + ("" if result["nan_positions_agree"] else ", NaN positions differ")
            )
    return "\n".join(lines)


def rank(report):
    if report["status"] != "ok":
        return (0, 0.0, 0.0, 0.0)
    exact = report["exact"]
    return (
        int(exact),
        -report["latency_ms"] if exact else 0.0,
        report["visible"]["bit_equal_fraction"],
        report["visible"]["within_1_step_fraction"],
    )


class CandidateSession:
    def __init__(self, run_dir, evaluator, stage, start_text, skills=None):
        self.run_dir, self.evaluator, self.stage = run_dir, evaluator, stage
        self.skills = dict(skills or {})
        for name, directory in self.skills.items():
            if not (directory / "SKILL.md").is_file():
                raise FileNotFoundError(
                    f"Skill {name!r} has no SKILL.md in {directory}."
                )
        self.candidate_name = f"candidate.{stage}"
        self.current = start_text
        self.verified = {}
        self.best_id = None
        (run_dir / "candidates").mkdir(parents=True)
        self.trace = (run_dir / "trace.jsonl").open("a")

    def log(self, event, **fields):
        record = {"time": datetime.now(UTC).isoformat(), "event": event, **fields}
        self.trace.write(json.dumps(record) + "\n")
        self.trace.flush()

    def read(self, start_line, end_line):
        lines = self.current.splitlines()
        start = max(1, start_line)
        end = min(len(lines), end_line, start + MAX_LINES_PER_READ - 1)
        shown = "\n".join(f"{n:6d}  {lines[n - 1]}" for n in range(start, end + 1))
        return f"{self.candidate_name}: lines {start}-{end} of {len(lines)}\n{shown}"

    def apply_patch(self, patch):
        headers = [
            line for line in patch.splitlines() if line.startswith(("--- ", "+++ "))
        ]
        expected = [f"--- {self.candidate_name}", f"+++ {self.candidate_name}"]
        if [h.split("\t")[0] for h in headers] != expected:
            raise ValueError(
                f"Patch headers must be exactly {expected}, got {headers}."
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / self.candidate_name
            path.write_text(self.current)
            result = subprocess.run(
                ["patch", "--batch", "--forward", "--strip=0", "--input=-"],
                cwd=directory, input=patch, text=True, capture_output=True, check=False,
            )  # fmt: skip
            if result.returncode != 0:
                raise ValueError(
                    f"Patch did not apply: {(result.stdout + result.stderr).strip()}"
                )
            self.current = path.read_text()
        self.log("patch", lines=len(self.current.splitlines()))
        return f"Applied. {self.candidate_name} now has {len(self.current.splitlines())} lines."

    def verify(self):
        candidate_id = len(self.verified)
        path = self.run_dir / "candidates" / f"{candidate_id:03d}.{self.stage}"
        path.write_text(self.current)
        report = self.evaluator.score_file(path)
        (path.with_suffix(".json")).write_text(json.dumps(report, indent=2) + "\n")
        self.verified[candidate_id] = (self.current, report)
        if self.best_id is None or rank(report) > rank(self.verified[self.best_id][1]):
            self.best_id = candidate_id
        self.log("verify", candidate=candidate_id, summary=summary(report))
        return f"Candidate {candidate_id}: {detail(report)}\nBest so far: candidate {self.best_id}."

    def quick_check(self):
        number = (
            sum(1 for _ in (self.run_dir / "quick").glob("*.json"))
            if (self.run_dir / "quick").exists()
            else 0
        )
        path = self.run_dir / "quick" / f"{number:03d}.{self.stage}"
        path.parent.mkdir(exist_ok=True)
        path.write_text(self.current)
        report = self.evaluator.score_file(path, quick=True)
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        self.log("quick_check", number=number, summary=summary(report))
        return f"Quick check {number}: {detail(report)}"

    def read_skill(self, action, args):
        if action == "list":
            text = list_skill_files(
                self.skills, args["skill"], args.get("path_prefix") or ""
            )
        else:
            text = read_skill_file(
                self.skills, args["skill"], args["path"],
                args.get("start_line") or 1, args.get("end_line"),
            )  # fmt: skip
        self.log("skill_" + action, skill=args["skill"],
                 path=args.get("path") or args.get("path_prefix") or "")  # fmt: skip
        return text

    def reset(self, candidate_id):
        if candidate_id not in self.verified:
            raise ValueError(
                f"No verified candidate {candidate_id}; have {sorted(self.verified)}."
            )
        self.current = self.verified[candidate_id][0]
        self.log("reset", candidate=candidate_id)
        return f"Current candidate is now a copy of candidate {candidate_id}."


def text_result(function):
    async def handler(args):
        try:
            return {
                "content": [
                    {"type": "text", "text": await asyncio.to_thread(function, args)}
                ]
            }
        except ValueError as exc:
            return {"content": [{"type": "text", "text": str(exc)}], "is_error": True}

    return handler


def build_server(session):
    tools = [
        tool("read_candidate", "Show numbered lines of the current candidate.",
             {"start_line": int, "end_line": int})(
            text_result(lambda a: session.read(a["start_line"], a["end_line"]))),
        tool("apply_patch", "Apply a unified diff to the current candidate.", {"patch": str})(
            text_result(lambda a: session.apply_patch(a["patch"]))),
        tool("quick_check", "Fast check of the current candidate on four inputs; never counts as exact.", {})(
            text_result(lambda a: session.quick_check())),
        tool("verify", "Compile, run, and compare the current candidate with A100.", {})(
            text_result(lambda a: session.verify())),
        tool("reset", "Make an earlier verified candidate current again.", {"candidate_id": int})(
            text_result(lambda a: session.reset(a["candidate_id"]))),
    ]  # fmt: skip
    if session.skills:
        names = ", ".join(sorted(session.skills))
        tools += [
            tool("list_skill_files",
                 f"List the reference files of a skill ({names}), optionally under a path prefix.",
                 {"skill": str, "path_prefix": str})(
                text_result(lambda a: session.read_skill("list", a))),
            tool("read_skill_file",
                 "Read numbered lines of one skill file returned by list_skill_files.",
                 {"skill": str, "path": str, "start_line": int, "end_line": int})(
                text_result(lambda a: session.read_skill("read", a))),
        ]  # fmt: skip
    return create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=tools)


def build_mcp_server(session):
    """Expose CandidateSession tools over MCPServer for Streamable HTTP clients."""
    from mcp.server.mcpserver import MCPServer

    server = MCPServer(SERVER_NAME)

    @server.tool(
        name="read_candidate",
        description="Show numbered lines of the current candidate.",
    )
    async def read_candidate(start_line: int, end_line: int) -> str:
        return await asyncio.to_thread(session.read, start_line, end_line)

    @server.tool(
        name="apply_patch",
        description="Apply a unified diff to the current candidate.",
    )
    async def apply_patch(patch: str) -> str:
        return await asyncio.to_thread(session.apply_patch, patch)

    @server.tool(
        name="quick_check",
        description=(
            "Fast check of the current candidate on four inputs; never counts as exact."
        ),
    )
    async def quick_check() -> str:
        return await asyncio.to_thread(session.quick_check)

    @server.tool(
        name="verify",
        description="Compile, run, and compare the current candidate with A100.",
    )
    async def verify() -> str:
        return await asyncio.to_thread(session.verify)

    @server.tool(
        name="reset",
        description="Make an earlier verified candidate current again.",
    )
    async def reset(candidate_id: int) -> str:
        return await asyncio.to_thread(session.reset, candidate_id)

    if session.skills:
        names = ", ".join(sorted(session.skills))

        @server.tool(
            name="list_skill_files",
            description=(
                f"List the reference files of a skill ({names}), "
                "optionally under a path prefix."
            ),
        )
        async def list_skill_files_tool(skill: str, path_prefix: str = "") -> str:
            return await asyncio.to_thread(
                session.read_skill,
                "list",
                {"skill": skill, "path_prefix": path_prefix},
            )

        @server.tool(
            name="read_skill_file",
            description=(
                "Read numbered lines of one skill file returned by list_skill_files."
            ),
        )
        async def read_skill_file_tool(
            skill: str,
            path: str,
            start_line: int = 1,
            end_line: int | None = None,
        ) -> str:
            return await asyncio.to_thread(
                session.read_skill,
                "read",
                {
                    "skill": skill,
                    "path": path,
                    "start_line": start_line,
                    "end_line": end_line,
                },
            )

    return server
