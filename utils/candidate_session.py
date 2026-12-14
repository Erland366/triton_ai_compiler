"""One candidate file that a model edits through tools, checked for bit equality.

The tool-driven loop (--loop tools) gives the model five tools on this session:
read_candidate, apply_patch, quick_check, verify and reset. Every verified and
quick-checked candidate is saved in the run folder with its report.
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
ALLOWED_TOOLS = tuple(f"mcp__{SERVER_NAME}__{name}" for name in TOOL_NAMES)
MAX_LINES_PER_READ = 400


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
    def __init__(self, run_dir, evaluator, stage, start_text):
        self.run_dir, self.evaluator, self.stage = run_dir, evaluator, stage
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
    return create_sdk_mcp_server(name=SERVER_NAME, version="1.0.0", tools=tools)
