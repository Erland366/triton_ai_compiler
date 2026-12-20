"""Replay an agent run into a git repository: one commit per change the agent made.

    python -m utils.history RUN_DIR [--force]

Reads transcripts in RUN_DIR/claude_transcripts/ or RUN_DIR/antigravity_transcripts/
and writes RUN_DIR/history/, a git repository with one file, candidate.<stage>. The
first commit is the run's starting code; every patch the agent applied and every reset
it made is a commit, with the agent's preceding reasoning as the message; every quick
check and verification is a tag (quick-N, candidate-N) carrying its result. At every
check the replayed file must equal the candidate the harness saved then, or the replay
stops.

Browse it with, for example:
    git -C RUN_DIR/history log --stat --decorate
    git -C RUN_DIR/history diff candidate-2 candidate-3
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHECK_RESULT = re.compile(r"^(Quick check|Candidate) (\d+): (.*)$", re.MULTILINE)
GIT_IDENTITY = [
    "-c", "user.name=taic agent", "-c", "user.email=agent@taic.invalid",
    "-c", "commit.gpgsign=false", "-c", "tag.gpgsign=false",
]  # fmt: skip


def git(repo, *args, message=None):
    subprocess.run(
        ["git", *GIT_IDENTITY, "-C", str(repo), *args],
        input=message, text=True, capture_output=True, check=True,
    )  # fmt: skip


def result_text(content):
    if isinstance(content, str):
        return content
    return "\n".join(block.get("text", "") for block in content or [])


def read_events(transcripts, session_ids=None):
    """Tool calls in order, each with its result, and the reasoning that preceded it."""
    paths = sorted(transcripts.glob("*.jsonl"))
    if session_ids:
        matched = [path for path in paths if path.stem in session_ids]
        if matched:
            paths = matched
    rows = []
    for path in paths:
        rows += [json.loads(line) for line in path.read_text().splitlines() if line]
    rows.sort(key=lambda row: row.get("timestamp", ""))
    calls, results, reasoning = [], {}, []
    seen = set()
    for row in rows:
        content = (row.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            kind = block.get("type")
            if kind == "tool_result":
                results.setdefault(block["tool_use_id"], block)
            elif row.get("type") != "assistant":
                continue
            elif kind in ("text", "thinking"):
                text = block.get("text") or block.get("thinking") or ""
                if text.strip():
                    reasoning.append(text.strip())
            elif kind == "tool_use" and block["id"] not in seen:
                seen.add(block["id"])
                calls.append((block, row.get("timestamp", ""), reasoning))
                reasoning = []
    return [(call, time, why, results.get(call["id"])) for call, time, why in calls]


def read_antigravity_events(transcripts, session_ids=None):
    """Tool calls in order from Antigravity's transcript_full.jsonl files."""
    paths = sorted(transcripts.glob("*.jsonl"))
    if session_ids:
        matched = [path for path in paths if path.stem in session_ids]
        if matched:
            paths = matched
    events = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        rows.sort(key=lambda row: row.get("step_index", 0))
        reasoning = []
        i = 0
        while i < len(rows):
            row = rows[i]
            if row.get("type") != "PLANNER_RESPONSE":
                i += 1
                continue
            for field in ("thinking", "content"):
                text = (row.get(field) or "").strip()
                if text:
                    reasoning.append(text)
            tool_calls = row.get("tool_calls") or []
            results = []
            j = i + 1
            while j < len(rows) and len(results) < len(tool_calls):
                if rows[j].get("type") == "GENERIC":
                    results.append(rows[j])
                elif rows[j].get("type") in ("PLANNER_RESPONSE", "USER_INPUT"):
                    break
                j += 1
            for idx, tc in enumerate(tool_calls):
                args = tc.get("args") or {}
                if (
                    tc.get("name") != "call_mcp_tool"
                    or args.get("ServerName") != "taic"
                ):
                    continue
                tool_name = args.get("ToolName") or ""
                tool_args = args.get("Arguments") or {}
                res_row = results[idx] if idx < len(results) else None
                content = (res_row or {}).get("content") or ""
                failed = res_row is None or res_row.get("status") != "DONE"
                if not failed:
                    if tool_name == "apply_patch":
                        failed = "Applied. " not in content
                    elif tool_name == "reset":
                        failed = (
                            "Current candidate is now a copy of candidate "
                            not in content
                        )
                    elif tool_name in ("quick_check", "verify"):
                        failed = CHECK_RESULT.search(content) is None
                events.append(
                    (
                        {"name": tool_name, "input": tool_args},
                        row.get("created_at", ""),
                        reasoning,
                        {"content": content, "is_error": failed},
                    )
                )
                reasoning = []
            i = max(i + 1, j)
    return events


def transcript_source(run_dir):
    for folder, reader in (
        ("claude_transcripts", read_events),
        ("antigravity_transcripts", read_antigravity_events),
    ):
        path = run_dir / folder
        if path.is_dir() and any(path.glob("*.jsonl")):
            return path, reader
    raise FileNotFoundError(
        f"Neither {run_dir}/claude_transcripts nor "
        f"{run_dir}/antigravity_transcripts contains any transcripts."
    )


def apply_patch(text, patch, name):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / name
        path.write_text(text)
        done = subprocess.run(
            ["patch", "--batch", "--forward", "--strip=0", "--input=-"],
            cwd=directory, input=patch, text=True, capture_output=True, check=False,
        )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError(
                f"A patch the harness accepted failed to replay: {done.stdout}"
            )
        return path.read_text()


def starting_code(run_dir, stage):
    trace = [
        json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines()
    ]
    start = next(event for event in trace if event["event"] == "start")
    if start.get("start_candidate") not in (None, "None"):
        return (
            run_dir / "candidates" / f"000.{stage}"
        ).read_text(), "exact start kernel"
    return (run_dir / "native" / f"kernel.{stage}").read_text(), "native AMD Triton"


def replay(run_dir, force):
    trace = [
        json.loads(line)
        for line in (run_dir / "trace.jsonl").read_text().splitlines()
        if line
    ]
    stage = next(event["stage"] for event in trace if event["event"] == "start")
    session_ids = {
        event.get("session_id") or event.get("resume")
        for event in trace
        if event.get("session_id") or event.get("resume")
    }
    name = f"candidate.{stage}"
    repo = run_dir / "history"
    if repo.exists():
        if not force:
            raise FileExistsError(f"{repo} exists; pass --force to rebuild it.")
        shutil.rmtree(repo)
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    current, origin = starting_code(run_dir, stage)
    (repo / name).write_text(current)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-F", "-", message=f"Start: {origin}\n")
    commits, checks = 0, 0
    transcripts_dir, reader = transcript_source(run_dir)
    for call, time, why, result in reader(transcripts_dir, session_ids):
        tool = call["name"].rsplit("__", 1)[-1]
        text = result_text(result.get("content")) if result else ""
        failed = result is None or result.get("is_error")
        reason = "\n\n".join(why)[:6000]
        if tool == "apply_patch" and not failed:
            current = apply_patch(current, call["input"]["patch"], name)
            title = f"Patch {commits + 1} at {time[11:19]}"
        elif tool == "reset" and not failed:
            number = call["input"]["candidate_id"]
            current = (run_dir / "candidates" / f"{number:03d}.{stage}").read_text()
            title = f"Reset to candidate {number} at {time[11:19]}"
        elif tool in ("quick_check", "verify") and not failed:
            match = CHECK_RESULT.search(text)
            if match is None:
                continue
            folder = "quick" if match.group(1) == "Quick check" else "candidates"
            saved = (
                run_dir / folder / f"{int(match.group(2)):03d}.{stage}"
            ).read_text()
            if saved != current:
                raise RuntimeError(
                    f"Replay differs from the saved {folder}/{match.group(2)}."
                )
            tag = f"{'quick' if folder == 'quick' else 'candidate'}-{match.group(2)}"
            git(repo, "tag", "-a", tag, "-F", "-", message=f"{match.group(3)}\n")
            checks += 1
            continue
        else:
            continue
        (repo / name).write_text(current)
        git(repo, "add", name)
        git(
            repo,
            "commit",
            "-q",
            "--allow-empty",
            "-F",
            "-",
            message=f"{title}\n\n{reason}\n",
        )
        commits += 1
    return repo, commits, checks


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    transcript_source(args.run_dir)
    repo, commits, checks = replay(args.run_dir, args.force)
    print(f"{repo}: {commits} changes committed, {checks} checks tagged and matched")
    return 0


if __name__ == "__main__":
    sys.exit(main())
