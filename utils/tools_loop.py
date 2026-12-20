"""The tool-driven loop (--loop tools): the model decides the order of its steps.

The model gets one candidate file and the five tools of utils/candidate_session.py,
and works until it is out of active time or sessions. Correctness is bit equality
with a stored reference capture (ptx_gym.BitEqualityEvaluator); speed counts only for
exact candidates. Every run writes to its own folder: trace.jsonl, every checked
candidate with its report, native/, result.json, and claude_transcripts/.
"""

import asyncio
import json
import secrets
import time
from datetime import UTC, datetime

from ptx_gym.evaluation.bit_equality_verifier import BitEqualityEvaluator, summary
from ptx_gym.kernels.bf16 import KERNELS

from prompts.bit_equality import SYSTEM_PROMPT, exact_start_prompt, task_prompt
from utils.candidate_session import SKILL_DIRECTORIES, CandidateSession, detail


class Clock:
    """Active time: wall time minus the time spent waiting out usage limits."""

    def __init__(self, hours):
        self.budget = hours * 3600
        self.started = time.monotonic()
        self.paused = 0.0

    def active(self):
        return time.monotonic() - self.started - self.paused

    def remaining(self):
        return self.budget - self.active()

    async def pause_until(self, resets_at):
        began = time.monotonic()
        await asyncio.sleep(max(60.0, resets_at - time.time() + 60.0))
        self.paused += time.monotonic() - began


SKILL_PROMPT = """
## Reference documentation

`list_skill_files` and `read_skill_file` read the {names} skill: LLVM's own
documentation for the AMDGPU backend, LLVM IR, the `llvm.amdgcn.*` intrinsics, and
gfx90a assembly, at the LLVM commit this Triton builds against. Read its `SKILL.md`
first; it says which folder answers which question.
""".strip()


def continue_prompt(session):
    best = session.verified.get(session.best_id)
    return (
        "You ended your turn, but time remains. The best candidate so far is "
        f"{session.best_id}: {summary(best[1]) if best else 'none verified yet'}. "
        "If no candidate is exact yet, keep working toward an exact match. If one "
        "is exact, make it faster while keeping it exact."
    )


def run_tools_loop(args):
    if args.kernel not in KERNELS:
        raise ValueError(
            f"--loop tools needs a bit-equality kernel, one of {sorted(KERNELS)}."
        )
    capture = args.capture.resolve()
    manifest = json.loads((capture / "manifest.json").read_text())
    config = manifest["kernels"][args.kernel]["configs"]["tuned"]["config"]
    evaluator = BitEqualityEvaluator(
        KERNELS[args.kernel], capture=capture, timeout=args.verify_timeout
    )
    stamp = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(3)}"
    run_dir = (args.trace_path / f"{stamp}_{args.kernel}").resolve()
    native_dir = run_dir / "native"
    native = evaluator.score_file(dump_native=native_dir)
    if native["status"] != "ok":
        raise RuntimeError(f"Native kernel failed to verify: {summary(native)}")
    start_text = (native_dir / f"kernel.{args.stage}").read_text()
    if args.start_candidate is not None:
        if args.start_candidate.suffix != f".{args.stage}":
            raise ValueError(f"--start-candidate must be a .{args.stage} file.")
        start_text = args.start_candidate.read_text()
    skills = {"amdgpu": SKILL_DIRECTORIES["amdgpu"]} if args.enable_amdgpu_skill else {}
    session = CandidateSession(run_dir, evaluator, args.stage, start_text, skills)
    system_prompt = SYSTEM_PROMPT
    if skills:
        system_prompt += "\n\n" + SKILL_PROMPT.format(names=", ".join(sorted(skills)))
    settings = {
        "model": args.model,
        "effort": args.reasoning_effort,
        "max_turns": args.max_turns,
        "max_sessions": args.max_sessions,
    }
    if args.provider == "antigravity":
        from utils import antigravity as provider_mod

        sdk_version = "dry_run" if args.dry_run else provider_mod.agy_version()
    else:
        from utils import claude_code as provider_mod

        sdk_version = provider_mod.SDK_VERSION
    session.log("start", provider=args.provider, sdk=sdk_version, kernel=args.kernel,
                capture=manifest["name"], stage=args.stage, model=args.model,
                effort=args.reasoning_effort, hours=args.hours, dry_run=args.dry_run,
                native=summary(native), start_candidate=str(args.start_candidate),
                reference_file=str(args.reference_file),
                reference_title=args.reference_title,
                skills=sorted(skills))  # fmt: skip
    start_summary = detail(native)
    if args.start_candidate is not None:
        print(session.verify())
        start = session.verified[0][1]
        if start["status"] != "ok" or not start["exact"]:
            raise RuntimeError(f"The start candidate is not exact: {summary(start)}")
        start_summary = detail(start)
    make_prompt = exact_start_prompt if args.start_candidate else task_prompt
    prompt = make_prompt(
        KERNELS[args.kernel], config, args.stage, session.candidate_name,
        start_summary, len(session.current.splitlines()),
    )  # fmt: skip
    if args.reference_file is not None:
        prompt += (
            f"\n\n## {args.reference_title}\n\n```\n"
            f"{args.reference_file.read_text().rstrip()}\n```"
        )
    clock = Clock(args.hours)
    stopped = "dry_run"
    if args.dry_run:
        print(session.read(1, 5))
        print(session.verify())
    else:
        try:
            outcome = asyncio.run(
                provider_mod.run_sessions(
                    session, settings, system_prompt, prompt, clock,
                    lambda: continue_prompt(session),
                )
            )  # fmt: skip
            stopped = outcome[0] if isinstance(outcome, tuple) else outcome
        except BaseException as exc:  # noqa: BLE001 - record every stop in result.json
            stopped = f"crashed: {type(exc).__name__}: {exc}"[:500]
            session.log("crashed", error=stopped)
    best = session.verified.get(session.best_id)
    result = {
        "run_dir": str(run_dir),
        "provider": args.provider,
        "stopped": stopped,
        "active_seconds": clock.active(),
        "paused_seconds": clock.paused,
        "wall_seconds": clock.active() + clock.paused,
        "verified_candidates": len(session.verified),
        "best_candidate": session.best_id,
        "best_summary": summary(best[1]) if best else None,
        "native_summary": summary(native),
    }
    if args.provider == "antigravity":
        transcript_dir = run_dir / "antigravity_transcripts"
        result["antigravity_transcripts"] = (
            sorted(p.name for p in transcript_dir.glob("*.jsonl"))
            if transcript_dir.is_dir()
            else []
        )
    else:
        result["claude_transcripts"] = provider_mod.save_transcripts(run_dir)
    (run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
