"""Record what an NVIDIA GPU's approximate FP32 instructions return, bit for bit.

A kernel compiled for A100 contains a few instructions whose results no document
defines exactly. This probe runs each one directly, through inline PTX, so the
recorded bits come from the instruction and from no kernel under study.

One-input instructions (ex2, rcp, sqrt, rsqrt; each with and without .ftz) run on
all 2^32 FP32 bit patterns, NaNs and subnormals included. Input number i is the
value whose bits are i. Two-input division (div.full) cannot be exhaustive, so it
runs on three fixed sets of 2^24 pairs, built by integer arithmetic that gives the
same pairs on every machine (see division_pairs).

Outputs are cut into chunks of 2^24. For each chunk the report holds the SHA-256 of
the raw little-endian output bits: another implementation is equal on every input if
all its chunk hashes are equal. The bits themselves are saved losslessly, one file
per chunk, and read back with read_chunk, to show where an implementation differs.
Every chunk runs twice and must repeat.

    python -m probes.approx_instructions --out captures/approx_a100_<job>

Without an NVIDIA GPU, --compile-only compiles the same kernels for A100 and prints
the PTX and machine instructions they contain:

    python -m probes.approx_instructions --compile-only
"""

import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

CHUNK_BITS = 24
CHUNK = 1 << CHUNK_BITS
CHUNKS = 1 << (32 - CHUNK_BITS)
BLOCK = 1024
WORKERS = 8

UNARY = (
    "ex2.approx.f32",
    "ex2.approx.ftz.f32",
    "rcp.approx.f32",
    "rcp.approx.ftz.f32",
    "sqrt.approx.f32",
    "sqrt.approx.ftz.f32",
    "rsqrt.approx.f32",
    "rsqrt.approx.ftz.f32",
)
BINARY = ("div.full.f32", "div.full.ftz.f32")
PAIR_SETS = ("all_bits", "moderate", "edges")
# Machine instructions that do arithmetic; MUFU is the approximate-function unit.
MACHINE = re.compile(r"\b(MUFU\.\w+|FMUL|FADD|FFMA|RRO\S*|CALL\S*)")


# Inputs and outputs stay integers outside the instruction, so no other operation can
# change a NaN's bits.
@triton.jit
def unary_kernel(
    out_ptr, chunk, ASM: tl.constexpr, SHIFT: tl.constexpr, BLOCK: tl.constexpr
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = ((chunk << SHIFT) + index).to(tl.float32, bitcast=True)
    y = tl.inline_asm_elementwise(
        ASM, "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(out_ptr + index, y.to(tl.int32, bitcast=True))


@triton.jit
def binary_kernel(out_ptr, a_ptr, b_ptr, ASM: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(a_ptr + index).to(tl.float32, bitcast=True)
    b = tl.load(b_ptr + index).to(tl.float32, bitcast=True)
    y = tl.inline_asm_elementwise(
        ASM, "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )
    tl.store(out_ptr + index, y.to(tl.int32, bitcast=True))


def asm_text(instruction):
    return f"{instruction} $0, $1{', $2' if instruction in BINARY else ''};"


def mix(x):
    """32-bit integer mixer (MurmurHash3's finalizer) on an int64 tensor."""
    mask = 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & mask
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & mask
    return x ^ (x >> 16)


def to_int32(bits):
    return torch.where(bits >= 1 << 31, bits - (1 << 32), bits).to(torch.int32)


def division_pairs(name, device):
    """The 2^24 (numerator, denominator) bit patterns of one pair set, as int32."""
    i = torch.arange(CHUNK, dtype=torch.int64, device=device)
    if (
        name == "edges"
    ):  # every pair of 4096 values: each sign and exponent, 8 mantissas
        mantissas = torch.tensor(
            [0, 1, 2, 0x3FFFFF, 0x400000, 0x400001, 0x7FFFFE, 0x7FFFFF],
            dtype=torch.int64, device=device,
        )  # fmt: skip
        values = (
            (torch.arange(512, device=device) << 23)[:, None] | mantissas
        ).flatten()
        return to_int32(values[i >> 12]), to_int32(values[i & 0xFFF])
    if name == "all_bits":
        return to_int32(mix(i + (1 << 24))), to_int32(mix(i + (2 << 24)))
    if name == "moderate":  # magnitudes from 2^-16 up to 2^16, any sign and mantissa
        pair = []
        for seed in (3, 4):
            bits = mix(i + (seed << 24))
            exponent = 111 + (mix(i + ((seed + 2) << 24)) & 31)
            pair.append(to_int32((bits & 0x807FFFFF) | (exponent << 23)))
        return tuple(pair)
    raise ValueError(f"Unknown pair set {name!r}; expected one of {PAIR_SETS}.")


def machine_code(cubin):
    disassembler = Path(triton.__file__).parent / "backends/nvidia/bin/nvdisasm"
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(cubin)
        f.flush()
        return subprocess.run(
            [disassembler, "-c", f.name], capture_output=True, text=True, check=True
        ).stdout


def check_code(instruction, asm, out=None):
    """Require the instruction in the PTX, and return the arithmetic machine code."""
    ptx, machine = asm["ptx"], machine_code(asm["cubin"])
    floating = set(re.findall(r"^\s+([a-z]\w*(?:\.\w+)*\.f32)\b", ptx, re.MULTILINE))
    if floating != {instruction}:
        raise RuntimeError(f"Expected only {instruction} in the PTX, found {floating}.")
    if out:
        (out / f"{instruction}.ptx").write_text(ptx)
        (out / f"{instruction}.sass").write_text(machine)
    return MACHINE.findall(machine)


def compile_only():
    aligned = [("tt.divisibility", 16)]
    for instruction in UNARY + BINARY:
        constants = {"ASM": asm_text(instruction), "BLOCK": BLOCK}
        if instruction in UNARY:
            kernel, constants["SHIFT"] = unary_kernel, CHUNK_BITS
            signature = {"out_ptr": "*i32", "chunk": "i32"}
            attrs = {(0,): aligned}
        else:
            kernel = binary_kernel
            signature = {"out_ptr": "*i32", "a_ptr": "*i32", "b_ptr": "*i32"}
            attrs = {(0,): aligned, (1,): aligned, (2,): aligned}
        signature |= dict.fromkeys(constants, "constexpr")
        source = ASTSource(kernel, signature, constants, attrs)
        compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
        operations = check_code(instruction, compiled.asm)
        counts = {op: operations.count(op) for op in sorted(set(operations))}
        print(f"{instruction:22} {counts}")


def pack(bits):
    """Losslessly compress an int32 array: neighbouring outputs differ by little."""
    steps = np.diff(bits, prepend=np.int32(0)).astype("<i4")
    return zlib.compress(steps.view(np.uint8).reshape(-1, 4).T.tobytes(), 1)


def unpack(data):
    planes = np.frombuffer(zlib.decompress(data), dtype=np.uint8).reshape(4, -1)
    return np.cumsum(planes.T.copy().view("<i4").ravel(), dtype=np.int32)


def read_chunk(directory, instruction, name):
    """Output bits of one chunk (a chunk number, or a pair set), checked by hash."""
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    bits = unpack((directory / instruction / f"{name}.z").read_bytes())
    expected = report["instructions"][instruction]["sha256"][str(name)]
    if hashlib.sha256(bits.tobytes()).hexdigest() != expected:
        raise ValueError(f"{directory}/{instruction}/{name}.z does not match its hash.")
    return bits


def save(path, bits):
    data = pack(bits)
    path.write_bytes(data)
    return hashlib.sha256(bits.astype("<i4").tobytes()).hexdigest(), len(data)


def run_twice(launch):
    outputs = []
    for _ in range(2):
        out = torch.empty(CHUNK, dtype=torch.int32, device="cuda")
        handle = launch(out)
        outputs.append(out)
    if not torch.equal(*outputs):
        raise RuntimeError("The instruction did not repeat; no output is defined.")
    return outputs[0].cpu().numpy(), handle


def record(instruction, out):
    (out / instruction).mkdir()
    grid, constants = (CHUNK // BLOCK,), {"ASM": asm_text(instruction), "BLOCK": BLOCK}
    names = range(CHUNKS) if instruction in UNARY else PAIR_SETS
    hashes, size, operations = {}, 0, None
    with ThreadPoolExecutor(WORKERS) as pool:
        for start in range(0, len(names), WORKERS):
            pending = {}
            for name in names[start : start + WORKERS]:
                if instruction in UNARY:
                    bits, handle = run_twice(lambda y, name=name: unary_kernel[grid](
                        y, name, SHIFT=CHUNK_BITS, **constants))  # fmt: skip
                else:
                    a, b = division_pairs(name, "cuda")
                    bits, handle = run_twice(lambda y, a=a, b=b: binary_kernel[grid](
                        y, a, b, **constants))  # fmt: skip
                if operations is None:
                    operations = check_code(instruction, handle.asm, out)
                path = out / instruction / f"{name}.z"
                pending[str(name)] = pool.submit(save, path, bits)
            for name, job in pending.items():
                hashes[name], written = job.result()
                size += written
    return {"machine_code": operations, "compressed_bytes": size, "sha256": hashes}


def environment():
    """Where and with what this ran. Not taken from ptx_gym.capture.run, which imports
    every kernel and their dependencies; this probe needs only torch and Triton."""
    if "CAPTURE_GIT_COMMIT" not in os.environ:
        raise RuntimeError("CAPTURE_GIT_COMMIT is not set; run this through gpu-run.")
    driver = Path("/proc/driver/nvidia/version")
    return {
        "created": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(0),
        "nvidia_driver": driver.read_text().splitlines()[0]
        if driver.exists()
        else None,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "git_commit": os.environ["CAPTURE_GIT_COMMIT"],
        "git_dirty": os.environ.get("CAPTURE_GIT_DIRTY") == "1",
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="new folder for the recorded outputs")
    mode.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if args.compile_only:
        return compile_only()
    if torch.version.cuda is None or not torch.cuda.is_available():
        raise RuntimeError(
            "Recording needs an NVIDIA GPU; use --compile-only elsewhere."
        )

    args.out.mkdir(parents=True)
    report = {
        "environment": environment(),
        "chunk_bits": CHUNK_BITS,
        "instructions": {},
    }
    print(report["environment"]["device"], flush=True)
    for instruction in UNARY + BINARY:
        began = time.monotonic()
        result = report["instructions"][instruction] = record(instruction, args.out)
        print(f"{instruction:22} {len(result['sha256'])} chunks, "
              f"{result['compressed_bytes'] / 1e6:.0f} MB, "
              f"{time.monotonic() - began:.0f} s", flush=True)  # fmt: skip
    # Written last: a folder without report.json is an unfinished recording.
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return None


if __name__ == "__main__":
    sys.exit(main())
