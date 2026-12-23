"""Record what an NVIDIA GPU's tensor-core instruction mma returns, bit for bit.

No document defines how mma adds its products: in which groups, with how many bits, and
how it rounds. This probe runs single instructions, through tl.dot on tiles whose inner
dimension is that of one mma, so every output is mma(accumulator, products):

    f16       mma.sync m16n8k16, FP16 inputs, FP32 accumulator
    bf16      mma.sync m16n8k16, BF16 inputs, FP32 accumulator
    tf32      mma.sync m16n8k8, FP32 inputs read as TF32, FP32 accumulator
    f16_f16   mma.sync m16n8k16, FP16 inputs, FP16 accumulator

TF32 is the exception: tl.dot needs an inner dimension of 16, so there two mma are
chained, and the second adds eight products that are all +0 (or 0 * 0).

The compiled code must hold exactly those mma and no other arithmetic.
Each form runs on the input sets described in SETS. The inputs are bit patterns from
integer arithmetic, so make_inputs gives the same ones on every machine; the report has
their SHA-256. All outputs are saved losslessly and read back with read_outputs. Every
launch runs twice and must repeat.

    python -m probes.mma_instruction --out captures/mma_a100_<job>

Without an NVIDIA GPU, --compile-only compiles the same kernels for A100 and checks them.
"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from probes.approx_instructions import environment, machine_code, mix, pack, unpack

TILES, M, N = 4096, 32, 32  # 2^22 outputs per input set
K = 16  # inner dimension of a tile; the smallest tl.dot takes
WARPS = 4  # Triton's default; each warp runs the same code on its part of a tile
# form: (input dtype, accumulator dtype, products per mma, its name in the PTX)
FORMS = {
    "f16": (torch.float16, torch.float32, 16, "m16n8k16.row.col.f32.f16.f16.f32"),
    "bf16": (torch.bfloat16, torch.float32, 16, "m16n8k16.row.col.f32.bf16.bf16.f32"),
    "tf32": (torch.float32, torch.float32, 8, "m16n8k8.row.col.f32.tf32.tf32.f32"),
    "f16_f16": (torch.float16, torch.float16, 16, "m16n8k16.row.col.f16.f16.f16.f16"),
}
SETS = {
    "flat": "all products and the accumulator of similar size",
    "spread": "input exponents spread over 2^8",
    "wide": "input exponents spread over 2^24 (the usable range for FP16)",
    "sparse": "as wide, with three quarters of the inputs zero",
    "cancel": "two products per tile, up to 2^20 larger than the rest, cancel exactly",
    "cancel_accumulator": "one product cancels the accumulator exactly (not for f16_f16)",
    "low": "products around the smallest normal accumulator value, subnormals included",
    "high": "products and accumulators around the largest finite values",
    "finite": "any finite input bits",
    "special": "as flat, with some NaN, Inf and signed zeros",
}
FORMAT = {  # exponent bits, mantissa bits, integer type
    torch.float16: (5, 10, torch.int16),
    torch.bfloat16: (8, 7, torch.int16),
    torch.float32: (8, 23, torch.int32),
}
TL_TYPE = {torch.float16: tl.float16, torch.float32: tl.float32}


@triton.jit
def kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    OUT: tl.constexpr,
    PRECISION: tl.constexpr,
):
    tile = tl.program_id(0)
    m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    a = tl.load(a_ptr + tile * M * K + m[:, None] * K + k[None, :])
    b = tl.load(b_ptr + tile * K * N + k[:, None] * N + n[None, :])
    at = tile * M * N + m[:, None] * N + n[None, :]
    c = tl.dot(a, b, tl.load(c_ptr + at), input_precision=PRECISION, out_dtype=OUT)
    tl.store(out_ptr + at, c)


def constants(form):
    _, out, _, _ = FORMS[form]
    precision = "tf32" if form == "tf32" else "ieee"
    return {"M": M, "N": N, "K": K, "OUT": TL_TYPE[out], "PRECISION": precision}


def random_bits(shape, seed, device):
    """32 random bits per element, as int64, from integer arithmetic only."""
    count = int(np.prod(shape))
    index = torch.arange(count, dtype=torch.int64, device=device)
    return mix((mix(index) + seed * 0x9E3779B9) & 0xFFFFFFFF).view(shape)


def number(dtype, bits, low, high):
    """Bit patterns with random sign and mantissa, and exponent field in [low, high]."""
    exponent_bits, mantissa_bits, _ = FORMAT[dtype]
    top = (1 << exponent_bits) - 2
    low, high = max(0, low), min(top, high)
    field = low + (bits >> 24) % (high - low + 1)
    return (
        ((bits >> 23 & 1) << (exponent_bits + mantissa_bits))
        | (field << mantissa_bits)
        | (bits & ((1 << mantissa_bits) - 1))
    )


def as_float(dtype, bits):
    exponent_bits, mantissa_bits, integer = FORMAT[dtype]
    width = 1 + exponent_bits + mantissa_bits
    signed = torch.where(bits >= 1 << (width - 1), bits - (1 << width), bits)
    return signed.to(integer).view(dtype)


def make_inputs(form, name, device):
    """(a, b, accumulator) of shapes (TILES, M, 16), (TILES, 16, N), (TILES, M, N)."""
    dtype, out, k, _ = FORMS[form]
    seed = 100 * list(FORMS).index(form) + 10 * list(SETS).index(name) + 1
    shapes = (TILES, M, k), (TILES, k, N), (TILES, M, N)
    raw = [random_bits(s, seed + i, device) for i, s in enumerate(shapes)]
    extra = [random_bits(s, seed + 3 + i, device) for i, s in enumerate(shapes)]
    bias, out_bias = (2 ** (FORMAT[t][0] - 1) - 1 for t in (dtype, out))
    half = dtype == torch.float16
    center, spread, acc_center, acc_spread = bias, 1, out_bias + 2, 3
    if name in ("spread", "cancel", "cancel_accumulator"):
        spread, acc_spread = 4, 10
    elif name in ("wide", "sparse"):
        spread, acc_spread = 12, 26
    elif name == "low":
        # FP16 products cannot reach FP32's subnormals, so there only the inputs are low.
        center, spread = (2, 3) if half else (bias - 63, 14)
        acc_center, acc_spread = (
            (2, 3) if out == torch.float16 or not half else (90, 14)
        )
    elif name == "high":
        center, spread = (28, 3) if half else (bias + 60, 2)
        acc_center, acc_spread = (28, 3) if out == torch.float16 else (252, 3)
        if form == "f16_f16":
            center, spread = 22, 3
    elif name == "finite":
        spread, acc_spread = 255, 255
    a, b = (number(dtype, r, center - spread, center + spread) for r in raw[:2])
    c = number(out, raw[2], acc_center - acc_spread, acc_center + acc_spread)
    c = torch.where(extra[2] % 8 == 0, 0, c)  # one accumulator in eight is zero
    if name == "sparse":
        a = torch.where(extra[0] % 2 == 0, 0, a)
        b = torch.where(extra[1] % 2 == 0, 0, b)
    if name.startswith("cancel"):
        tile = torch.arange(TILES, device=device)
        first = tile % k
        second = (first + 1 + (tile // k) % (k - 1)) % k
        shift = (tile // (k * (k - 1))) % 11 + tile % 2  # exponent added to each factor
        shift = (shift.clamp(max=bias - spread - 1) << FORMAT[dtype][1])[:, None]
        a[tile, :, first] += shift
        b[tile, first, :] += shift
        if name == "cancel":
            sign = 1 << sum(FORMAT[dtype][:2])
            a[tile, :, second] = a[tile, :, first] ^ sign
            b[tile, second, :] = b[tile, first, :]
    if name == "special":
        exponent_bits, mantissa_bits, _ = FORMAT[dtype]
        inf, sign = (
            ((1 << exponent_bits) - 1) << mantissa_bits,
            1 << sum(FORMAT[dtype][:2]),
        )
        values = torch.tensor(
            [inf, inf | sign, inf | 1, sign, 0, inf | sign | 5], device=device
        )
        a = torch.where(extra[0] % 97 == 0, values[(extra[0] >> 8) % 6], a)
        b = torch.where(extra[1] % 97 == 0, values[(extra[1] >> 8) % 6], b)
    a, b, c = as_float(dtype, a), as_float(dtype, b), as_float(out, c)
    if name == "cancel_accumulator":
        if form == "tf32":  # TF32 keeps 10 mantissa bits, so make the product exact
            a, b = ((x.view(torch.int32) & ~0x1FFF).view(torch.float32) for x in (a, b))
        product = (
            a[tile, :, first].double()[:, :, None] * b[tile, first, :].double()[:, None]
        )
        c = -product.float()  # exact: 22 significant bits
    if k < K:  # the unused products are zero
        a = torch.cat([a, torch.zeros_like(a)], dim=2)
        b = torch.cat([b, torch.zeros_like(b)], dim=1)
    return a, b, c


def set_names(form):
    return [s for s in SETS if (form, s) != ("f16_f16", "cancel_accumulator")]


def raw_hash(*tensors):
    digest = hashlib.sha256()
    for x in tensors:
        digest.update(x.view(FORMAT[x.dtype][2]).cpu().numpy().tobytes())
    return digest.hexdigest()


def check_code(form, asm):
    """Require the expected mma and no other floating-point arithmetic."""
    ptx, machine = asm["ptx"], machine_code(asm["cubin"])
    found = re.findall(r"^\s+mma\.sync\.aligned\.(\S+)", ptx, re.MULTILINE)
    expected = [FORMS[form][3]] * (M * N * K // (16 * 8 * FORMS[form][2] * WARPS))
    if found != expected:
        raise RuntimeError(f"{form}: expected {expected}, found {found}.")
    other = re.findall(
        r"^\s+((?:add|sub|mul|fma|mad|cvt|neg|min|max)\.\S*(?:f16|bf16|f32)\S*)",
        ptx, re.MULTILINE,
    )  # fmt: skip
    units = re.findall(r"\b(HMMA\S*|FADD\S*|FMUL\S*|FFMA\S*|HADD\S*|F2F\S*)", machine)
    if other or any(not u.startswith("HMMA") for u in units):
        raise RuntimeError(f"{form}: other arithmetic: {other}, {sorted(set(units))}.")
    return units


def compile_only():
    names = {torch.float16: "*fp16", torch.bfloat16: "*bf16", torch.float32: "*fp32"}
    for form, (dtype, out, _, _) in FORMS.items():
        types = [names[dtype], names[dtype], names[out], names[out]]
        signature = dict(
            zip(("a_ptr", "b_ptr", "c_ptr", "out_ptr"), types, strict=True)
        )
        signature |= dict.fromkeys(constants(form), "constexpr")
        attrs = {(i,): [("tt.divisibility", 16)] for i in range(4)}
        source = ASTSource(kernel, signature, constants(form), attrs)
        compiled = triton.compile(source, target=GPUTarget("cuda", 80, 32))
        units = check_code(form, compiled.asm)
        print(f"{form:8} {len(units)} x {sorted(set(units))}")


def launch(form, inputs):
    outputs = []
    for _ in range(2):
        out = torch.empty_like(inputs[2])
        handle = kernel[(TILES,)](*inputs, out, **constants(form))
        outputs.append(out.view(FORMAT[out.dtype][2]))
    if not torch.equal(*outputs):
        raise RuntimeError(f"{form} did not repeat; no output is defined.")
    return outputs[0], handle


def read_outputs(directory, form, name):
    """Output bits (int32; FP16 bits sign-extended), shape (TILES, M, N), hash checked."""
    directory = Path(directory)
    report = json.loads((directory / "report.json").read_text())
    bits = unpack((directory / form / f"{name}.z").read_bytes())
    if (
        hashlib.sha256(bits.tobytes()).hexdigest()
        != report["forms"][form][name]["output"]
    ):
        raise ValueError(f"{directory}/{form}/{name}.z does not match its hash.")
    return bits.reshape(TILES, M, N)


def record(form, out):
    (out / form).mkdir()
    result = {}
    for name in set_names(form):
        inputs = make_inputs(form, name, "cuda")
        bits, handle = launch(form, inputs)
        if not result:
            check_code(form, handle.asm)
            (out / f"{form}.ptx").write_text(handle.asm["ptx"])
            (out / f"{form}.sass").write_text(machine_code(handle.asm["cubin"]))
        bits = bits.to(torch.int32).cpu().numpy().ravel().astype("<i4")
        (out / form / f"{name}.z").write_bytes(pack(bits))
        result[name] = {
            "input": raw_hash(*inputs),
            "output": hashlib.sha256(bits.tobytes()).hexdigest(),
        }
    return result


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
    report = {"environment": environment(), "sets": SETS, "forms": {}}
    print(report["environment"]["device"], flush=True)
    for form in FORMS:
        began = time.monotonic()
        report["forms"][form] = record(form, args.out)
        print(f"{form:8} {len(report['forms'][form])} sets, "
              f"{time.monotonic() - began:.0f} s", flush=True)  # fmt: skip
    # Written last: a folder without report.json is an unfinished recording.
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return None


if __name__ == "__main__":
    sys.exit(main())
