"""Generate LLVM IR functions that return, on AMD GPUs, the bits of A100's approximate
FP32 instructions.

    python -m amd.a100_math --recording captures/approx_a100_514384 \
        --functions ex2 rcp --out runs/a100_math/ex2_rcp.ll

Reads a recording made by probes/approx_instructions.py and writes LLVM IR whose
functions a candidate kernel can call once that text is appended to it. --functions
keeps the tables down to those needed (1 MB for ex2 or rcp, 2 MB for sqrt or rsqrt):

    float @a100_ex2(float)     ex2.approx.f32       float @a100_ex2_ftz(float)
    float @a100_rcp(float)     rcp.approx.f32       float @a100_rcp_ftz(float)
    float @a100_sqrt(float)    sqrt.approx.f32      float @a100_sqrt_ftz(float)
    float @a100_rsqrt(float)   rsqrt.approx.f32     float @a100_rsqrt_ftz(float)
    float @a100_div(float numerator, float denominator)    div.full.f32, with rcp

How they work (docs/findings.md F18): the result's mantissa depends only on 23 bits of
the input, plus the exponent's parity for the square roots. Over 128 equal segments of
those bits, a quadratic in integer arithmetic gives the A100's value or one step above
it, and one stored bit per value says which. The bits come from the A100, not from a
more precise computation, and every value is checked when the file is generated.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from probes.approx_instructions import read_chunk

SEGMENT_BITS = 7
OFFSET_BITS = 23 - SEGMENT_BITS
FRACTION_BITS = 36
BASE = 0x3F000000
# Recorded chunk 63 holds the inputs in [0.5, 1), then those in [1, 2).
TABLES = {"ex2": (1,), "rcp": (1,), "sqrt": (0, 1), "rsqrt": (0, 1)}


def fit(values):
    """Integer coefficients (c0, c1, c2) per segment, and the correction bits."""
    x = np.arange(1 << OFFSET_BITS, dtype=np.int64)
    scale = float(1 << FRACTION_BITS)
    coefficients, corrections = [], []
    for segment in values.reshape(-1, 1 << OFFSET_BITS):
        c2, c1, c0 = np.polynomial.Polynomial.fit(x, segment, 2).convert().coef[::-1]
        c0, c1, c2 = (round(c * scale) for c in (c0, c1, c2))
        # Raise the curve until it is never below the A100's value.
        c0 += int(((segment << FRACTION_BITS) - ((c2 * x + c1) * x + c0)).max())
        above = (((c2 * x + c1) * x + c0) >> FRACTION_BITS) - segment
        if above.min() < 0 or above.max() > 1:
            raise ValueError(f"The fit is off by {above.min()}..{above.max()} steps.")
        coefficients.append((c0, c1, c2))
        corrections.append(above.astype(np.uint8))
    return coefficients, np.packbits(np.concatenate(corrections), bitorder="little")


def constant_tables(name, recording):
    recorded = read_chunk(recording, f"{name}.approx.ftz.f32", 63).astype(np.int64)
    halves = recorded.reshape(2, -1) - BASE
    coefficients, corrections = [], []
    for half in TABLES[name]:
        rows, bits = fit(halves[half])
        coefficients += rows
        corrections.append(bits.view("<u4"))
    words = np.concatenate(corrections)
    rows = ", ".join(
        f"[3 x i64] [{', '.join(f'i64 {c}' for c in row)}]" for row in coefficients
    )
    data = ", ".join(f"i32 {word}" for word in words.tolist())
    return (
        f"@a100_{name}_coefficients = internal unnamed_addr addrspace(4) constant "
        f"[{len(coefficients)} x [3 x i64]] [{rows}], align 16\n"
        f"@a100_{name}_corrections = internal unnamed_addr addrspace(4) constant "
        f"[{len(words)} x i32] [{data}], align 16\n",
        len(coefficients),
        len(words),
    )


def lookup(name, segments, words):
    """i32 @a100_<name>_table(i32 index): the recorded output bits for a table index."""
    table = f"[{segments} x [3 x i64]], ptr addrspace(4) @a100_{name}_coefficients"
    loads = "".join(
        f"""  %p{i} = getelementptr inbounds {table}, i64 0, i64 %segment, i64 {i}
  %c{i} = load i64, ptr addrspace(4) %p{i}, align 8
"""
        for i in range(3)
    )
    return f"""
define internal i32 @a100_{name}_table(i32 %index) #900 {{
  %segment32 = lshr i32 %index, {OFFSET_BITS}
  %segment = zext i32 %segment32 to i64
  %offset32 = and i32 %index, {(1 << OFFSET_BITS) - 1}
  %x = zext i32 %offset32 to i64
{loads}  %a = mul i64 %c2, %x
  %b = add i64 %a, %c1
  %c = mul i64 %b, %x
  %d = add i64 %c, %c0
  %e = lshr i64 %d, {FRACTION_BITS}
  %curve = trunc i64 %e to i32
  %word32 = lshr i32 %index, 5
  %word = zext i32 %word32 to i64
  %pw = getelementptr inbounds [{words} x i32], ptr addrspace(4) @a100_{name}_corrections, i64 0, i64 %word
  %w = load i32, ptr addrspace(4) %pw, align 4
  %bit = and i32 %index, 31
  %shifted = lshr i32 %w, %bit
  %correction = and i32 %shifted, 1
  %f = sub i32 %curve, %correction
  %bits = add i32 %f, {BASE}
  ret i32 %bits
}}
"""


# Every function works on integers until its result, and returns NaN as 0x7fffffff.
FUNCTIONS = {
    "ex2": """
define internal float @a100_ex2_ftz(float %input) #900 {
  %x = bitcast float %input to i32
  %magnitude = and i32 %x, 2147483647
  %negative = icmp slt i32 %x, 0
  %low = and i32 %x, 8388607
  %significand = or i32 %low, 8388608
  %exponent = lshr i32 %magnitude, 23
  %up0 = sub i32 %exponent, 127
  %up1 = call i32 @llvm.smax.i32(i32 %up0, i32 0)
  %up = call i32 @llvm.umin.i32(i32 %up1, i32 7)
  %down0 = sub i32 127, %exponent
  %down1 = call i32 @llvm.smax.i32(i32 %down0, i32 0)
  %down = call i32 @llvm.umin.i32(i32 %down1, i32 31)
  %left = shl i32 %significand, %up
  %fixed = lshr i32 %left, %down
  %fraction = and i32 %fixed, 8388607
  %whole = icmp eq i32 %fraction, 0
  %minus = sub i32 0, %fixed
  %complement = xor i32 %fixed, -1
  %q0 = select i1 %whole, i32 %minus, i32 %complement
  %q = select i1 %negative, i32 %q0, i32 %fixed
  %index = and i32 %q, 8388607
  %t = call i32 @a100_ex2_table(i32 %index)
  %power = ashr i32 %q, 23
  %steps = sub i32 %power, 1
  %shift = shl i32 %steps, 23
  %scaled = add i32 %t, %shift
  %flushed = icmp slt i32 %power, -126
  %r0 = select i1 %flushed, i32 0, i32 %scaled
  %limit = select i1 %negative, i32 0, i32 2139095040
  %big = icmp ugt i32 %exponent, 133
  %r1 = select i1 %big, i32 %limit, i32 %r0
  %small = icmp eq i32 %exponent, 0
  %r2 = select i1 %small, i32 1065353216, i32 %r1
  %nan = icmp ugt i32 %magnitude, 2139095040
  %r3 = select i1 %nan, i32 2147483647, i32 %r2
  %r = bitcast i32 %r3 to float
  ret float %r
}

define internal float @a100_ex2(float %x) #900 {
  %low = fcmp olt float %x, -1.260000e+02
  %half = fmul float %x, 5.000000e-01
  %input = select i1 %low, float %half, float %x
  %y = call float @a100_ex2_ftz(float %input)
  %square = fmul float %y, %y
  %r = select i1 %low, float %square, float %y
  ret float %r
}
""",
    "rcp": """
define internal float @a100_rcp_ftz(float %input) #900 {
  %x = bitcast float %input to i32
  %sign = and i32 %x, -2147483648
  %magnitude = and i32 %x, 2147483647
  %mantissa = and i32 %x, 8388607
  %exponent = lshr i32 %magnitude, 23
  %t = call i32 @a100_rcp_table(i32 %mantissa)
  %steps = sub i32 127, %exponent
  %shift = shl i32 %steps, 23
  %scaled = add i32 %t, %shift
  %flushed = icmp slt i32 %scaled, 8388608
  %r0 = select i1 %flushed, i32 0, i32 %scaled
  %small = icmp eq i32 %exponent, 0
  %r1 = select i1 %small, i32 2139095040, i32 %r0
  %infinite = icmp eq i32 %magnitude, 2139095040
  %r2 = select i1 %infinite, i32 0, i32 %r1
  %r3 = or i32 %r2, %sign
  %nan = icmp ugt i32 %magnitude, 2139095040
  %r4 = select i1 %nan, i32 2147483647, i32 %r3
  %r = bitcast i32 %r4 to float
  ret float %r
}

define internal float @a100_nan(float %value) #900 {
  %x = bitcast float %value to i32
  %magnitude = and i32 %x, 2147483647
  %nan = icmp ugt i32 %magnitude, 2139095040
  %r0 = select i1 %nan, i32 2147483647, i32 %x
  %r = bitcast i32 %r0 to float
  ret float %r
}

define internal float @a100_rcp_scale(float %x) #900 {
  %bits = bitcast float %x to i32
  %magnitude = and i32 %bits, 2147483647
  %small = icmp ult i32 %magnitude, 8388608
  %big = icmp ugt i32 %magnitude, 2122317824
  %s0 = select i1 %small, float 0x4170000000000000, float 1.000000e+00
  %s = select i1 %big, float 2.500000e-01, float %s0
  ret float %s
}

define internal float @a100_rcp(float %x) #900 {
  %scale = call float @a100_rcp_scale(float %x)
  %input = fmul float %x, %scale
  %y = call float @a100_rcp_ftz(float %input)
  %r0 = fmul float %y, %scale
  %r = call float @a100_nan(float %r0)
  ret float %r
}

define internal float @a100_div(float %numerator, float %denominator) #900 {
  %scale = call float @a100_rcp_scale(float %denominator)
  %n = fmul float %numerator, %scale
  %d = fmul float %denominator, %scale
  %y = call float @a100_rcp_ftz(float %d)
  %r0 = fmul float %n, %y
  %r = call float @a100_nan(float %r0)
  ret float %r
}
""",
    "sqrt": """
define internal float @a100_sqrt_ftz(float %input) #900 {
  %x = bitcast float %input to i32
  %sign = and i32 %x, -2147483648
  %exponent = lshr i32 %x, 23
  %index = and i32 %x, 16777215
  %t = call i32 @a100_sqrt_table(i32 %index)
  %half = lshr i32 %exponent, 1
  %steps = sub i32 %half, 63
  %shift = shl i32 %steps, 23
  %scaled = add i32 %t, %shift
  %invalid = icmp ugt i32 %x, 2139095040
  %r0 = select i1 %invalid, i32 2147483647, i32 %scaled
  %infinite = icmp eq i32 %x, 2139095040
  %r1 = select i1 %infinite, i32 2139095040, i32 %r0
  %field = and i32 %x, 2139095040
  %small = icmp eq i32 %field, 0
  %r2 = select i1 %small, i32 %sign, i32 %r1
  %r = bitcast i32 %r2 to float
  ret float %r
}

define internal float @a100_sqrt(float %x) #900 {
  %bits = bitcast float %x to i32
  %magnitude = and i32 %bits, 2147483647
  %small = icmp ult i32 %magnitude, 8388608
  %raised = fmul float %x, 0x4170000000000000
  %input = select i1 %small, float %raised, float %x
  %y = call float @a100_sqrt_ftz(float %input)
  %lowered = fmul float %y, 0x3F30000000000000
  %r = select i1 %small, float %lowered, float %y
  ret float %r
}
""",
    "rsqrt": """
define internal float @a100_rsqrt_ftz(float %input) #900 {
  %x = bitcast float %input to i32
  %sign = and i32 %x, -2147483648
  %exponent = lshr i32 %x, 23
  %index = and i32 %x, 16777215
  %t = call i32 @a100_rsqrt_table(i32 %index)
  %half = lshr i32 %exponent, 1
  %steps = sub i32 63, %half
  %shift = shl i32 %steps, 23
  %scaled = add i32 %t, %shift
  %invalid = icmp ugt i32 %x, 2139095040
  %r0 = select i1 %invalid, i32 2147483647, i32 %scaled
  %infinite = icmp eq i32 %x, 2139095040
  %r1 = select i1 %infinite, i32 0, i32 %r0
  %field = and i32 %x, 2139095040
  %small = icmp eq i32 %field, 0
  %signed_infinity = or i32 %sign, 2139095040
  %r2 = select i1 %small, i32 %signed_infinity, i32 %r1
  %r = bitcast i32 %r2 to float
  ret float %r
}

define internal float @a100_rsqrt(float %x) #900 {
  %bits = bitcast float %x to i32
  %magnitude = and i32 %bits, 2147483647
  %small = icmp ult i32 %magnitude, 8388608
  %raised = fmul float %x, 0x4170000000000000
  %input = select i1 %small, float %raised, float %x
  %y = call float @a100_rsqrt_ftz(float %input)
  %lowered = fmul float %y, 4.096000e+03
  %r = select i1 %small, float %lowered, float %y
  ret float %r
}
""",
}
FOOTER = """
declare i32 @llvm.smax.i32(i32, i32)
declare i32 @llvm.umin.i32(i32, i32)

; Subnormals must be kept by the multiplications above; .ftz forms flush by themselves.
attributes #900 = { alwaysinline nounwind "denormal-fp-math-f32"="ieee" }
"""


def generate(recording, names=tuple(TABLES)):
    """The LLVM IR of the chosen instructions, to append to a kernel's module."""
    parts = [f"; Generated by amd/a100_math.py from {Path(recording).name}.\n"]
    for name in names:
        constants, segments, words = constant_tables(name, recording)
        parts += [constants, lookup(name, segments, words), FUNCTIONS[name]]
    return "".join([*parts, FOOTER])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--functions", nargs="+", choices=TABLES, default=list(TABLES))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    path = args.out
    path.write_text(generate(args.recording, args.functions))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
