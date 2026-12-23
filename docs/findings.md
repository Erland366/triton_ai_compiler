# Findings

Measured results, newest last. Each entry names its evidence so it can be rechecked. Plans and decisions live in [`research-plan.md`](research-plan.md).

Harness versions: the agent findings F8 to F13 used the separate package `taic_amd/` (commits up to `c0929dc`, run as `python -m taic_amd.agent`). From 2026-12-14 the agent runs as `python -m agent --target amd --loop tools --provider claude-code` on the merged code of [ADR 0003](adr/0003-merge-amd-work-into-ptx-gym-and-client.md); the seven exact kernels of F9 to F13 gave the same reports under its evaluator, but later runs count as a new harness version.

## F1: `atomic_add` ReductionSum does not repeat on either vendor (2026-11-08)

With more than two tiles per row, the order in which tiles add into the output changes from launch to launch, and so do the bits. At block sizes 1024 and 32, 19 of 19 repeat launches differed on both A100 and MI210. At block size 2048 (two tiles), 0 of 19 differed, as expected, since one addition gives the same result in either order. A one-tile-per-row version repeated on both vendors at 4, 8 and 16 warps.

Evidence: `amd/check_bf16_kernels.py --repeats 20` on MI210, and `containers/check_a100.sbatch` on A100 (output pasted in the session, not kept as a file).

## F2: On A100, MatMul and GELU bits do not depend on the config (2026-11-09)

In capture `a100-ref-381110`, every MatMul config that ran (153 of 192, for both BF16 and FP32 output) gave the same output hash on the autotune input. The tuned and held-out configs also gave identical bits on all 34 test inputs, adversarial and special inputs included. GELU behaved the same (21 configs, 34 of 34 inputs). ReductionSum is the exception: its three warp counts gave three different hashes, and its tuned and held-out configs differed on 27 of 34 inputs.

Likely reasons, not yet tested: each GELU output depends on one input value, and Triton's MatMul on A100 appears to accumulate along K in the same order whatever the tile sizes. So "A100 Triton's MatMul output" is one target, not one per config.

Consequence: held-out configs cannot test generalization for MatMul or GELU.

Evidence: `captures/a100-ref-381110/manifest.json` (job 381110, `gpu-55`, commit `1cbec4d`); checksums and input regeneration verified on MI210.

## F3: On MI210, the same pattern holds (2026-11-09)

The same sweep on MI210 found the same dependence on config as A100. Every MatMul config that ran (135 of 192, for both outputs; more were rejected than on A100 because MI210 has less shared memory) gave one output hash on the autotune input, and GELU's 21 configs gave one each. On all 34 test inputs, MatMul and GELU gave identical bits under MI210's own tuned config and under A100's tuned and held-out configs. ReductionSum again depends on the warp count: three warp counts gave three hashes, and 8 and 4 warps agreed on only 5 of 34 inputs (7 of 34 on A100).

This compares MI210 with itself only and says nothing yet about MI210 against A100. It does mean that, for MatMul and GELU, comparing one config per vendor covers every config.

Evidence: `capture/config_sweep.py` on one MI210 (`auh7-1b-gpu-296`, job 354563, uncommitted tree at `2ba26f4`), output `logs/mi210_config_sweep.json` (untracked).

## F4: First comparison of native MI210 Triton with the A100 reference (2026-11-09)

Native Triton 3.6.0 on one MI210, run at each A100 config on the regenerated test inputs and compared bit for bit with capture `a100-ref-381110`. Tuned and held-out configs gave the same results, except ReductionSum, whose warp count changes its bits on both vendors.

| Kernel | Random inputs, values bit-equal | Whole outputs identical (dev + sealed) | Notes |
|---|---|---|---|
| GELU, BF16 output | 100% | 32 of 32, all special inputs too | Already matches, including every finite BF16 input value |
| GELU, FP32 output | 86.97% | 6 of 32 | Differences of up to 3,776 steps, likely from the `erf` implementations; the BF16 rounding hides them all |
| MatMul, BF16 output | 99.74% | 4 of 32 (the halfway cases) | |
| MatMul, FP32 output | 0.36% | 4 of 32 (the halfway cases) | Nearly every value differs, consistent with a different accumulation inside the matrix instructions |
| ReductionSum per row | 72.80% (8 warps) | 4 of 32 (subnormal and constant rows) | Sorted rows only 65 to 67% equal |

Patterns worth following up, all hypotheses:

- **Halfway MatMul cases match exactly on both outputs.** Their sums are exact in FP32, so this suggests both vendors round FP32 to BF16 the same way, and the MatMul differences come from accumulation.
- **The `tiny` MatMul case differs almost everywhere** (0.43% bit-equal with BF16 output, 0% with FP32), while ReductionSum's subnormal rows match exactly. Products land near the bottom of FP32's normal range, so the matrix instructions may handle subnormals differently between vendors, while ordinary additions do not.
- **NaN payloads differ in FP32 outputs.** On the special inputs, NaN positions agree everywhere, but MatMul and ReductionSum FP32 NaNs have different bits. By the agreed definition these count, since A100 repeats them.
- **Cancelling inputs differ everywhere**, as expected, since cancellation magnifies any difference in order.

Step counts mislead near zero, where a small absolute difference spans many representable values.

Evidence: `capture/compare.py` at commit `93bc84e` on `auh7-1b-gpu-296` (job 354563, GPU 0), output `logs/compare_mi210_vs_a100-ref-381110.json` (untracked).

## F5: MI210's matrix instructions flush subnormals, A100's keep them (2026-11-09)

Setting Triton's AMD option `allow_flush_denorm` changed the compiled kernel's FP32 denormal mode (`.amdhsa_float_denorm_mode_32` from 3 to 0) but changed no output bit of either MatMul kernel, on the random, subnormal or tiny inputs. On the tiny case (inputs scaled by 2^-63, so 79% of products fall below 2^-126), with FP32 output and the first 256 rows measured against float64 sums of the same BF16 inputs:

| | Zero outputs | Subnormal outputs | Median relative error |
|---|---|---|---|
| float64 sums | 0% | 1.24% | none (the yardstick) |
| A100 | 0% | 1.24% | 4.7e-6 |
| MI210 | 1.19% | 0% | 0.38 |

So A100 keeps subnormal products and sums, and MI210's matrix instructions flush them whatever the denormal mode. AMD documents this: "On the MI200, MFMA_F16, MFMA_BF16, and MFMA_BF16_1K flush subnormal input/output data to zero" (MIOpen, `docs/conceptual/MI200-alt-implementation.rst`, read 2026-11-10; the same text appears in ROCm docs since 5.0.2). Our kernel uses `v_mfma_f32_32x32x8bf16_1k`. The documentation says inputs and outputs; that intermediate products are flushed too is inferred from our outputs. PyTorch's numerical accuracy notes reportedly add that FP32 and FP64 MFMA do not flush and that no alternate BF16 path exists (seen only in a search summary, not read directly). No NVIDIA documentation on `mma` subnormal handling was found; A100's behavior here rests on our measurement. Ordinary FP32 additions on MI210 keep subnormals (ReductionSum's subnormal rows matched A100 exactly, F4), so matching A100 for small values needs a path other than the native matrix instructions.

Evidence: `amd/denorm_probe.py` and a float64 check of `development_15_tiny`, both on `auh7-1b-gpu-296` GPU 0, against `captures/a100-ref-381110`.

## F6: Direct test: A100's BF16 tensor cores keep subnormals, MI210's BF16 MFMA flushes them (2026-11-12)

`probes/subnormal.py` builds 32x32x32 products whose outputs have two exactly known values, one if subnormals are kept and one if they are flushed: a subnormal product, a subnormal BF16 input, 32 subnormal products summing to a normal value, and a normal value plus a subnormal product, with an all-normal control. Every output of every case matched one of the two values exactly.

| Path | A100 | MI210 |
|---|---|---|
| `tl.dot`, BF16 inputs | kept, all 4 cases (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`) | flushed, all 4 cases (`v_mfma_f32_32x32x8bf16_1k`) |
| `tl.dot`, FP32 inputs, IEEE | kept (`fma.rn.f32`, no tensor cores) | kept (`v_mfma_f32_32x32x2f32`) |
| loop of FP32 multiply-adds | kept (`fma.rn.f32`) | kept (`v_pk_fma_f32`) |

This confirms F5 directly on both vendors, and confirms on MI210 that the FP32 matrix instruction keeps subnormals. BF16 values are exact in FP32, so an MI210 kernel can feed BF16 inputs to `v_mfma_f32_32x32x2f32` and keep subnormals; whether its summation order matches A100's is untested.

Evidence: A100 job 388887 (`gpu-49`, GPU 0, commit `13e59c4`, image `fa21051f…`), log `logs/probe_a100_388887.out`; MI210 on `auh7-1b-gpu-296` (job 354563, GPU 0, commit `13e59c4`), `logs/subnormal_mi210_354563.json`. Both untracked.

## F7: At K=1024 the pattern is the same, with less disagreement (2026-11-23)

Capture `a100-ref-388901` holds both MatMul kernels at K=1024 (M=N=4096). On A100 the config again does not change the bits: all 153 configs that ran gave one output hash, and tuned and held-out configs were identical on 34 of 34 inputs. Native MI210 against it, with K=4096 (F4) for comparison, on the random development inputs:

| Kernel | K=4096 bit-equal | K=1024 bit-equal | K=1024 within 1 step |
|---|---|---|---|
| MatMul, BF16 output | 99.744% | 99.941% | 99.996% |
| MatMul, FP32 output | 0.357% | 2.177% | 5.451% |

The halfway cases still match exactly, and the `tiny` case still differs almost everywhere (0.44% with BF16 output, 0% with FP32), as subnormal flushing (F5, F6) predicts. A shorter sum gives fewer chances for the two accumulation orders to round differently, which fits the higher agreement.

Evidence: capture job 388901 (`gpu-53`, GPU 2, commit `13e59c4`), checksums and input regeneration verified on MI210; `capture/compare.py` at commit `17f3a8d` on `auh7-1b-gpu-296` (job 354563, GPU 0), output `logs/compare_mi210_vs_a100-ref-388901.json` (untracked).

## F8: First agent pilot, one active hour on MatMul with FP32 output (2026-11-24)

The correctness-first agent (`taic_amd/agent.py`, Claude Opus 5.5 at effort high, in the agent container) ran for one active hour from native AMD Triton's LLVM IR. It found no exact candidate. Its best, candidate 21 of 22, doubled the share of visible values that match A100:

| Input | Native | Best candidate |
|---|---|---|
| Random (8 inputs) | 0.36% | 6.54% (17.9% within 1 step) |
| Cancelling large values | 0% | 99.57% |
| Zeros and smallest normals | 5.36% | 33.95% |
| Tiny values (subnormal products) | 0% | 6.50% |
| Halfway cases | 100% | 100% |
| Special: NaN, infinity | 0%, 3.31% | 0%, 0.002% |
| All visible inputs | 11.94% | 23.50% |

Unprompted, the agent replaced the kernel with its own model of A100's tensor cores: each group of 16 products is aligned to the largest exponent among them and the running sum, converted to integers, and added in fixed point. The near-exact cancelling case is some evidence for that model, since cancellation magnifies differences in how sums are formed; this is an inference, not a confirmed finding.

Of the hour, 75% went to verification (22 runs, about 2 minutes each, since the agent's kernel is slow scalar code), 2 candidates crashed on syntax errors in patches, and no usage limit was hit. Its reasoning was not logged, because Opus 5.5 omits thinking by default.

This is a plumbing check and one run of one model, so it says nothing yet about how well the method works.

Evidence: `runs/pilot-1h/20261124T131053Z_MatrixMultiplicationBF16OutputFloat32/` (untracked), code at commit `50997ef`, against `captures/a100-ref-381110`.

## F9: The second pilot found a bit-exact MatMul kernel (2026-11-25)

The second one-hour pilot (same setup as F8, plus the `quick_check` tool and logged reasoning, on GPU 1) produced a candidate that matches A100 exactly: every bit of every visible and sealed test input of MatMul with FP32 output at K=4096, repeating across launches. An independent re-verification on GPU 2 gave the same result. It was found 57.4 minutes into the hour, leaving no time to make it faster.

| | Native MI210 Triton | Exact candidate |
|---|---|---|
| Visible values bit-equal | 11.94% | 100% |
| Sealed inputs | differ | all equal |
| Latency | 1.26 ms autotuned (1.59 ms at A100's config) | 195.8 ms, about 156 times slower |

The candidate encodes, in LLVM IR written from scratch by the agent, a model of how A100's BF16 tensor cores accumulate (read from the code, not documented anywhere we found): along K, the products are added in groups of 8; each group is aligned to its largest exponent with 24 bits of precision and added in fixed point; after each group the sum is rounded toward zero to FP32; exponents are clamped to FP32's normal range. The agent reached it by testing hypotheses against the reference, using 64 quick checks, 61 patches and 3 full verifications.

Limits: one run of one model and prompt; tested only on the test inputs (16 development, 16 sealed, 2 special) at one shape; not yet tested on the held-out K=1024 shape; the candidate is far slower than native, so portability cost is not yet meaningful.

Evidence: `runs/pilot2-1h/20261125T060330Z_MatrixMultiplicationBF16OutputFloat32/candidates/002.llir` (sha256 prefix `be985ef326923b9d`, untracked), code at commit `111a195`, against `captures/a100-ref-381110`.

## F10: The exact kernel's model also holds at the held-out shape K=1024 (2026-11-25)

The F9 kernel was ported by hand to K=1024 by changing only its three shape-dependent lines: A's row offset (m x 1024 instead of m x 4096), a separate row offset for C (still m x 4096, where the original reused A's because both were 4096), and the end of the K loop (1024 instead of 4096). Its arithmetic, including the grouping, 24-bit alignment, rounding toward zero and exponent clamping, was not touched.

Against capture `a100-ref-388901` (K=1024, its own inputs from different seeds, never seen by the agent or used to build the kernel), the ported kernel is exact: every bit of all 18 visible inputs and all sealed inputs, repeating across launches, at 48.9 ms (native MI210 Triton at K=1024 matches 17.8% of visible values).

So the model of A100's tensor-core accumulation that the agent found generalizes beyond the shape and inputs it was developed on. This tests the kernel, not the agent: the agent has not yet been run at K=1024.

Evidence: `runs/k1024-port/exact_k1024.llir` (sha256 prefix `bb0e3b3b7bddb3f0`, untracked; `diff` against `exact_k4096.llir` in the same folder shows the three lines), verified on `auh7-1b-gpu-240` GPU 2 with `taic_amd/verifier.py` at commit `110b240`.

## F11: Three canonical runs, each exact within its first hour; the harness crashed on resume (2026-11-25, measured 2026-12-08)

Three runs of the F9 setup (same code, prompt, model and tools; MatMul with FP32 output at K=4096; on GPUs 1, 3 and 5 in parallel) were meant to last 12 active hours each. All three hit the subscription's five-hour usage window after about 1.05 active hours and paused correctly, then crashed on resuming at 15:11 UTC: starting the next Claude Code session failed with `Control request timeout: initialize`, which the harness did not catch, so no run wrote its result. Fixed in commit `c46a196`: startup failures are now retried up to 5 times, and every run writes `result.json` whatever ends it.

Within the hour each had, every run found an exact kernel:

| Run | First exact kernel | Exact kernels | Fastest exact, re-measured alone on one idle MI210 |
|---|---|---|---|
| 1 | 43.1 min | 4 | 57.07 ms (candidate 6) |
| 2 | 47.7 min | 1 | 642.75 ms (candidate 3) |
| 3 | 33.4 min | 4 | 68.26 ms (candidate 6) |

With the F9 pilot, this setup has found an exact MatMul kernel in 4 of 4 runs, each within its first hour. The fastest is still about 45 times slower than native MI210 Triton (1.26 ms autotuned), and the speed phase each run was meant to have did not happen.

The runs took different routes: runs 1 and 3 emulate the fixed-point accumulation with vectorised integer arithmetic and shared memory, and run 2 keeps MI210's BF16 matrix instruction and corrects its result, which is exact but slow. These descriptions are read from the code, not checked step by step.

Held-out shape: run 1's kernel, ported to K=1024 by changing three lines of its active kernel function (A's row offset, the clamp on the prefetched group index, and the K-loop bound of 64 groups instead of 256), is exact against capture `a100-ref-388901`, sealed inputs included, at 14.05 ms. That is a second, independently found kernel whose arithmetic holds at the held-out shape (F10 was the first).

Evidence: `runs/canonical-r1` to `canonical-r3`, and `canonical-finals/` (untracked), which holds the three kernels, their re-measured reports, and `run1_candidate006_k1024.llir` (sha256 prefixes `07ef72fc1b9a38e3` for run 1's kernel, `b16c56e5841b0cfd` for its port). Re-measured on `auh7-1b-gpu-247` GPU 2 with the verifier at commit `c46a196`.

## F12: A speed run made the exact kernel 1.42 times faster, then the agent stopped (2026-12-08)

One run with the fixed harness (commit `06f25e3`) started the agent from run 1's exact kernel (F11, 57.07 ms) with a task prompt asking it to make the kernel faster while every output bit stays identical; otherwise the setup matched F9 to F11 (MatMul with FP32 output at K=4096, Opus 5.5 at effort high, the five tools, the agent container, alone on one idle MI210).

| | Latency, re-measured alone | Exact |
|---|---|---|
| Starting kernel (run 1, candidate 6) | 57.07 ms | yes |
| Best of the speed run (candidate 62) | 40.20 ms | yes, sealed inputs included |
| Native MI210 Triton, autotuned | 1.26 ms | no |

So the agent cut the exact kernel's time by 30% (1.42 times faster). It is still about 32 times slower than native. Of the 66 candidates it verified, 63 stayed exact, 2 were not, and 1 crashed. Its K=1024 port, made with the same three-line change as run 1's kernel, is exact against capture `a100-ref-388901`, sealed inputs included, at 10.18 ms: a third kernel whose arithmetic holds at the held-out shape.

The run stopped after 2.63 of its 12 active hours, because the agent kept ending its turn: the harness resumes it up to 20 times when time remains, and from the sixth session on it mostly replied without trying anything new. Its last experiment, running both column halves of a tile in one pass, was exact but no faster (40.30 ms), and it named candidate 62 its best. So this measures how far one agent run got before it judged itself done, not how far 12 hours could go.

Evidence: `runs/speed-r1/20261208T100002Z_MatrixMultiplicationBF16OutputFloat32/` with its `claude_transcripts/` and `history/` (206 changes, all 118 checks matching the saved candidates), and `canonical-finals/speed_candidate062.llir` (sha256 prefix `05894579765c712d`) and `speed_candidate062_k1024.llir` (`3cbd46483e159186`), all untracked. Re-measured on `auh7-1b-gpu-247` GPU 2 with the verifier at commit `c6d9cc7`.

## F13: Three more kernels; two matched with the unchanged setup, GELU needed NVIDIA's erf code (2026-12-08)

One run per kernel of the F9 to F11 setup, unchanged (native AMD Triton's LLVM IR as the start, Opus 5.5 at effort high, the five tools, the agent container, the same prompt including its MatMul-specific background), 4 active hours each, on GPUs 1, 3 and 5 in parallel, against capture `a100-ref-381110`. Latencies re-measured alone on one idle MI210.

| Kernel | First exact kernel | Best exact, re-measured alone | Native MI210 Triton, autotuned | Exact vs native |
|---|---|---|---|---|
| ReductionSum per row (8 warps) | 2.6 min | 13.4 µs | 13.3 µs | about 1.0 times |
| MatMul, BF16 output | 14.2 min | 37.67 ms | 1.23 ms | about 31 times |
| GELU, FP32 output | never (best 99.51% of visible values bit-equal) | none | 18.7 µs | none |
| GELU, FP32 output, with libdevice's `__nv_erff` in the prompt | 3.4 min | 20.4 µs | 18.7 µs | about 1.09 times |

- **ReductionSum:** the agent rewrote the reduction so MI210 follows A100's order: A100's 8 warps of 32 threads give 256 threads, each summing 16 values, and native MI210 code with 64-wide wavefronts splits each row differently. Matching costs nothing measurable.
- **MatMul with BF16 output:** the same accumulation problem as F9 plus rounding to BF16, which both vendors do the same way (F4). The run made its first exact kernel (146.4 ms) about 3.9 times faster within the same run.
- **GELU without help:** about 13 of the 65,280 finite BF16 inputs stayed wrong, all in the large-argument branch of `erf`. The agent stated it needed NVIDIA's `erf` constants and the exact behaviour of A100's `ex2.approx`, and declined to special-case those inputs, which the prompt forbids.
- **GELU with `__nv_erff`:** a second run differed only in a reference document appended to the prompt: libdevice's `__nv_erff` (196 lines of LLVM IR from `libdevice.10.bc` in the stock Triton 3.6.0 CUDA wheel, disassembled with llvmlite 0.50.0), with a neutral header that does not say which of its flush-to-zero or normal branches A100 takes. The agent reproduced `__nv_erff` and found by testing that A100's `ex2.approx` matches exp2 rounded toward zero, not correctly rounded, then made NaN outputs use NVIDIA's NaN bit pattern. Since GELU's test inputs include every finite BF16 value and each output depends on one input, this kernel matches A100 for every finite BF16 input. The rounding-toward-zero model of `ex2.approx` is confirmed only for the arguments GELU produces.
- **Agents stop early:** every run ended with `sessions_exhausted`, the agent repeatedly declaring itself done, well before 4 active hours (8 to 117 minutes). Two runs hit the usage window, paused 2.62 hours, and resumed correctly with the fixed harness (commit `c46a196`).

Limits: one run per kernel and setup; the GELU comparison is one run with the reference against one without; the reference changes what the agent knows, so that result belongs to a different setup from the others.

Evidence: run folders `runs/kernels-reduction/`, `kernels-matmul-bf16/`, `kernels-gelu-fp32/`, and `gelu-fp32-libdevice/` (with `nv_erff.ll`), each with `claude_transcripts/` and `history/`; kernels and re-measured reports in `canonical-finals/`: `reduction_best.llir` (`6f951a4093490ed0`), `matmul_bf16_candidate046.llir` (`c3e357b50497129f`), `gelu_fp32_libdevice_candidate013.llir` (`6b50f0f50bed4ff6`). All untracked. Re-measured on `auh7-1b-gpu-247` GPU 2.

## F14: AMDGPU skill test is inconclusive, but finds a new fastest exact MatMul kernel at 28.61 ms (2026-12-18, re-measured 2026-12-20)

Question: does `--enable-amdgpu-skill` (read-only access to LLVM's AMDGPU documentation via `list_skill_files` and `read_skill_file`) help the agent?

Setup: `MatrixMultiplicationBF16OutputFloat32` at K=4096, LLVM IR stage, merged tool-driven loop (`python -m agent --target amd --stage llir --loop tools --provider claude-code`, repository `63e2cec`, `ptx_skills` `cd619b0`, `ptx_gym` `d6f7a43`, agent image sha256 `c0ad516d…`), Opus 5.5 at effort high, capture `a100-ref-381110`, native AMD Triton start, 4 active hours limit, 2 runs per arm (`off-1`, `off-2` without the skill; `on-1`, `on-2` with `--enable-amdgpu-skill`), up to 4 runs concurrently on `auh7-1b-gpu-215`. After the runs finished, all four best candidates and F12's best (`speed_candidate062.llir`) were re-measured sequentially on an idle `auh7-1b-gpu-215`.

| Run | Skill | Ended | Active time | First exact (active) | Exact / verified | Best candidate | Latency, re-measured alone | Cost (API-equiv.) |
|---|---|---|---|---|---|---|---|---|
| off-1 | off | `sessions_exhausted` | 2.66 h | 74.5 min (cand. 5) | 25 / 31 | 28 | 50.07 ms | $47.21 |
| off-2 | off | `sessions_exhausted` | 1.25 h | 17.7 min (cand. 0) | 31 / 33 | 31 | 38.19 ms | $25.42 |
| on-1 | on | cancelled by user | 3.14 h | 67.3 min (cand. 2) | 29 / 32 | 15 | 47.39 ms | $47.50 |
| on-2 | on | cancelled by user | 2.18 h | 12.4 min (cand. 0) | 47 / 49 | 39 | 28.61 ms | $34.45 |
| F12 best (`speed_candidate062.llir`) | — | reference | — | — | — | 62 | 40.25 ms | — |

- **Inconclusive about the skill.** The agents barely used it: `on-1` called `list_skill_files` once at the skill root, and `on-2` read lines 1–60 of `SKILL.md` and listed `3-amdgcn-intrinsics`. Neither opened any documentation page, so `on-2`'s latency cannot be credited to the skill. Within-arm spread is also wide (50.07 vs 38.19 ms off; 47.39 vs 28.61 ms on).
- **New fastest valid MatMul (FP32 output) kernel: 28.61 ms.** Re-measured alone on an idle MI210 alongside F12's `speed_candidate062.llir` (40.25 ms here vs 40.20 ms on `auh7-1b-gpu-247` in F12), `on-2` candidate 39 is 1.41 times faster than F12's best, reducing portability cost from about 32 times to about 22.7 times native AMD Triton (1.26 ms autotuned). `off-2` candidate 31 (38.19 ms) also edged past F12. All four best candidates match every bit of all visible and sealed inputs and repeat across launches. In `on-2`'s git history, the main jump (from 42.65 ms to 28.68 ms in-run) came from setting `"amdgpu-waves-per-eu"="2,2"` alongside `"amdgpu-sched-strategy"="max-ilp"` on the kernel attributes, changing compiler occupancy and scheduling.
- **Consistency:** all 4 runs reached an exact kernel from native start (now 8 of 8 MatMul FP32-output runs across F9, F11 and F14), with `off-2` and `on-2` passing full verification on candidate 0 after quick checks.
- **Stops and cancellation:** both `off` runs again ended with `sessions_exhausted` well before 4 active hours (F12, F13). The user cancelled `on-1` and `on-2` after the four concurrent runs hit the subscription's usage limits (`result.json` records `crashed: KeyboardInterrupt`, which is the manual cancel, not a harness failure).
- **Usage and cost:** API-equivalent cost at Opus 5.5 prices (list dated 2026-11-03; runs used the user's subscription) was $154.57 across the four runs (1,011 API calls, 5.38M cache-write tokens, 369.5M cache-read tokens, 1.88M output tokens), bringing all 22 agent runs since 2026-11-24 to $322.59 (about $17 per active agent hour). On the $100 Max 5x plan, one long MatMul run takes roughly 40 to 70% of a 5-hour window and 2 to 4% of a week; four concurrent runs reach the 5-hour limit in about an hour.

Limits: 2 runs per arm with almost no skill usage; `on-1` and `on-2` were stopped early by the user; these kernels have not yet been tested on the held-out K=1024 capture `a100-ref-388901`.

Evidence: run folders `runs/skill-test/{off-1,off-2,on-1,on-2}/`, each with separated `claude_transcripts/` (fixing a same-second collision between `off-2` and `on-2`) and verified `history/` (178/159, 110/62, 162/137, 114/95 changes/checks matched; `runs/skill-test/validate/` was a 3-minute check, not part of the comparison); usage scripts `runs/skill-test/usage2.py` and `runs/skill-test/limits.py`; kernels and re-measured reports in `runs/canonical-finals/`: `skill_off1_candidate028.llir` (`8e94283302303eac`), `skill_off2_candidate031.llir` (`ad40aaa9bbab1541`), `skill_on1_candidate015.llir` (`7e813be6bf6511c5`), `skill_on2_candidate039.llir` (`d92e0159e68f6d05`), and `speed_candidate062.remeasured_gpu215.json` (`05894579765c712d`). All untracked. Re-measured sequentially on idle `auh7-1b-gpu-215` (GPUs 2 and 0) via `gpu-pool --exclusive`.

## F15: First assembly-level agent run and first full Antigravity run: exact MatMul at 30.56 ms (2026-12-20, re-measured 2026-12-22)

One run on MatMul with FP32 output (K=4096) against capture `a100-ref-381110`, with a 2 active hours limit, on `auh7-1b-gpu-215` at commit `561447e`. It started from native AMD Triton's code. Three things changed together compared with F9 to F13: the provider and model (`antigravity`, `agy` 1.6.1, `gemini-4-neon-high`, effort high), the stage (`amdgcn` assembly in place of LLVM IR), and `--enable-amdgpu-skill`.

| Kernel | Stage | Latency, re-measured alone | Against native AMD Triton (1.26 ms autotuned) |
|---|---|---|---|
| This run's best, candidate 11 (1,270 lines) | `amdgcn` | 30.56 ms | about 24.3 times slower |
| F14's best, `skill_on2_candidate039.llir` | `llir` | 28.61 ms (measured 2026-12-20) | about 22.7 times slower |

- **Exact from assembly:** candidate 11 matches every bit of all 18 visible and all sealed inputs and repeats across launches. The first exact kernel, candidate 2, came after 26.2 minutes at 334.52 ms, and 10 of 12 verified candidates were exact (candidate 0 matched 15 of 18 visible inputs, candidate 1 did not link).
- **Not the fastest:** candidate 11 is about 7% slower than F14's best, so 28.61 ms remains the fastest exact kernel. In-run latency fell from 334.52 to 91.68, 44.79 and 38.23 ms over candidates 2 to 5, then more slowly to 30.55 ms.
- **The skill was used this time:** the trace has 56 skill reads and 8 listings. The agent read the gfx90a instruction and kernel descriptor pages and wrote packed 16-bit instructions such as `v_pk_add_u16` by hand. With no matching run without the skill, this does not show that the skill helped.
- **No early stop:** the run used its full 2 hours in one session, unlike the Claude Code runs that ended with `sessions_exhausted` (F12 to F14).
- **Usage:** 195 model calls (1.33M input, 40.81M cache-read and 850K output tokens), about 4% of the weekly and 17% of the 5-hour Gemini limit.

Limits: one run, so no spread is known. Provider, model, stage and skill changed together, so no difference from earlier runs can be credited to any one of them. The kernel has not been tested on the held-out K=1024 capture `a100-ref-388901`.

Evidence: `runs/agy-matmul-amdgcn/20261220T163907Z_96847c_MatrixMultiplicationBF16OutputFloat32/` with its `antigravity_transcripts/` and `history/` (38 changes, all 38 checks matching the saved candidates), and `runs/canonical-finals/agy_amdgcn_candidate011.amdgcn` (sha256 prefix `db974395c2d59837`) with its `.remeasured.json`. All untracked. Re-measured on `auh7-1b-gpu-215` GPU 0 via `gpu-pool --exclusive` (job `taic_remeasure_agy011`), with no other pool job running.

## F16: Without A100 outputs in the loop, one of four agent attempts was exact, using a rule first learned from A100 outputs (2026-12-21)

Question: can an agent write a bit-exact MI210 kernel when it never sees the A100 outputs or a bit comparison? The installed `triton-rocm` 3.6.0 can compile a kernel for A100 (`sm_80`) to LLVM IR on this AMD machine, with no NVIDIA GPU, so three arms got that code as a reference.

**Correction (2026-12-22, from F17):** the `sm_80` code given to A2, B1 and B2 was not the code the A100 ran. The script left out the pointer alignment that a real launch passes to the compiler. A2 therefore failed because of the experiment, not the agent, and its row says nothing about whether reading the code is enough. B1 and B2 stand, because each GELU output depends on one input, so the load pattern does not change its bits.

Setup: one run per arm, `gemini-4-neon-medium`, one session, 10-minute limit, in the agent container. The agent's only check reported whether the candidate compiled and repeated, whether it agreed with PyTorch under `torch.allclose` (`rtol` and `atol` 1e-2), and the bits of one NaN output. Each final kernel was then scored once against the `held_out` config of capture `a100-ref-381110`.

| Arm | Kernel (config) | Given besides native AMD LLVM IR | Visible inputs exact | Visible values bit-equal | Sealed all equal | Exact |
|---|---|---|---|---|---|---|
| A1 | ReductionSum per row (4 warps) | nothing | 16 / 18 | 90.32% | yes | no |
| A2 | ReductionSum per row (4 warps) | `sm_80` LLVM IR, NaN rule | 3 / 18 | 67.30% | no | no |
| B1 | GELU, FP32 output (block 1024) | `sm_80` LLVM IR, NaN rule | 6 / 18 | 99.61% | no | no |
| B2 | GELU, FP32 output (block 1024) | `sm_80` LLVM IR, NaN rule, `ex2.approx` rule | 18 / 18 | 100% | yes | **yes** (30.9 µs) |

The NaN rule says A100 returns `0x7fffffff` where MI210 returns `0x7fc00000`. The `ex2.approx` rule says A100's result equals exp2 rounded toward zero.

- **B2 was exact on its first check,** and that check could not tell it so. B1 differed only in lacking the `ex2.approx` rule and missed 161 of the 65,280 finite BF16 inputs, by up to 81 steps.
- **B2 is not free of A100 data.** Its `ex2.approx` rule was found in F13 by an agent testing this same GELU kernel against A100 outputs, and is confirmed only for the arguments GELU produces. B2 shows that the rule plus the offline code is enough to rebuild the kernel, not that a new kernel can be matched without A100 measurements.
- **A1 found A100's summation order without the A100 code.** It failed only on the NaN and infinity inputs, where its NaN bits differed. It was not given the NaN rule.
- **A2 was given the wrong code** (see the correction above) and, by the evidence of F17, followed it. The tolerance check passed with the wrong summation order (largest difference 1.5e-5), so that check cannot detect this kind of error.

Limits: one run per arm and two simple kernels, with no MatMul. A1 and A2 differ in both the code and the NaN rule. The held-out config is a different target only for ReductionSum, since GELU's bits do not depend on the config (F2). The capture folder was readable inside the container, but none of the four transcripts mentions it. An earlier round of the same four arms hit its 6-minute limit in every arm and was not scored.

Evidence: `runs/no-oracle-test/v2_{A1,A2,B1,B2}/` with `final.llir` (sha256 prefixes `244f8b0b8dd24f90`, `21f9796cf1d241be`, `182bb17071fe40a6`, `c6aaf874c9759628`), `blind_audit.json`, `trace.jsonl` and `antigravity_transcripts/`; script `runs/no-oracle-test/run_blind.py`; the unscored round in `runs/no-oracle-test/{A1,A2,B1,B2}/`. All untracked. Scored by job `taic_blind_audit` on `auh7-1b-gpu-215`.

## F17: Given the code the A100 ran, five of five blind runs matched ReductionSum exactly (2026-12-22)

Question: is `triton.compile` for A100, run on the AMD machine, enough for an agent to write a bit-exact MI210 kernel with no A100 outputs?

Setup: F16's arm A2 (ReductionSum per row, 4 warps, `sm_80` LLVM IR, NaN rule, tolerance check only, 10-minute limit), five runs one after another with Claude Opus 5.6 at effort high through Claude Code. The prompt was F16's except for one sentence that named an Antigravity tool. Each final kernel was scored once against the `held_out` config of `a100-ref-381110`, after all five runs had ended. This was done twice, changing only the `sm_80` code:

| `sm_80` code given to the agent | Runs exact | Visible inputs exact | Sealed all equal | Latency |
|---|---|---|---|---|
| Compiled without pointer alignment, as in F16 | 0 of 5 | 3 of 18 in every run | no | not measured |
| Compiled with pointer alignment, as in a real launch | **5 of 5** | 18 of 18 in every run | yes | 13.4 to 13.8 µs |

- **The first five failed identically,** with the same number of wrong values on every input as A2 in F16, which used another model. That pointed to the code they were given, not to how they read it.
- **The cause:** at a launch, Triton passes `tt.divisibility = 16` for each pointer that is 16-byte aligned. `triton.compile` needs it in `attrs`, keyed by argument position (`{(0,): [("tt.divisibility", 16)], ...}`); keys by name are silently ignored. Without it each thread loads single values spaced 128 apart, where the A100 loaded groups of 8 neighbours, so the summation order differs.
- **With it, the offline code is the A100's code.** For all 14 configs in captures `a100-ref-381110` and `a100-ref-388901` (MatMul with both outputs at both sizes, ReductionSum, GELU with both outputs), the LLVM IR and PTX compiled here are identical to those saved on the A100, apart from debug information.
- **Each run took about 2 minutes** and one check, 10 to 13 thousand output tokens.

Limits: one simple kernel, whose A100 code uses only FP32 additions, so the NaN rule was the only A100 behaviour the agent had to be told. The captured outputs were used only for scoring. Nothing here tests MatMul or an unseen kernel. An agent still cannot tell on its own whether its kernel is exact.

Evidence: `runs/compile-only-opus/` and `runs/compile-only-opus-aligned/`, each with `run_opus.py` and `r1` to `r5` (`final.llir`, `sm80_offline.llir`, `blind_audit.json`, `trace.jsonl`, `claude_transcripts/`); `runs/compile-only-opus-aligned/check_all_offline_code.py` compares the 14 configs. All untracked. No transcript mentions the captures. Run on `auh7-1b-gpu-215` at commit `561447e`.

## F18: A100's approximate instructions can be reproduced exactly on MI210 (2026-12-22)

`probes/approx_instructions.py` recorded, on one A100, the output bits of `ex2`, `rcp`, `sqrt` and `rsqrt` for all 2^32 FP32 inputs, each with and without `.ftz`, and of `div.full` for three sets of 2^24 pairs. Every chunk repeated. The A100 bits are the reference throughout; float64 was used only to build candidates.

**No simple rule matches.** Share of all 2^32 inputs where a candidate differs from the A100 (`.ftz` forms, NaN bits ignored; the inputs include large ranges with trivial outputs such as 0, infinity and NaN):

| Instruction | MI210's own instruction | Correctly rounded | Rounded toward zero |
|---|---|---|---|
| `ex2` | 4.2% | 4.4% | 12.5% |
| `rcp` | 18.5% | 13.0% | 53.4% |
| `sqrt` | 6.4% | 8.4% | 17.8% |
| `rsqrt` | 11.1% | 10.7% | 22.1% |

So a more accurate result is not a closer one, and **F13's rule that `ex2.approx` rounds toward zero is false in general**. It held only for the arguments GELU produces, as F13 warned.

**A table does match.** Integer code using a table of A100 outputs, run on MI210, equals the A100 on every one of the 2^32 inputs, NaN bits included, for all eight one-input forms:

- **`rcp`, `sqrt`, `rsqrt`:** the mantissa of the result depends only on the 23 mantissa bits of the input (and, for the square roots, on whether the exponent is odd). The exponent follows exactly.
- **`ex2`:** the input is cut to 23 fraction bits, dropping the rest. A negative input that is not a whole number then takes its one's complement, one step below its true negative.
- **Without `.ftz`:** the machine code scales the input by a power of two, runs the same instruction and scales back (`ex2` halves the input and squares the result).
- **Subnormals and NaN:** the `.ftz` forms flush subnormals, and every NaN output is `0x7fffffff`.

**Division** is `numerator * rcp(denominator)` after the scaling in the machine code. Built that way it equals the A100 on all recorded pairs of both forms, where correctly rounded division differs on 17% to 30%. `FMUL.FTZ` flushes when the product, rounded to 24 bits as if the exponent had no lower limit, is below 2^-126 (IEEE tininess after rounding). Flushing the rounded FP32 result instead gave 1,532 wrong edge pairs.

Limits: one A100, one driver. Division is sampled, not proven, though its only approximate step is covered completely. This is a check of the arithmetic in PyTorch integer operations, not yet a kernel: the tables have 2^23 entries (`rcp`, `ex2`) or 2^24 (`sqrt`, `rsqrt`), and their speed inside a kernel is not measured. The tensor cores' `mma` is not covered.

Evidence: A100 job 514384 (`gpu-55`, commit `7a0816c`), `captures/approx_a100_514384/` (checksums verified after copying); scripts and per-instruction reports in `runs/approx-compare/` (`compare.py`, `structure.py`, `ex2_where.py`, `full.py`, `div.py`), run on `auh7-1b-gpu-215`. All untracked.

## F19: A100's approximate instructions as functions an MI210 kernel can call, exact on every input (2026-12-22)

`amd/a100_math.py` turns the recording of F18 into LLVM IR functions (`@a100_ex2`, `@a100_rcp`, `@a100_sqrt`, `@a100_rsqrt`, each also with `_ftz`, and `@a100_div`). F18's tables of full values would need 32 to 64 MB each. Instead, over 128 equal segments of the mantissa a quadratic in integer arithmetic gives the A100's value or one step above it, and one stored bit per value says which. That takes 1 MB for `ex2` or `rcp` and 2 MB for `sqrt` or `rsqrt`. The generator checks every table value and stops if any is off by more.

Called from a Triton kernel on MI210 through `TRITON_KERNEL_OVERRIDE`:

| Function | Inputs compared with the A100 | Mismatches | Time for 2^24 values | Plain AMD instruction |
|---|---|---|---|---|
| `ex2`, both forms | all 2^32 | 0 | 0.12 ms | 0.056 ms |
| `rcp`, `sqrt`, `rsqrt` | all 2^32 | 0 | 0.12 ms | 0.056 ms |
| the same with `_ftz` | all 2^32 | 0 | 0.08 ms | 0.056 ms |
| `div` | the three sets of 2^24 recorded pairs | 0 | 0.48 ms | 0.17 ms (one multiplication) |

The times include loading or storing the values. The one-input kernels run through consecutive inputs, which suits the cache, so scattered inputs will be slower; `div` was timed on random ones.

A trap for tests that replace a kernel: Triton compiles a separate kernel when an integer argument is 1 or divisible by 16, so a replacement made for one value is silently not used for others.

Limits: as in F18, one A100, and division is sampled. No kernel has been matched with these functions yet. The BF16 softmax added for that (`SoftmaxBF16OutputFloat32`) uses only `ex2.approx`, `div.full`, maximum, addition, subtraction and multiplication on the A100, and its bits on MI210 depend on the warp count for 26 of 34 inputs, so its held-out config will be a real test.

Evidence: `runs/a100_math/` (generated files, `check_in_kernel.py`), run on `auh7-1b-gpu-215` GPU jobs `taic_inkernel2_*`. All untracked.

## F20: A blind agent wrote a bit-exact MI210 softmax without seeing A100 outputs (2026-12-22)

Question: do offline A100 code (F17) and the exact math functions (F19) suffice for a kernel that uses the A100's approximate instructions? One Claude Opus 5.6 run (high effort) on `SoftmaxBF16OutputFloat32`, 16 warps, the A100's tuned config. The agent saw the kernel source, native MI210 LLVM IR, the A100 LLVM IR compiled on the MI210 machine, the `@a100_*` functions, the NaN rule (`0x7fffffff`), and the fact that the A100's machine code merges no multiply-adds here. It saw no A100 outputs or score, and the captures folder was hidden from its container. Its only test compared one random input with PyTorch and looked at one NaN. The final kernel was scored once.

| Kernel on MI210 | Visible inputs exact | Visible values bit-equal | Sealed inputs all exact | Largest difference | Latency |
|---|---|---|---|---|---|
| Native Triton | 3 of 18 | 50.5% | no | 24 steps | 0.020 ms |
| Blind agent | 18 of 18 | 100% | yes (16) | 0 | 0.047 ms |

The run took 155 seconds, one check and about 18,000 output tokens. The agent replaced the exponential and the divisions with the exact functions, put empty inline assembly around the exponential to stop AMD's compiler from fusing multiplications with additions, and rebuilt the A100's order of addition within each warp. The exact kernel is 2.3 times slower than native. The native latency was measured with the same evaluator against an MI210 capture, since the evaluator times only exact kernels.

Limits: one run, one kernel, one config and one A100. The 4-warp config was not tried. This differs from the reduction runs of F17 in kernel, warp count, functions, prompt facts and sanity check, so no single one of them can be credited. The speed was not optimized.

Evidence: `runs/softmax-blind/` (`run_softmax.py`, `score.sh`, `FROZEN.sha256`, `r1/`, `native_vs_a100.json`) and `captures/a100-ref-514612/`. All untracked.

## F21: Which PTX Gym kernels the exact math functions cover (2026-12-22)

Every kernel in `ptx_gym.kernels` and `ptx_gym.kernels.bf16` was launched on MI210 in its default config, and the same compile request was repeated offline for the A100. Of 68 kernels, 50 compile. The 16 FP8 kernels do not, because Triton rejects their `fp8e4nv` type for the A100, and `MambaICLR2026Forward` and `MambaICLR2026Step` stop with an inline assembly error.

| Group | Kernels | State |
|---|---|---|
| Ordinary arithmetic, plus at most `ex2`, `rcp`, `rsqrt` or `div.full` | 25 | covered by F19 |
| Tensor-core `mma`: 16 with FP16 inputs and FP32 sums, 4 with BF16, 2 with TF32, 1 with INT8 and FP16 | 23 | no exact model of `mma` as an instruction |
| Floating-point atomic additions | 2 | result can depend on their order |

`FlashSinkhornFusedSchurMatvec`, one of the TF32 kernels, also uses `rcp.approx.ftz.f64`, which has not been recorded.

Limits: this counts instructions and compares no outputs. "Covered" means that nothing is known to be missing, not that a matching kernel exists. Only default configs were compiled. The saved code of ten kernels was compiled with AMD's default `num_stages` and is not the A100's; F22 corrects it. The groups do not change.

Evidence: `runs/kernel-survey/` (`survey.py`, and per kernel the A100 LLVM IR, PTX and counts). Untracked.

## F22: How far unmodified MI210 kernels are from the A100 (2026-12-22)

A100 job 514826 captured 40 PTX Gym kernels (`ptx_gym/capture/gym.py`) in their default configs, on 5 visible and 4 sealed inputs each. The same capture ran on MI210 with unmodified Triton. The 21 kernels without `mma` had identical inputs on both machines:

| Result on MI210 | Kernels |
|---|---|
| Exact on all 9 inputs (8) | `AdversialReLUKernel`, `ReLUFloat16Kernel`, `ChanMixICLR2026SetCache`, `RandomKernel1` to `RandomKernel5` |
| Exact except for NaN bits on the NaN/Inf input (8) | `AddFloat16Kernel`, `ChanMixICLR2026GetCache`, `Dion2TritonPostOrthogonalize`, `GELUFloat16Kernel`, `LionNeurIPS2023Optimizer`, `MatrixMultiplicationFloat32`, `RoPEFloat16Kernel`, `SiLUFloat16Kernel` |
| Numbers differ (5) | `RMSNormFloat16Kernel`, `SigmoidFloat16Kernel`, `SoftmaxFloat16Kernel`, `SwiGLUFloat16Kernel` (at most 1 step), `HouseholderDiagonalizedLinearAttentionICLR2026Backward` (up to 131072 steps) |

Every A100 NaN seen was `0x7fffffff` in FP32 and `0x7fff` in FP16, in the first 500 differing NaNs of each output.

None of the 19 `mma` kernels is exact. For `FlashAttentionNeurIPS2022Backward` and `ForgettingAttentionICLR2025Backward` that comparison means nothing: their inputs differ between the machines on all 9 cases, probably because the inputs come from running the forward kernel.

Offline A100 code (F17) first differed for ten kernels, because the survey passed AMD's default `num_stages` of 2; NVIDIA's is 3. With 3, the offline PTX instructions match the A100's for all 40 kernels.

Limits: exact on 9 inputs does not prove exact on all. FP16 outputs hide small FP32 differences, so `GELUFloat16Kernel` and `SiLUFloat16Kernel` may still differ on other inputs. One A100, default configs only.

Evidence: `captures/a100-gym-514826/`, `runs/gym-capture-test/` (`native_score.py`, `nan_check.py`, `native_vs_a100.json`), `runs/kernel-survey/stages3/`. All untracked.

## F23: Five blind agents, four bit-exact kernels (2026-12-22)

One Claude Opus 5.6 run (high effort) per kernel, for the five kernels of F22 without `mma` whose numbers differ. The setup follows F20, with three changes: the agent could also read the A100's machine code (compiled offline and disassembled), its check compared with the native MI210 kernel instead of PyTorch, and the prompt had rules for FP16 NaN (`0x7fff`) and for merged operations. The agents saw no A100 outputs or scores. All five ran at the same time, each on its own GPU. Each final kernel was scored once, on 5 visible and 4 sealed inputs.

| Kernel | Native exact | Agent exact | Native latency | Agent latency | Output tokens |
|---|---|---|---|---|---|
| `SigmoidFloat16Kernel` | 4 of 9 | 9 of 9 | 0.019 ms | 0.079 ms | 5,929 |
| `SoftmaxFloat16Kernel` | 2 of 9 | 9 of 9 | 0.036 ms | 0.075 ms | 16,899 |
| `RMSNormFloat16Kernel` | 0 of 9 | 9 of 9 | 0.020 ms | 0.020 ms | 11,985 |
| `HouseholderDiagonalizedLinearAttentionICLR2026Backward` | 2 of 9 | 9 of 9 | 0.209 ms | 0.300 ms | 42,344 |
| `SwiGLUFloat16Kernel` | 2 of 9 | **2 of 9** | 0.021 ms | 0.083 ms | 5,722 |

The SwiGLU kernel does the A100's operations in the right order in LLVM IR, but AMD's compiler turned its last multiplication and the conversion to FP16 into `v_fma_mixlo_f16`, which rounds once where the A100 rounds twice. The agent put barriers after its other operations but not there. This is very likely the whole cause: the instruction appears once per output value, and not in the exact Sigmoid, Softmax and RMSNorm kernels (Householder's machine code was not inspected). It is not proven, because no corrected kernel was run. The prompt said that AMD's compiler can fuse operations, but did not name this conversion.

The Householder agent reported one assumption: on the A100 two threads write slightly different values to one shared-memory address, and it assumed that the higher-numbered thread wins. That is not guaranteed by NVIDIA. The A100 outputs agree with it on these 9 inputs.

Limits: one run per kernel, default configs, one A100, so this says nothing about how often a run succeeds. Nobody optimized the speed.

Evidence: `runs/gym-swarm/` (`run_kernel.py`, `child.py`, `score.py`, `FROZEN.sha256`, `runs/<kernel>/`, and `show_asm.py` for the diagnosis). All untracked.

## F24: One missing barrier explains the SwiGLU failure of F23 (2026-12-23)

The failed SwiGLU kernel of F23 was changed by hand in one place: an empty inline assembly (`call float asm "", "=v,0"`) between the last multiplication and the conversion to FP16, so that AMD's compiler cannot merge them into `v_fma_mixlo_f16`. Nothing else changed. Scored once against the same capture, it is exact on all 9 inputs, sealed ones included, where the agent's kernel was exact on 2. Latency is 0.082 ms, against 0.021 ms for native.

So the rule for future prompts is: put a barrier between a multiplication (or fused multiply-add) and a conversion to FP16, unless the A100 also rounds only once.

This is a repair made after seeing the failure and its diagnosis, not a blind result: F23's count stays at four of five.

Evidence: `runs/gym-swarm/swiglu_fix/` (`one_barrier.llir`, `score.json`). Untracked.
