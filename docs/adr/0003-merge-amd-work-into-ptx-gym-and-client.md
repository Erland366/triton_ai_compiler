# Merge the AMD work into ptx_gym and the client instead of a separate package

Until 2026-12-14 the AMD work lived in its own package, `taic_amd/`, with `bf16_kernels/` and `capture/` beside it, and shared almost no code with the original Triton AI Compiler. The user decided to build on the original's structure instead: one entry point, `python -m agent`, and the original's split between PTX Gym (kernels and verdict) and the client (prompts, providers, search).

- **In PTX Gym**, on the fork `Erland366/ptx_gym`, branch `amd-bit-equality` (upstream is `francois141/ptx_gym`, which we cannot push to): the BF16 kernels (`ptx_gym/kernels/bf16/`, byte-identical to `bf16_kernels/`), the capture tooling (`ptx_gym/capture/`), and the bit-equality verdict (`BitEqualityEvaluator`, a subclass of PTX Gym's `BaseCandidateEvaluator`, with the candidate run in a subprocess by `ptx_gym/evaluation/bit_equality.py`). Existing PTX Gym files are unchanged except for three exports added to `ptx_gym/__init__.py`.
- **In the client**: `agent.py` gains `--target nvidia|amd`, `--stage ptx|llir|amdgcn`, `--loop fixed|tools`, and the provider `claude-code` (ADR 0002). The tool-driven loop is `utils/tools_loop.py`, its five tools `utils/candidate_session.py`, the Agent SDK driver `utils/claude_code.py`, its prompts `prompts/bit_equality.py`, and the history replay `utils/history.py`. NVIDIA PTX runs with the fixed loop keep the original prompts and tool names, so their results stay comparable with the original paper.

The user wants both loops available while deciding which workflow works better: the fixed loop, where the code decides the steps, and the tool-driven loop, where the model does.

Checked before removing the old package: all seven saved exact kernels in `runs/canonical-finals/` gave the same report under the new evaluator, every field except latency (latency within about 1%); the first message of a dry run is byte-identical to the one the GELU run of 2026-12-08 received; native GELU scored 92.43% bit-equal as before.

## Considered Options

- **Keep `taic_amd/` separate:** rejected by the user; it duplicated the original's tools (`launch_verifier`, `apply_ptx_patch`, `verify_current_ptx`) under other names and left most of the repository unused on AMD.
- **Put everything, agent included, inside PTX Gym:** rejected, because PTX Gym owns the verdict and the client owns the search, and mixing them would let search code weaken the verdict.
- **Keep PTX Gym untouched and put everything in the client:** rejected; the verdict belongs next to PTX Gym's own evaluator.

## Consequences

- Not yet implemented, and stopped with an error by `agent.py`: the fixed loop on AMD (it needs AMD versions of the original's repair and improvement prompts, a research choice), the fixed loop with `claude-code` (it needs structured JSON output through the Agent SDK), and bit equality on NVIDIA PTX.
- The AMD environment and the agent image now carry the client's dependencies (`amd/requirements-client.txt`), including the OpenAI and Anthropic SDKs, which the agent never calls without an API key.
- On A100, `python -m ptx_gym.capture.run` now imports PTX Gym, which sets `TRITON_BACKENDS_IN_TREE=1` and imports its 57 kernels; the CUDA image needs `tqdm` for that. Before a new capture, a replication run must show it still reproduces `a100-ref-381110` bit for bit.
- Findings F8 to F13 used `taic_amd/` (commits up to `c0929dc`); runs after this change are a new harness version, even where the check above found no difference.
