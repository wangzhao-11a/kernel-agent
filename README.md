# kernel-agent

**A closed loop for kernel optimization — and a memory that makes the next loop cheaper.**

```
write implementation → build/run → check correctness → measure → structured feedback → revise
```

On top of that loop sits a small recursive-self-improvement (RSI) layer:

```
run trajectory → distill (practice × measurement × expectation gap)
    → strategy pool + combination rules → condition-matched retrieval
    → priors injected into the next run → reuse across tasks
    → conditions narrow as counter-examples arrive → …
```

The same code runs on CPU (for development), NVIDIA GPUs (`--device cuda`) and
Ascend NPUs (`--device npu`). Four representative task families ship with the
repo: SparseFlashAttention, MLA, MoEFinalizeRouting and GroupedMatmul, plus
twelve smaller tasks at two levels.

Zero runtime dependencies beyond NumPy for the core loop. Torch is optional and
only needed for the shipped torch examples and real benchmarking.

---

## Why

An agent that can edit a kernel is easy to build. An agent that *improves* over
time is not, because three things are usually missing:

1. **A trustworthy measurement loop** — isolation, timeouts, warmup, repetitions,
   input-mutation checks, and a rule that a CPU run is never recorded as hardware
   evidence.
2. **Structured feedback** — the agent must see *why* an attempt failed
   (`build_error` / `fail_correctness` / `crash` / `timeout` / `bench_error`),
   not just a score.
3. **Memory with scope** — "this tile size was faster" is useless without the
   SOC, dtype, shape family and compiler version it was measured on.

This repository is an attempt at all three, in a form small enough to read.

---

## Quick start (no GPU needed)

```bash
pip install numpy

# core checks: parsers, pipeline, correctness gates, timeout isolation,
# replay agent, RSI store/retrieval/refinement, memory and forms.
python scripts/self_test.py
python scripts/rsi_v2_selftest.py   # step credit, roofline, judgment, curriculum

# run one task with a reference solution on CPU
python -m harness.runner --task tasks/level2/moe_finalize_routing.py \
    --solution solutions/examples/moe_finalize_routing_torch.py --device cpu

# summarize results
python -m harness.report runs/results.jsonl

# offline agent loop (replay provider, no API key)
python -m agent.loop --task tasks/level1/vector_add.py \
    --provider replay --replay-file configs/replay_vector_add.example.json \
    --device cpu --max-iters 6
```

With torch installed, add the torch examples and the profiling checks:

```bash
pip install torch
python scripts/self_test.py
```

---

## Layout

```
harness/     evaluation loop: task loading, correctness, timing, isolated
             execution, result archiving, profilers (ncu / msprof / torch)
agent/       minimal agent loop: prior injection, declared strategy, failure
             hints, profiling feedback, automatic distillation
rsi/         RSI layer: features, practice library, strategy store, trajectory,
             distill, retrieve, evolve, memory (facts/failures/skills)
tasks/       level1 (4 general tasks) + level2 (8 attention/GEMM/MoE/elementwise)
solutions/   reference solutions and templates
scripts/     self-tests, profiling helpers, dashboard builders
configs/     agent configs and offline replay fixtures
rsi/knowledge/   seed strategy pool + operator memory (JSONL)
```

---

## The evaluation contract

A task is a Python module with a `TASK` dict and three functions:

```python
TASK = {
    "name": "my_op",
    "level": 1,
    "tolerance": {"atol": 1e-5, "rtol": 1e-4},
    "num_trials": 3,
    "warmup": 5,
    "rep": 50,
    "require": [],          # e.g. ["triton"] or ["ascendc"]
}

def make_inputs(device, trial): ...   # return a tuple of tensors
def reference(*inputs): ...           # the ground truth
def run(*inputs): ...                 # the candidate implementation
```

A solution is any file defining `run(...)`. The harness:

- runs each trial in a subprocess with a hard timeout;
- checks output correctness against `reference`;
- rejects solutions that mutate their inputs;
- measures with warmup + repetitions and reports median/p50/p90;
- classifies every failure into a stage (`build_error`, `fail_correctness`,
  `crash`, `timeout`, `bench_error`);
- records provenance (`cpu` / `cuda` / `npu`) so mechanics runs cannot be
  mistaken for hardware results.

---

## The RSI layer

**Trajectory.** Every attempt is archived as JSONL: the code, the declared
strategy, the measured speedup, the expected speedup, the profiler summary and
the failure signature.

**Distillation.** After a run, the trajectory is reduced to:
- which practices were claimed, and which are supported by the diff;
- measured vs expected speedup (calibration);
- failure signatures with a minimal repro.

**Strategy pool.** Strategies are stored with applicability conditions
(`op_class`, hardware, dtypes, shape features). Retrieval is deterministic and
explainable; there are no embeddings.

**Condition narrowing.** If a strategy succeeds on one shape family and fails on
another, the condition set narrows instead of the claim being kept globally.

**Credit per edit.** Every edit is also an A/B against its parent attempt
(`rsi.steps`): the practices it introduced get the task-relative ratio, a
correctness failure is charged only to what the edit introduced, and measured
edits (with a bounded diff) are kept in `steps.jsonl` for later runs to recall.
Evidence levels: `seed` → `candidate` → `supported` (single-change wins in two
runs) → `verified` (ablation + holdout). See `SELF_EVOLUTION.md` §3b.

**Memory.** Three additional stores:
- `facts.jsonl` — authoritative constraints (API rules, alignment, launch rules);
- `failures.jsonl` — error signature + stage + minimal repro + workaround;
- `skills.jsonl` — executable templates with preconditions and validation evidence.

Scope filtering is hard: a fact measured on one SOC, dtype or form is not
injected into a run where it does not match. When in doubt, the agent gets no
prior rather than a wrong one.

**Audit and curriculum.**

```bash
python -m rsi.evolve audit   # capability and evidence audit
python -m rsi.evolve plan    # next practice curriculum
```

The audit deliberately flags "mechanics-only" runs (CPU/replay) that claim
hardware provenance. The plan scores tasks by family coverage, transfer and
evidence gaps, so the next round practices what is actually missing.

---

## Profiling

Three backends, all optional:

```bash
python -m harness.profile_runner --task tasks/level1/vector_add.py \
    --solution solutions/examples/vector_add_good.py --device cpu --backend torch
```

- `torch` — `torch.profiler`, works on CPU/CUDA/NPU;
- `ncu` — NVIDIA Nsight Compute CSV export;
- `msprof` — Ascend msprof export.

The profile summary is fed back into the agent's next prompt as a bottleneck
block (e.g. "host sync dominates", "allocation overhead dominates").

**Roofline headroom.** Measure the achievable peaks once per device, then every
passing attempt reports how close it is to the floor; the loop uses it to say
"finish" near the roofline and "switch mechanism" on a plateau far from it:

```bash
python scripts/calibrate_roofline.py --device npu --write   # fills configs/roofline.json
```

A task can state its minimum work with `def work(*inputs): return {"bytes": ..., "flops": ...}`;
elementwise and reduction tasks fall back to "inputs read once + outputs written once".

---

## What this is not

- Not a kernel library. It does not ship production kernels.
- Not a benchmark leaderboard. Tasks are for development and regression.
- Not a model-training framework.
- Not a replacement for a profiler: it tells the agent *what* changed and
  whether it helped; the profiler explains *why*.

---

## Status and limits

- The core loop is tested on CPU with NumPy and torch. CUDA and NPU paths need
  the corresponding hardware and a matching torch/torch_npu install.
- The shipped reference solutions are correctness oracles, not optimized kernels.
- RSI on vs off has been measured once (P5, `EXPERIMENT.md`): a tiny knowledge
  base hurt, a modest one was neutral. The per-edit credit and roofline judgment
  added since then have not been through that experiment yet.
- Speedup CIs use a t-interval on log ratios below 8 rounds (the bootstrap of
  the median collapses to [min, max] there). Few rounds remain a screening
  signal, not statistical proof. For
  statistically gated service-level tuning, see the sister project
  [`infer-rsi`](https://github.com/wangzhao-11a/infer-rsi).

---

## Related

- [infer-rsi](https://github.com/wangzhao-11a/infer-rsi) — experiment ledger and statistical gate for service-level inference tuning.
- [agent-harness](https://github.com/wangzhao-11a/agent-harness) — zero-dependency harness runtime for LLM agents.

## License

Apache-2.0 — see `LICENSE`.