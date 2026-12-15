# What "self-evolution" means in this project

> Object: `kernel-agent` — an operator optimization agent with an RSI strategy pool.
>
> Conclusion first: it can already **get better at a single task** and **reuse a
> strategy across tasks**. It does not yet **decide what to practice next**,
> **generate new tasks**, **keep diverse solutions**, or **compile a winning move
> into an executable skill**. Self-evolution is not fancier prompting; it is
> changing the distribution of future practice.

---

## 0. Start with the audit

```bash
python -m rsi.evolve audit
```

The audit scans `runs/agent/*`, the strategy pool, exemplars and the task suite,
and reports:

```
runs: N | valid performance runs: N | mechanics-only: N
tasks in suite: N | never run: N | runs without valid evidence: N
strategies: N | with evidence: N | with valid evidence: N
exemplars: N | combos: N
memory: facts N | open failures N | verified skills N
```

Two rules make the numbers meaningful:

1. A CPU or replay run is a **mechanics test**, not a performance result. If it
   claims `hardware=ascend-910b` while `device=cpu`, the audit flags it as
   mislabelled.
2. A strategy without evidence is a hypothesis, not knowledge. Confidence only
   moves after measured runs, and only in the direction the evidence supports.

The point of the audit is to prevent the most common failure mode of "self-
improving" agents: a knowledge base that grows while capability stays flat.

---

## 1. The four capabilities, and where this repo stands

| Capability | What it needs | Current state |
|---|---|---|
| Improve on one task | trajectory + feedback + iteration | yes (agent loop + in-run judgment: plateau, repeated breakage, roofline headroom) |
| Reuse across tasks | conditions + retrieval + narrowing | mechanism yes (strategy pool, per-edit credit, measured-edit memory); **not yet shown to beat no-RSI** (P5, `EXPERIMENT.md`) |
| Decide what to practice next | capability matrix + curriculum scoring | partial (`rsi.evolve plan`: bounded gap, learning progress, roofline headroom) |
| Generate new tasks | task synthesis from failure signatures | no (`rsi.synth` relabels the source task; it does not derive new inputs yet) |
| Keep diverse solutions | exemplar archive with novelty | partial (`rsi.exemplars` cell archive; descendant gain used in ranking) |
| Compile wins into skills | template extraction + validation | partial (`rsi.skills`) |

The interesting part is not the rows marked "yes". It is the gap between "reuse"
and "decide": a system that only reuses priors will keep solving the tasks it
already knows. A curriculum that scores *family coverage*, *transfer* and
*evidence gaps* is what changes the practice distribution.

---

## 2. Curriculum scoring

`rsi.evolve plan` scores each task by:

- **family coverage** — how many distinct op families have evidence;
- **transfer** — whether a family is shared by several tasks, so a win
  transfers;
- **evidence gap** — tasks with no valid run or no verified strategy;
- **difficulty penalty** — level 2 costs more than level 1;
- **expected headroom** — prior speedup potential;
- **learning progress** — +1.5 when the latest run beat the earlier best, −2 and
  `needs_knowledge` when the last two runs did not;
- **roofline** — −2 when a solution already runs at ≥ 85% of the achievable floor.

The output is a ranked list, not an automatic schedule. The human (or an outer
agent) still chooses. That boundary is deliberate: an agent that can silently
change its own practice distribution is hard to audit.

---

## 3. Provenance is the load-bearing wall

The RSI loop is only as good as its evidence rules. Three of them matter:

1. **Device provenance.** A run records the device it actually used. A CPU run
   cannot be filed under an NPU scope.
2. **Scope matching is hard.** `soc / cann / bisheng / triton / dtype / form /
   op / shape` must match before a prior is injected. No match means no prior.
3. **Lifecycle.** Facts, failures and skills decay if not re-verified. A stale
   fact is marked `stale`, not silently kept.

Shape features (`half_is_1`, `half_aligned_32b`, `outer_bucket`, `prime_outer`)
exist because the same tile size can have opposite effects on different shapes.
Without them, "block=4096 is faster" becomes folklore that is true half the time.

---

## 3b. Credit per edit, and the evidence ladder (v2)

P5 showed the pool learning nothing: success required an ablation, ablations
only ran on the best solution, and the AscendC loop has no ablation at all, so
no practice could ever leave `seed`.  v2 keeps that bar for `verified` and adds
a cheaper rung below it.

* **Steps** (`rsi.steps`): every edit is an A/B against its parent attempt
  (the iteration the model names in `"parent"`, else the latest passing one).
  ratio = child / parent speedup, with the conservative interval
  [child_lo / parent_hi, child_hi / parent_lo] against the device epsilon.
  The credited practices are the edit's *delta* (what the child uses that the
  parent did not).  Ratios are task-relative, so they average across tasks.
* **Failures are scoped**: a correctness failure is charged to the delta only;
  practices the last passing solution already used are not blamed for a new bug.
* **Measured-edit memory**: effective / negative / broke steps with a bounded
  diff go to `steps.jsonl`; later runs see an index and `recall st-...` the diff.
* **Ladder**: `seed` (textbook hypothesis) -> `candidate` (measured) ->
  `supported` (single-change wins in >= 2 runs, more wins than regressions) ->
  `verified` (ablation + holdout, unchanged).  The prompt now states the level
  instead of telling the model to treat every prior as a verified clue.

## 3c. Engineering judgment (v2)

* **Roofline** (`harness.roofline`): with measured peaks in
  `configs/roofline.json` (`scripts/calibrate_roofline.py`) and a task's
  `work()` (or the io-bytes fallback for elementwise / reduction), each passing
  attempt reports its floor and the fraction of it achieved.
* **RunJudge** (`rsi.judgment`): names a practice whose edits keep breaking
  correctness (a failure splits its blame 1/n over the practices it introduced;
  named at a share of 2), calls a plateau after 3 passing attempts without
  beating the best by more than the noise, and says "finish" near the roofline.
  Replayed on the recorded MLA run it names mla_absorption at iter 5; the real
  run kept re-applying it until iter 6. online_softmax is named too, because
  the two were always introduced together before the first pass.
* **Curriculum**: the "below 1.10x" term is bounded (a 0.11x task used to get
  +29.7 forever); learning progress across runs separates hard-but-moving from
  hard-and-stuck, and stuck tasks are flagged `needs_knowledge`.

## 4. What the next iteration should add

If you want to take this further, the order that has the best return:

1. **Task synthesis from failure signatures.** Turn a minimal repro into a new
   task. This directly expands the practice distribution.
2. **Exemplar diversity.** Keep the top-k solutions per task by *behavioral*
   diversity, not only speed, so the agent sees more than one winning shape.
3. **Skill compilation.** Promote a verified solution into a parameterized
   template with preconditions; require two independent passes before
   `verified`.
4. **Calibration.** Done: `calibration_mae` down-weights over-optimistic
   strategies in retrieval.
5. **Knowledge, not only experience.** Own-run experience rarely contains a
   mechanism the model does not already know; on Ascend the measured gains come
   from hardware constraints and API facts (facts / cards), which are still empty here.
6. **Search breadth.** The loop is one conversation (hill climbing); a beam or
   population over parents, using descendant gain to pick them, is the next step.

None of these require a bigger model. They require better bookkeeping.

---

## 5. Anti-goals

- Do not let the agent edit the evaluator.
- Do not record a mechanics run as a hardware result.
- Do not promote a skill from a single pass.
- Do not inject a prior whose scope does not match.
- Do not optimize the audit metrics instead of the task.

The last one is subtle: if the curriculum rewards "tasks with evidence", an agent
can generate easy tasks to fill the matrix. That is why the plan scores transfer
and headroom, not raw counts.