"""Self-test for the RSI v2 changes: step credit, roofline, judgment, curriculum, SOC keys, CI.

    python scripts/rsi_v2_selftest.py

Runs on CPU in about a minute (two short harness evaluations and one replay
loop); every other check is pure bookkeeping.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RESULTS = {"pass": [], "fail": []}


def check(name, fn):
    try:
        fn()
    except Exception as exc:
        RESULTS["fail"].append((name, exc))
        print("FAIL  %s: %s" % (name, exc))
        traceback.print_exc()
        return
    RESULTS["pass"].append(name)
    print("PASS  %s" % name)


# ---------------------------------------------------------------- statistics
def check_small_n_ci(tmp):
    from harness import stats

    lo, hi = stats.t_interval_log([1.0, 1.05, 1.2])
    assert lo < 0.9 and hi > 1.3, (lo, hi)  # wider than [min, max] = [1.0, 1.2]
    assert stats.bootstrap_ci([1.0, 1.05, 1.2]) == [1.0, 1.2]
    rng = random.Random(7)
    t_cover = b_cover = 0
    trials = 400
    for _ in range(trials):
        vals = [math.exp(rng.gauss(0.0, 0.05)) for _ in range(3)]
        t_lo, t_hi = stats.t_interval_log(vals)
        b_lo, b_hi = stats.bootstrap_ci(vals, n_boot=300)
        t_cover += t_lo <= 1.0 <= t_hi
        b_cover += b_lo <= 1.0 <= b_hi
    assert t_cover / trials >= 0.92, t_cover / trials
    assert b_cover / trials <= 0.85, b_cover / trials
    many = [1.0 + 0.01 * i for i in range(10)]
    assert stats.speedup_ci(many) == stats.bootstrap_ci(many)
    assert stats.speedup_ci([1.0, 1.1, 1.2]) == stats.t_interval_log([1.0, 1.1, 1.2])


# ---------------------------------------------------------------- SOC labels
def check_soc_keys(tmp):
    from harness import device as dev
    from harness import noise

    assert dev.soc_label("Ascend910B4") == "ascend-910b"
    assert dev.soc_label("Ascend950PR") == "ascend-950"
    assert dev.soc_label("Ascend910_9391") == "ascend-910c"
    assert dev.soc_label("") == ""
    assert noise.device_key("npu:0", "ascend-950") == "ascend-950"
    assert noise.device_key("npu", "ascend-910b") == "ascend-910b"
    # A SOC without its own calibration has no epsilon: its gate stays closed.
    assert noise.epsilon_for(device="npu", hardware="ascend-950") is None
    assert noise.epsilon_for(device="npu", hardware="ascend-910b") is not None
    assert noise.device_key("cpu") == "cpu"


# ---------------------------------------------------------------- steps
def _attempt(it, status, speedup, ci, used, source, **extra):
    row = {"iter": it, "status": status, "speedup": speedup, "speedup_ci": ci,
           "strategies_used": used, "strategies_declared": list(used),
           "solution_source": source, "epsilon": 0.01}
    row.update(extra)
    return row


def check_step_extraction(tmp):
    from rsi.steps import extract_steps

    attempts = [
        _attempt(1, "pass", 1.0, [0.98, 1.02], ["A"], "v1"),
        _attempt(2, "fail_correctness", 0.0, None, ["A", "B"], "v2", error="mismatch"),
        _attempt(3, "pass", 1.3, [1.25, 1.35], ["A", "C"], "v3"),
        _attempt(4, "pass", 1.29, [1.24, 1.33], ["A", "C", "D"], "v4"),
        _attempt(5, "pass", 1.0, [0.97, 1.03], ["A", "C", "E"], "v5", parent_iter=3),
        _attempt(6, "pass", 1.01, [0.98, 1.03], ["A", "C", "E"], "v5"),  # re-run, same code
        _attempt(7, "build_error", 0.0, None, [], "v7"),
        {"iter": "ablation:A", "kind": "ablation", "status": "pass", "speedup": 1.0},
    ]
    steps = {s["child_iter"]: s for s in extract_steps(attempts)}
    assert sorted(steps) == [1, 2, 3, 4, 5], sorted(steps)
    assert steps[1]["parent_kind"] == "reference" and steps[1]["outcome"] == "neutral"
    assert steps[2]["outcome"] == "broke" and steps[2]["delta"] == ["B"], steps[2]
    assert steps[3]["parent_iter"] == 1 and steps[3]["delta"] == ["C"]
    assert steps[3]["outcome"] == "effective" and steps[3]["single_change"], steps[3]
    assert steps[4]["outcome"] == "neutral" and steps[4]["delta"] == ["D"], steps[4]
    assert steps[5]["parent_iter"] == 3 and steps[5]["outcome"] == "negative", steps[5]
    assert steps[5]["delta"] == ["E"] and steps[5]["removed"] == [], steps[5]
    assert "-v3" in steps[5]["diff"] and "+v5" in steps[5]["diff"], steps[5]["diff"]
    # Uncalibrated device: no epsilon anywhere -> every measured step is neutral.
    plain = [dict(a, epsilon=None) for a in attempts if a.get("kind") != "ablation"]
    outcomes = {s["outcome"] for s in extract_steps(plain, epsilon=None)}
    assert outcomes <= {"neutral", "broke"}, outcomes


def check_store_promotion(tmp):
    from rsi.store import StrategyStore

    store = StrategyStore(os.path.join(tmp, "promo_kb"))
    sid = store.find_by_key("block_tiling")["id"]
    base = {"outcome": "effective", "ratio": 1.2, "single_change": True, "parent_kind": "attempt"}
    store.record_step(sid, dict(base, id="st-ref", run_id="r0", parent_kind="reference"))
    assert store.strategies[sid]["confidence"] == "seed"
    assert store.strategies[sid]["step_stats"]["from_reference"] == 1
    store.record_step(sid, dict(base, id="st-1", run_id="r1"))
    assert store.strategies[sid]["confidence"] == "seed"  # one run is not a reproduction
    store.record_step(sid, dict(base, id="st-2", run_id="r2"))
    assert store.strategies[sid]["confidence"] == "supported", store.strategies[sid]["confidence"]
    # A single success without holdout keeps `supported` (it used to reset to candidate).
    store.record_evidence(sid, "t", "toy", 1.2, "success", run_id="r3", holdout_ok=None)
    assert store.strategies[sid]["confidence"] == "supported"
    for i in range(2):
        store.record_step(sid, dict(base, id="st-n%d" % i, run_id="rn%d" % i,
                                    outcome="negative", ratio=0.8))
    assert store.strategies[sid]["confidence"] == "candidate", store.strategies[sid]
    reloaded = StrategyStore(os.path.join(tmp, "promo_kb"))
    assert reloaded.strategies[sid]["step_stats"]["single_negative"] == 2


def check_retrieval_uses_steps(tmp):
    from rsi.retrieve import priors_block, retrieve
    from rsi.store import StrategyStore

    store = StrategyStore(os.path.join(tmp, "rank_kb"))
    good = store.upsert(statement="good edit", key="good", tags=["softmax"], op_class=["reduction"])
    risky = store.upsert(statement="risky edit", key="risky", tags=["softmax"], op_class=["reduction"])
    plain = store.upsert(statement="plain edit", key="plain", tags=["softmax"], op_class=["reduction"])
    for i in range(3):
        store.record_step(good["id"], {"id": "g%d" % i, "run_id": "r%d" % i, "outcome": "effective",
                                       "ratio": 1.15, "single_change": True, "parent_kind": "attempt"})
        store.record_step(risky["id"], {"id": "k%d" % i, "run_id": "r%d" % i, "outcome": "broke",
                                        "ratio": None, "single_change": True, "parent_kind": "attempt"})
    feats = {"tags": ["softmax"], "op_class": "reduction", "dtypes": ["float32"]}
    ranked = [s.get("key") for s, _score, _m in retrieve(store, feats, "cpu", top_k=20, min_match=0)]
    assert ranked.index("good") < ranked.index("plain") < ranked.index("risky"), ranked
    block = priors_block(feats, "cpu", retrieve(store, feats, "cpu", top_k=3, min_match=0), [])
    assert "A/B edits +3" in block and "supported" in block, block


def _write_run(run_dir, attempts, task="toy_softmax"):
    os.makedirs(run_dir, exist_ok=True)
    meta = {"task": task, "task_file": "", "device": "cpu", "hardware": "cpu",
            "features": {"name": task, "op_class": "reduction", "tags": ["softmax", "reduction"],
                         "dtypes": ["float32"]},
            "best": None}
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    with open(os.path.join(run_dir, "attempts.jsonl"), "w", encoding="utf-8") as fh:
        for row in attempts:
            fh.write(json.dumps(row) + "\n")


SRC1 = "def run(x):\n    m = x.max()\n    e = (x - m).exp()\n    return e / e.sum()\n"
SRC2 = SRC1.replace("    return", "    tile = 128\n    return e[:tile].sum() * 0 + ") + "\n"
SRC3 = SRC1.replace("    return", "    tile = 256  # block\n    return")


def _toy_attempts():
    declared = ["online_softmax", "block_tiling"]
    return [
        {"iter": 1, "status": "pass", "speedup": 1.0, "speedup_ci": [0.99, 1.01], "epsilon": 0.01,
         "strategies_declared": ["online_softmax"], "solution_source": SRC1},
        {"iter": 2, "status": "fail_correctness", "speedup": 0.0, "speedup_ci": None, "epsilon": 0.01,
         "strategies_declared": declared, "solution_source": SRC2, "error": "mismatch"},
        {"iter": 3, "status": "pass", "speedup": 1.2, "speedup_ci": [1.15, 1.25], "epsilon": 0.01,
         "strategies_declared": declared, "solution_source": SRC3},
    ]


def check_distill_steps(tmp):
    from agent.loop import _recall_record
    from rsi.distill import distill_run
    from rsi.steps import read_steps, render_steps_index, retrieve_steps
    from rsi.store import StrategyStore

    root = os.path.join(tmp, "distill_kb")
    store = StrategyStore(root)
    run1 = os.path.join(tmp, "runs", "run_a")
    _write_run(run1, _toy_attempts())
    report = distill_run(run1, store=store)
    steps = report["steps"]
    assert steps["n"] == 3 and steps["broke"] == 1 and steps["effective"] == 1, steps
    assert steps["stored"] == 2, steps
    soft = store.find_by_key("online_softmax")
    tiling = store.find_by_key("block_tiling")
    # The new bug in iter 2 is charged to block_tiling (introduced there), not online_softmax.
    assert int(soft["stats"].get("failed") or 0) == 0, soft["stats"]
    assert int(tiling["stats"].get("failed") or 0) == 1, tiling["stats"]
    assert report.get("failure_scoped"), report
    assert tiling["step_stats"]["single_effective"] == 1 and tiling["step_stats"]["broke"] == 1
    assert tiling["confidence"] == "seed"
    again = distill_run(run1, store=store)
    assert (again.get("steps") or {}).get("skipped") == "already distilled", again.get("steps")

    run2 = os.path.join(tmp, "runs", "run_b")
    _write_run(run2, _toy_attempts())
    report2 = distill_run(run2, store=store)
    assert tiling["id"] in report2["steps"]["supported"], report2["steps"]
    assert StrategyStore(root).find_by_key("block_tiling")["confidence"] == "supported"

    rows = read_steps(root)
    assert len(rows) == 4 and all(r.get("diff") for r in rows), rows
    shown = retrieve_steps(root, {"name": "toy_softmax", "op_class": "reduction"}, "cpu")
    assert shown and all(r["outcome"] == "effective" for r in shown), shown
    assert not retrieve_steps(root, {"name": "toy_softmax", "op_class": "reduction"}, "ascend-910b")
    index = render_steps_index(shown)
    assert "WIN" in index and shown[0]["id"] in index, index
    body = _recall_record(None, None, shown[0]["id"], root)
    assert body and '"diff"' in body and "tile = 256" in body, body


def check_undeclared_steps_not_credited(tmp):
    from rsi.distill import distill_run
    from rsi.store import StrategyStore

    store = StrategyStore(os.path.join(tmp, "undeclared_kb"))
    run = os.path.join(tmp, "runs", "run_undeclared")
    _write_run(run, [dict(a, strategies_declared=[]) for a in _toy_attempts()])
    steps = distill_run(run, store=store)["steps"]
    # Kept as measured-edit memory, but keyword hits do not credit a practice.
    assert steps["stored"] == 2 and steps["credited"] == 0, steps
    assert not any((st.get("step_stats") or {}).get("effective") for st in store.strategies.values())


# ---------------------------------------------------------------- judgment
def check_run_judge(tmp):
    from rsi.judgment import RunJudge

    judge = RunJudge()
    assert judge.observe("fail_correctness", delta=["stg-0009"]) == []
    notes = judge.observe("fail_correctness", delta=["stg-0009"], names={"stg-0009": "mla_absorption"})
    assert notes and "mla_absorption" in notes[0] and "keeps breaking" in notes[0], notes
    assert judge.observe("fail_correctness", delta=["stg-0009"]) == []  # named once
    # Co-introduced practices share the blame: two 3-practice failures flag none.
    shared = RunJudge()
    for _ in range(2):
        assert shared.observe("fail_correctness", delta=["a", "b", "c"]) == []
    judge = RunJudge()
    outs = [judge.observe("pass", speedup=s, epsilon=0.01) for s in (1.00, 1.005, 0.99, 1.0)]
    assert outs[:3] == [[], [], []] and outs[3] and "plateau" in outs[3][0], outs
    near = RunJudge().observe("pass", speedup=2.0, epsilon=0.01,
                              roofline={"fraction": 0.9, "bound": "memory"})
    assert near and "90%" in near[0] and "finish" in near[0], near
    far = RunJudge()
    for s in (1.0, 1.0, 1.0, 1.0):
        msg = far.observe("pass", speedup=s, epsilon=0.01, roofline={"fraction": 0.2, "bound": "memory"})
    assert msg and "20% of the achievable roofline" in msg[0], msg


# ---------------------------------------------------------------- roofline
class _Module:
    pass


class _Task:
    def __init__(self, work=None):
        self.module = _Module()
        if work:
            self.module.work = work


def check_roofline_math(tmp):
    import numpy as np

    from harness import roofline

    a, b = np.zeros(1000, dtype=np.float32), np.zeros(1000, dtype=np.float32)
    est = roofline.estimate_work(_Task(), (a, b), a, op_class="elementwise")
    assert est["bytes"] == 12000 and est["estimated"], est
    assert roofline.estimate_work(_Task(), (a,), a, op_class="attention") is None
    declared = roofline.estimate_work(_Task(lambda x: {"bytes": 10, "flops": 99}), (a,), None, "attention")
    assert declared == {"bytes": 10, "flops": 99, "estimated": False, "source": "task.work"}, declared
    info = roofline.headroom({"bytes": 1e8, "flops": 0, "estimated": False}, 2.0,
                             {"bandwidth_gbps": 100.0, "device_key": "cpu"})
    assert info["bound"] == "memory" and abs(info["floor_ms"] - 1.0) < 1e-9, info
    assert info["fraction"] == 0.5 and info["headroom"] == 2.0, info
    assert "50% of achievable" in roofline.render(info)
    compute = roofline.headroom({"bytes": 1e6, "flops": 2e12, "estimated": False}, 100.0,
                                {"bandwidth_gbps": 100.0, "flops_tflops": {"float32": 40.0}})
    assert compute["bound"] == "compute" and abs(compute["floor_ms"] - 50.0) < 1e-6, compute
    over = roofline.headroom({"bytes": 1e9, "estimated": True}, 1.0, {"bandwidth_gbps": 100.0})
    assert "work estimate is too high" in roofline.render(over)
    assert roofline.headroom({"bytes": 1e8}, 1.0, None) is None


def check_roofline_in_harness(tmp):
    from harness.runner import run_evaluation

    path = os.path.join(tmp, "roofline.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"devices": {"cpu": {"bandwidth_gbps": 5.0, "flops_tflops": {"float32": 0.1}}}}, fh)
    os.environ["KERNEL_AGENT_ROOFLINE"] = path
    try:
        result = run_evaluation(
            task=os.path.join(ROOT, "tasks", "level1", "vector_add.py"),
            solution=os.path.join(ROOT, "solutions", "examples", "vector_add_good.py"),
            device="cpu", timeout=300, out_dir=os.path.join(tmp, "roof_out"),
            results_file=os.path.join(tmp, "roof_results.jsonl"), quiet=True)
    finally:
        os.environ.pop("KERNEL_AGENT_ROOFLINE", None)
    assert result.get("status") in ("pass", "pass_unstable"), result.get("error")
    info = (result.get("timing") or {}).get("roofline")
    assert info and info["bound"] == "memory" and info["fraction"] > 0, info
    assert (result.get("timing") or {}).get("ci_method") == "t-log", result.get("timing")


# ---------------------------------------------------------------- curriculum
def check_curriculum(tmp):
    from rsi.evolve import build_plan, learning_progress

    def run(task, best, ts, fraction=None):
        return {"task": task, "valid_evidence": True, "best_speedup": best, "attempts": 4,
                "passes": 3, "timestamp": ts, "roofline_fraction": fraction}

    stuck = [run("t_stuck", 0.11, "2026-11-0%d" % d) for d in (1, 2, 3)]
    moving = [run("t_moving", 0.5, "2026-11-01"), run("t_moving", 0.8, "2026-11-02")]
    assert learning_progress(stuck)["state"] == "stalled"
    assert learning_progress(moving)["state"] == "improving"
    tasks = [{"name": name, "path": name + ".py", "level": 1, "op_class": "moe", "dtypes": [],
              "features": {}, "expected_speedup": 1.0} for name in ("t_stuck", "t_moving")]
    plan = {row["task"]: row for row in build_plan({"runs": stuck + moving, "tasks": tasks,
                                                    "memory": {}}, top=5)}
    assert plan["t_moving"]["score"] > plan["t_stuck"]["score"], plan
    assert plan["t_stuck"]["needs_knowledge"] and not plan["t_moving"]["needs_knowledge"]
    assert plan["t_stuck"]["score"] < 10, plan["t_stuck"]  # bounded gap term
    near = [run("t_near", 1.5, "2026-11-01", 0.9), run("t_near", 1.5, "2026-11-02", 0.92)]
    far = [run("t_far", 1.5, "2026-11-01", 0.2), run("t_far", 1.5, "2026-11-02", 0.25)]
    tasks2 = [dict(tasks[0], name="t_near"), dict(tasks[0], name="t_far")]
    plan2 = {row["task"]: row for row in build_plan({"runs": near + far, "tasks": tasks2,
                                                     "memory": {}}, top=5)}
    assert plan2["t_far"]["score"] > plan2["t_near"]["score"], plan2


# ---------------------------------------------------------------- prompts / exemplars
def check_prompt_and_exemplars(tmp):
    from agent.prompts import build_feedback, system_prompt
    from rsi.exemplars import _score

    sys_text = system_prompt("cpu", 1e-5, 1e-5, 5, 50, "eager")
    assert "verified clues" not in sys_text and "\"parent\"" in sys_text, sys_text
    fb = build_feedback(3, "pass", "ok", 1.1, {"speedup": 1.1}, roofline="Roofline: x",
                        judgment=["Judgment: plateau"])
    assert "Roofline: x" in fb and "Judgment: plateau" in fb, fb
    feats = {"tags": ["softmax"], "op_class": "reduction", "dtypes": ["float32"], "name": "t"}
    row = {"tags": ["softmax"], "op_class": "reduction", "hardware": "cpu", "dtypes": ["float32"],
           "task": "x", "speedup": 1.2}
    assert _score(dict(row, descendant_gain=0.3), feats, "cpu") > _score(row, feats, "cpu")


# ---------------------------------------------------------------- loop end to end
def check_loop_parent_and_steps(tmp):
    good = "def run(x, y):\n    return x + y\n"
    good2 = "import torch\n\n\ndef run(x, y):\n    return torch.add(x, y)\n"
    replay = os.path.join(tmp, "replay_v2.json")
    with open(replay, "w", encoding="utf-8") as fh:
        json.dump({"responses": [
            json.dumps({"action": "write_solution", "content": good}),
            json.dumps({"action": "write_solution", "content": good2, "parent": 1,
                        "strategies": ["reduce_launch_overhead"], "expected_speedup": 1.0}),
            json.dumps({"action": "finish", "summary": "v2 self-test"}),
        ]}, fh)
    out_dir = os.path.join(tmp, "loop_runs")
    cmd = [sys.executable, "-m", "agent.loop", "--task", os.path.join(ROOT, "tasks", "level1", "vector_add.py"),
           "--provider", "replay", "--replay-file", replay, "--device", "cpu", "--hardware", "cpu",
           "--out-dir", out_dir, "--knowledge-root", os.path.join(tmp, "loop_kb"),
           "--results-file", os.path.join(tmp, "loop_results.jsonl"), "--max-iters", "4",
           "--target-speedup", "100", "--profiler", "off", "--no-ablate", "--timeout", "300"]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=900)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    run_dir = os.path.dirname(glob.glob(os.path.join(out_dir, "*", "meta.json"))[0])
    rows = [json.loads(line) for line in open(os.path.join(run_dir, "attempts.jsonl"), encoding="utf-8")]
    assert rows[1]["parent_iter"] == 1 and rows[0]["parent_iter"] is None, rows
    meta = json.load(open(os.path.join(run_dir, "meta.json"), encoding="utf-8"))
    steps = (meta["rsi"].get("distill") or {}).get("steps") or {}
    assert steps.get("n") == 2, meta["rsi"].get("distill")


def main() -> int:
    tmp = tempfile.mkdtemp(prefix="kernel_agent_rsi_v2_")
    try:
        check("stats: small-n CI keeps 95% coverage (t on logs), bootstrap above 8 rounds",
              lambda: check_small_n_ci(tmp))
        check("soc: NPUs are keyed by SOC; an uncalibrated SOC has no epsilon",
              lambda: check_soc_keys(tmp))
        check("steps: parent->child extraction, delta, outcomes, re-runs skipped",
              lambda: check_step_extraction(tmp))
        check("store: single-change wins in 2 runs promote to supported; regressions demote",
              lambda: check_store_promotion(tmp))
        check("retrieve: step evidence ranks practices; broke edits pay a risk penalty",
              lambda: check_retrieval_uses_steps(tmp))
        check("distill: failures charged to the edit delta; steps stored, recalled, promoted",
              lambda: check_distill_steps(tmp))
        check("steps: undeclared edits are remembered but credit no practice",
              lambda: check_undeclared_steps_not_credited(tmp))
        check("judgment: repeated breakage, plateau, near-roofline directives",
              lambda: check_run_judge(tmp))
        check("roofline: work estimate, floors, rendering",
              lambda: check_roofline_math(tmp))
        check("roofline: harness attaches headroom on a calibrated device",
              lambda: check_roofline_in_harness(tmp))
        check("curriculum: bounded gap, learning progress, roofline headroom",
              lambda: check_curriculum(tmp))
        check("prompt: evidence levels instead of 'verified clues'; exemplar metaproductivity",
              lambda: check_prompt_and_exemplars(tmp))
        check("loop: parent field and step distillation end to end (replay, CPU)",
              lambda: check_loop_parent_and_steps(tmp))
    finally:
        print("\n" + "=" * 64)
        print("passed: %d | failed: %d" % (len(RESULTS["pass"]), len(RESULTS["fail"])))
        if not RESULTS["fail"]:
            shutil.rmtree(tmp, ignore_errors=True)
        else:
            print("temp artifacts: %s" % tmp)
    return 0 if not RESULTS["fail"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
