"""Minimal kernel-optimization agent loop with RSI (recursive self-improvement).

Pipeline per run:
    retrieve strategy priors (condition match) -> prompt the model -> evaluate each attempt
    -> record attempts.jsonl + trajectory.json -> distill into the strategy pool
    -> (next run, same or other task) updated priors.

Any other agent (OpenHands, Claude Agent SDK, ...) can drive the same evaluation through
`python -m harness.runner`; this loop exists so the pipeline works end-to-end out of the box,
including fully offline (replay) runs for testing.

    # real model on the 910B server
    export DEEPSEEK_API_KEY=sk-...
    python -m agent.loop --task tasks/level2/mla_attention.py --device npu \\
        --provider openai --model deepseek-chat --base-url https://api.deepseek.com/v1

    # offline mechanics test (no API key, no NPU)
    python -m agent.loop --task tasks/level1/vector_add.py --provider replay \\
        --replay-file configs/replay_vector_add.example.json

    # what priors would this task get? (no agent run)
    python -m rsi.retrieve --task tasks/level2/grouped_matmul.py --hardware ascend-910b
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent import llm as llm_mod  # noqa: E402
from agent.prompts import build_ablation_prompt, build_feedback, build_task_prompt, system_prompt  # noqa: E402
from harness import device as dev  # noqa: E402
from harness.runner import run_evaluation  # noqa: E402
from harness.tasks import load_task  # noqa: E402
from harness.worker import format_summary  # noqa: E402
from rsi import bottlenecks  # noqa: E402
from rsi.cards import DEFAULT_KB_ROOT as DEFAULT_CANN_KB_ROOT  # noqa: E402
from rsi.cards import read_card, render_candidates, retrieve_cards  # noqa: E402
from rsi.detectors import match as detector_match  # noqa: E402
from rsi.detectors import validate_ablation  # noqa: E402
from rsi.distill import attribute_from_source, distill_run, expand_declared, resolve_declared  # noqa: E402
from rsi.exemplars import render_exemplars_index, retrieve_exemplars  # noqa: E402
from rsi.features import hardware_from_device, task_features  # noqa: E402
from rsi.forms import form_for, form_hint  # noqa: E402
from rsi.judgment import RunJudge  # noqa: E402
from rsi.memory import MemoryStore  # noqa: E402
from rsi.memory import shape_signature  # noqa: E402
from rsi.provenance import provenance  # noqa: E402
from rsi.retrieve import combos_for, failure_hints, priors_block, retrieve  # noqa: E402
from rsi.store import DEFAULT_ROOT as DEFAULT_KNOWLEDGE_ROOT  # noqa: E402
from rsi.steps import find_step, read_steps, render_steps_index, retrieve_steps  # noqa: E402
from rsi.store import StrategyStore  # noqa: E402
from rsi.trajectory import build_trajectory  # noqa: E402
from harness import roofline as roofline_mod  # noqa: E402


def parse_action(text: str):
    """Extract one JSON action object from a model reply (tolerates fences and prose)."""
    if not text:
        return None, "empty response"
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"```\s*$", "", s).strip()
    try:
        obj = json.loads(s)
    except Exception:
        start, end = s.find("{"), s.rfind("}")
        if start < 0 or end <= start:
            return None, "no JSON object found in reply"
        try:
            obj = json.loads(s[start:end + 1])
        except Exception as exc:
            return None, "invalid JSON: %s" % exc
    if not isinstance(obj, dict) or "action" not in obj:
        return None, "reply is not a JSON action object (missing 'action')"
    return obj, None


def _load_config(path: str) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _recall_record(store, mem, record_id: str, knowledge_root: str):
    """Return the full JSON of one memory record by id or category prefix.

    Accepts the exact ids shown in the index (fact-0001, fail-0002, sk-0003,
    stg-0004, ex-<hash>) and the short category prefixes f-/fl-/sk-/s-/ex-,
    which fetch the newest record of that kind.  Returns None when nothing
    matches.
    """
    rid = str(record_id or "").strip()
    if not rid:
        return None
    # Measured edits (rsi.steps): parent->child diffs with their A/B ratio.
    if rid.startswith("st-"):
        if rid == "st-":
            rows = read_steps(knowledge_root)
            row = rows[-1] if rows else None
        else:
            row = find_step(knowledge_root, rid)
        return json.dumps(row, ensure_ascii=False, indent=2) if row else None
    # Category aliases used by the plan's recall contract.
    aliases = {
        "f-": "fact", "fl-": "failure", "sk-": "skill", "s-": "strategy", "ex-": "exemplar",
    }
    if rid in aliases:
        kind = aliases[rid]
        if mem is not None:
            rows = {"fact": mem.facts, "failure": mem.failures, "skill": mem.skills}.get(kind)
            if rows:
                return json.dumps(rows[-1], ensure_ascii=False, indent=2)
        if kind == "strategy" and store is not None and store.strategies:
            row = store.strategies[sorted(store.strategies)[-1]]
            return json.dumps(row, ensure_ascii=False, indent=2)
        if kind == "exemplar":
            try:
                from rsi.exemplars import _read_jsonl, EXEMPLARS_FILE
                rows = _read_jsonl(os.path.join(knowledge_root, EXEMPLARS_FILE))
            except Exception:
                return None
            if rows:
                return json.dumps(rows[-1], ensure_ascii=False, indent=2)
        return None

    # Exact id lookup across every pool.
    if mem is not None:
        for rows in (mem.facts, mem.failures, mem.skills):
            for row in rows:
                if str(row.get("id") or "") == rid:
                    return json.dumps(row, ensure_ascii=False, indent=2)
    if store is not None:
        row = store.strategies.get(rid)
        if row is not None:
            return json.dumps(row, ensure_ascii=False, indent=2)
    try:
        from rsi.exemplars import _read_jsonl, EXEMPLARS_FILE
        for row in _read_jsonl(os.path.join(knowledge_root, EXEMPLARS_FILE)):
            if str(row.get("id") or "") == rid:
                return json.dumps(row, ensure_ascii=False, indent=2)
    except Exception:
        pass
    return None


def _write_meta(run_dir: str, meta: dict) -> None:
    with open(os.path.join(run_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)


def _memory_pseudo(result: dict) -> dict:
    """Adapt a harness result to the shape expected by MemoryStore failure extraction."""
    status = result.get("status")
    trials = (result.get("correctness") or {}).get("trials") or []
    failed = [t for t in trials if not t.get("ok")]
    return {
        "status": status,
        "error": result.get("error"),
        "case_summary": {"failed": len(failed), "total": len(trials)},
        "cases": [{"passed": bool(t.get("ok"))} for t in trials],
        "test": {"tail": result.get("error") or ""},
        "build": {"tail": result.get("error") or ""},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="agent.loop", description="Kernel optimization agent loop with RSI.")
    ap.add_argument("--task", required=True)
    ap.add_argument("--config", default=None, help="JSON file with provider/model/base_url/... defaults")
    ap.add_argument("--provider", default=None, choices=["openai", "anthropic", "replay"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--target-speedup", type=float, default=None)
    ap.add_argument("--keep-going", action="store_true", help="keep iterating after the target is reached")
    ap.add_argument("--replay-file", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--hardware", default="", help="hardware label for strategy matching (default: task meta / device)")
    ap.add_argument("--require", default="", help="run-level requirements forwarded to the harness, e.g. 'triton'")
    ap.add_argument("--warmup", type=int, default=None)
    ap.add_argument("--rep", type=int, default=None)
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--profiler", default="torch", choices=["off", "torch", "msprof", "ncu"],
                    help="profiling backend fed back into the loop (default torch = cross-platform)")
    ap.add_argument("--profile-every", type=int, default=2,
                    help="auto-profile after every Nth passing iteration (0 = only via the profile action)")
    ap.add_argument("--ablate-budget", type=int, default=3,
                    help="max strategies ablated per run (0 disables the ablation phase)")
    ap.add_argument("--no-ablate", action="store_true", help="skip the ablation phase")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "runs", "agent"))
    ap.add_argument("--results-file", default=None)
    ap.add_argument("--knowledge-root", default=DEFAULT_KNOWLEDGE_ROOT)
    ap.add_argument("--kb-root", default=DEFAULT_CANN_KB_ROOT,
                    help="cannbot-knowledge checkout used as a read-on-demand knowledge source")
    ap.add_argument("--kb-cards", type=int, default=4,
                    help="max knowledge-card candidates in the prompt (0 disables the block)")
    ap.add_argument("--no-kb-auto", action="store_true",
                    help="do not auto-load the best matching card body for kernel-form tasks")
    ap.add_argument("--no-rsi", action="store_true", help="disable priors / attribution / distillation")
    ap.add_argument("--no-memory", action="store_true",
                    help="disable operator memory (facts/failures/skills) for this run")
    ap.add_argument("--no-distill", action="store_true", help="do not update the strategy pool at the end")
    ap.add_argument("--verify-distill", action="store_true", help="replay attempts before distilling")
    ap.add_argument("--strict-provenance", dest="strict_provenance", action="store_true", default=True,
                    help="(default) refuse to update performance evidence when device != claimed hardware "
                         "(e.g. CPU mechanics run labelled ascend-910b)")
    ap.add_argument("--allow-mechanics-evidence", dest="strict_provenance", action="store_false",
                    help="explicitly allow mechanics-only runs to update evidence under the claimed hardware")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    cfg = _load_config(args.config)

    def pick(name, default=None):
        value = getattr(args, name, None)
        return value if value is not None else cfg.get(name, default)

    provider = pick("provider", "openai")
    model = pick("model", "")
    base_url = pick("base_url", "")
    temperature = float(pick("temperature", 0.2))
    max_iters = int(pick("max_iters", 12))
    target = float(pick("target_speedup", 1.0))
    api_key_env = pick("api_key_env", "") or ""
    use_rsi = not args.no_rsi

    task = load_task(args.task)
    # run-level requirements become part of the task's constraints (prompt + harness)
    cli_requires = [part.strip().lower() for part in str(args.require or "").split(",") if part.strip()]
    if cli_requires:
        task.meta["require"] = sorted(set([str(r).lower() for r in (task.meta.get("require") or [])] + cli_requires))
    resolved_device = dev.resolve_device(args.device)
    feats = task_features(task)
    hardware = args.hardware or feats.get("hardware") or hardware_from_device(resolved_device)
    try:
        spec0 = (task.input_specs or [{}])[0] if task.input_specs else {}
        shape_sig = (shape_signature(spec0.get("shape"), -1,
                                     (feats.get("dtypes") or ["float32"])[0])
                     if spec0.get("shape") else {})
    except Exception:
        shape_sig = {}

    store = StrategyStore(args.knowledge_root) if use_rsi else None
    matched = retrieve(store, feats, hardware, top_k=5) if use_rsi else []
    combos = combos_for(store, [s["id"] for s, _score, _match in matched]) if use_rsi else []
    priors = priors_block(feats, hardware, matched, combos) if use_rsi else ""
    exemplars = retrieve_exemplars(args.knowledge_root, feats, hardware, top_k=2) if use_rsi else []
    exemplar_block = render_exemplars_index(exemplars)
    steps_shown = retrieve_steps(args.knowledge_root, feats, hardware, top_k=3) if use_rsi else []
    steps_block = render_steps_index(steps_shown)
    if steps_block:
        exemplar_block = (exemplar_block + "\n\n" + steps_block) if exemplar_block else steps_block
    form = form_for(feats)
    form_block = form_hint(feats)
    mem = MemoryStore(args.knowledge_root) if (use_rsi and not args.no_memory) else None
    mem_features = {
        "op": task.name,
        "op_family": feats.get("op_class") or "",
        "soc": hardware,
        "dtype": feats.get("dtypes") or [],
        "form": (["triton"] if form == "triton_kernel"
                 else (["torch_fused"] if form == "torch_fused_first" else [])),
        "task": task.name,
    }
    mem_prov = provenance({"device": resolved_device, "hardware": hardware})
    mem_write_features = dict(mem_features)
    if not mem_prov.get("valid"):
        # mechanics-only run: file failures under cpu, not the claimed NPU scope
        mem_write_features["soc"] = "cpu"
    memory_block = mem.context_index(mem_features, kinds=("fact", "failure", "skill")) if mem else ""
    # The note ids actually present in the injected index (the block is capped,
    # so the list has to come from the rendered text, not from mem.notes).
    notes_shown = re.findall(r"\[NOTE (n-\d+)\]", memory_block or "")
    kb_cards = retrieve_cards(args.kb_root, feats, top_k=args.kb_cards, required_form=form) if use_rsi else []
    kb_block = render_candidates(kb_cards)
    kb_auto = None
    if kb_cards and form == "triton_kernel" and not args.no_kb_auto:
        top_card = kb_cards[0]
        body = read_card(args.kb_root, top_card["id"], max_chars=2500)
        if body:
            kb_auto = {"id": top_card["id"], "title": top_card.get("title")}
            kb_block = (kb_block + "\n\n### Auto-loaded top card (best match for a kernel-form task)\n"
                        "```markdown\n" + body + "\n```")
    judge = RunJudge()
    last_pass_used = []  # practices of the latest passing solution (edit deltas)
    strategy_names = ({sid: (st.get("key") or st.get("statement") or sid)
                       for sid, st in store.strategies.items()} if use_rsi else {})
    kb_reads = []
    note_count = 0
    notes_written = []
    attempted_ids = set()

    api_key = llm_mod.resolve_api_key(provider, explicit=args.api_key or "", env_name=api_key_env)
    if provider in ("openai", "anthropic") and not api_key:
        print("ERROR: no API key found. Set one of the *_API_KEY env vars or pass --api-key.")
        return 2

    replayer = None
    if provider == "replay":
        if not args.replay_file:
            print("ERROR: --provider replay needs --replay-file")
            return 2
        with open(args.replay_file, "r", encoding="utf-8") as fh:
            replayer = llm_mod.ReplayModel(json.load(fh).get("responses", []))

    run_name = "%s_%s" % (datetime.now().strftime("%Y%m%d-%H%M%S"), task.name)
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    transcript_jsonl = open(os.path.join(run_dir, "transcript.jsonl"), "a", encoding="utf-8")
    transcript_md = open(os.path.join(run_dir, "transcript.md"), "a", encoding="utf-8")
    attempts_file = open(os.path.join(run_dir, "attempts.jsonl"), "a", encoding="utf-8")

    def log(role: str, content: str, meta: dict = None) -> None:
        record = {"ts": datetime.now().isoformat(timespec="seconds"), "role": role, "content": content}
        if meta:
            record.update(meta)
        transcript_jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
        transcript_jsonl.flush()
        transcript_md.write("\n### %s\n\n%s\n" % (role, content))
        transcript_md.flush()

    sys_prompt = system_prompt(
        device=resolved_device,
        atol=task.tolerance.get("atol", 1e-5),
        rtol=task.tolerance.get("rtol", 1e-5),
        warmup=task.warmup if args.warmup is None else args.warmup,
        rep=task.rep if args.rep is None else args.rep,
        baseline=task.baseline,
    )
    first_prompt = build_task_prompt(task, resolved_device, max_iters, priors=priors,
                                     exemplars=exemplar_block, knowledge=kb_block, form=form_block,
                                     memory=memory_block)
    log("system", sys_prompt)
    log("user", first_prompt)
    messages = [{"role": "user", "content": first_prompt}]

    best = {"status": None, "speedup": 0.0, "path": None}
    current_path = None
    strikes = 0
    passed_count = 0
    nudge_count = 0
    finisher = None
    usage_total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    iteration = 0

    def do_profile(path: str, it: int):
        """Profile the current solution in a subprocess; returns (text, meta)."""
        from harness.profile_runner import profile as run_profile

        res = run_profile(args.task, path, device=args.device, backend=args.profiler,
                          out_dir=os.path.join(run_dir, "profiling"), timeout=args.timeout, iters=3)
        if res.get("status") == "ok":
            text = res["text"]
        else:
            text = "profiling unavailable (%s): %s" % (res.get("status"), res.get("error"))
        log("profiling", text, meta={"iteration": it, "backend": args.profiler, "status": res.get("status")})
        if not args.quiet:
            print("profiling (%s): %s" % (args.profiler, res.get("status")))
        summary = res.get("summary") or {}
        advice = bottlenecks.lookup({"top_ops": summary.get("top_ops") or []})
        if advice:
            text = text + "\n\n" + bottlenecks.render(advice)
        meta = {"backend": args.profiler, "status": res.get("status"),
                "top_ops": summary.get("top_ops") or None, "advice": advice or None,
                "out_dir": res.get("out_dir")}
        return text, meta

    def evaluate(path: str, it: int, declared, expected, parent=None) -> str:
        nonlocal passed_count, last_pass_used
        result = run_evaluation(
            task=args.task, solution=path, device=args.device, timeout=args.timeout,
            warmup=args.warmup, rep=args.rep, trials=args.trials,
            require=args.require or None,
            run_id=run_name, iteration=it, out_dir=run_dir,
            results_file=args.results_file, quiet=True,
        )
        summary = format_summary(result)
        log("harness", summary, meta={"iteration": it, "status": result.get("status")})
        status = result.get("status") or "unknown"
        passed_ok = status in ("pass", "pass_unstable")
        timing = result.get("timing") or {}
        speedup = float(timing.get("speedup") or 0.0)

        resolved = []
        if use_rsi:
            resolved = [r for r in (resolve_declared(d, store) for d in expand_declared(declared, store)) if r]
            if not resolved:
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as fh:
                        source = fh.read()
                except OSError:
                    source = ""
                resolved = attribute_from_source(source, store, feats)
            attempted_ids.update(resolved)

        profile_text, profile_meta = "", None
        if passed_ok:
            passed_count += 1
        # guarantee at least one profile per run: first passing attempt always, then every N-th
        if (passed_ok and args.profiler != "off" and args.profile_every > 0
                and (passed_count == 1 or passed_count % args.profile_every == 0)):
            profile_text, profile_meta = do_profile(path, it)

        measured = speedup if passed_ok else 0.0
        attempt = {
            "iter": it,
            "task": task.name,
            "task_file": os.path.abspath(args.task),
            "solution": os.path.abspath(path),
            "status": status,
            "speedup": speedup,
            "speedup_ci": timing.get("speedup_ci"),
            "n_rounds": timing.get("n_rounds"),
            "stability_delta": timing.get("stability_delta"),
            "epsilon": timing.get("epsilon"),
            "unstable": status == "pass_unstable",
            "holdout": timing.get("holdout"),
            "holdout_ok": (bool((timing.get("holdout") or {}).get("success"))
                           if timing.get("holdout") else None),
            "shape_signature": shape_sig,
            "error": result.get("error"),
            "expected_speedup": expected,
            "parent_iter": parent,
            "roofline": timing.get("roofline"),
            "strategies_declared": list(declared),
            "strategies_used": resolved,
            "exemplars_used": [row["id"] for row in exemplars],
            "uses_triton": bool((result.get("solution_features") or {}).get("uses_triton")),
            "kb_reads": list(dict.fromkeys(kb_reads)),
            "notes_shown": list(notes_shown),
            "notes_written": list(notes_written),
            "calibration_error": (round(abs(expected - measured), 4) if expected is not None else None),
            "profile": profile_meta,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "distilled": False,
        }
        attempts_file.write(json.dumps(attempt, ensure_ascii=False) + "\n")
        attempts_file.flush()
        if mem:
            if passed_ok:
                mem.resolve_failures(mem_write_features, run_name, "eval pass")
            else:
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as fh:
                        failure_source = fh.read()
                except OSError:
                    failure_source = ""
                mem.record_failure_from_result(
                    _memory_pseudo(result), mem_write_features, run_name, task.name,
                    code=failure_source, error=result.get("error") or "")

        uses_kernel = bool((result.get("solution_features") or {}).get("uses_triton"))

        def _beats(candidate_status, candidate_speedup, current: dict) -> bool:
            """Stable passes outrank unstable ones: only stable results can feed
            distillation (P1.5), so the best solution must be the stable one when
            both exist."""
            if current.get("status") is None:
                return True
            if candidate_status == current.get("status"):
                return candidate_speedup >= current.get("speedup", 0.0)
            if candidate_status == "pass" and current.get("status") == "pass_unstable":
                return True
            if candidate_status == "pass_unstable" and current.get("status") == "pass":
                return False
            return candidate_speedup >= current.get("speedup", 0.0)

        if passed_ok and _beats(status, speedup, best):
            best.update(status=status, speedup=speedup, path=path, uses_triton=uses_kernel)
        elif best["status"] is None:
            best.update(status=status, speedup=speedup, path=path, uses_triton=uses_kernel)

        hints = failure_hints(matched, attempted_ids) if (use_rsi and not passed_ok) else ""
        # Edit delta against the latest passing solution: what this attempt introduced.
        delta = [sid for sid in resolved if sid not in last_pass_used]
        judgment = judge.observe(status, speedup=speedup, epsilon=timing.get("epsilon"),
                                 delta=delta, roofline=timing.get("roofline"), names=strategy_names)
        if judgment:
            log("judgment", "\n".join(judgment), meta={"iteration": it})
        if passed_ok:
            last_pass_used = list(resolved)
        return build_feedback(iteration=it, status=status, summary=summary, speedup=speedup,
                              best=best, hints=hints, profiling=profile_text,
                              roofline=roofline_mod.render(timing.get("roofline")),
                              judgment=judgment)

    for iteration in range(1, max_iters + 1):
        try:
            reply = llm_mod.chat(
                messages, system=sys_prompt, provider=provider, model=model, base_url=base_url,
                api_key=api_key, temperature=temperature, max_tokens=args.max_tokens, replay=replayer,
            )
        except llm_mod.LLMError as exc:
            log("system", "LLM error: %s" % exc)
            print("LLM error: %s" % exc)
            break

        text = reply.get("text", "")
        usage = reply.get("usage") or {}
        for key in usage_total:
            usage_total[key] += int(usage.get(key, 0) or 0)
        messages.append({"role": "assistant", "content": text})
        log("assistant", text, meta={"iteration": iteration})

        action, err = parse_action(text)
        if err:
            strikes += 1
            if str(reply.get("finish_reason") or "") == "length":
                message = ("Your reply was CUT OFF by the output token limit (finish_reason=length), so the "
                           "JSON action never closed. Reply again with ONLY the JSON object: keep the "
                           "solution compact, drop long commentary, and write it as one line per statement "
                           "with no extra comments. Nothing outside the JSON object.")
            else:
                message = ("Your reply was not a single JSON action object (%s). "
                           "Reply with exactly one JSON object and nothing else." % err)
            messages.append({"role": "user", "content": message})
            log("user", message)
            if strikes >= 3:
                log("system", "aborting: too many unparsable replies")
                break
            continue
        strikes = 0
        kind = str(action.get("action", "")).lower()

        if kind == "write_solution":
            content = action.get("content")
            declared = action.get("strategies") or []
            if isinstance(declared, str):
                declared = [declared]
            declared = [str(d).strip() for d in declared if str(d).strip()]
            expected = _as_float(action.get("expected_speedup"))
            parent = _as_float(action.get("parent"))
            parent = int(parent) if parent is not None and 0 < parent < iteration else None
            if not isinstance(content, str) or not content.strip():
                message = "write_solution needs a non-empty 'content' string containing the full source."
            else:
                current_path = os.path.join(run_dir, "solution_iter%02d.py" % iteration)
                with open(current_path, "w", encoding="utf-8") as fh:
                    fh.write(content)
                message = evaluate(current_path, iteration, declared, expected, parent=parent)
        elif kind == "run_eval":
            if current_path is None:
                message = "No solution submitted yet. Use write_solution first."
            else:
                message = evaluate(current_path, iteration, [], None)
        elif kind == "recall":
            record_id = str(action.get("id") or "").strip()
            if not record_id:
                message = "recall needs an \"id\" (one of f-/fl-/sk-/s-/ex-/st-)."
            else:
                body = _recall_record(store, mem, record_id, args.knowledge_root)
                if body is None:
                    message = ("No memory record with id %r. Expected a fact (f-), failure (fl-), "
                               "skill (sk-), strategy (s-), exemplar (ex-) or measured edit (st-) id from the index." % record_id)
                else:
                    log("recall", "read %s (%d chars)" % (record_id, len(body)),
                        meta={"iteration": iteration, "id": record_id})
                    message = ("Memory record %s:\n```json\n%s\n```\n"
                               "Apply what fits this task, then reply with exactly one JSON action."
                               % (record_id, body))
        elif kind == "note":
            statement = str(action.get("statement") or "").strip()
            trigger = str(action.get("trigger") or "").strip()
            if not statement or not trigger:
                message = "note needs both \"statement\" and \"trigger\" (when does this note apply?)."
            elif note_count >= 3:
                message = "note rejected: at most 3 notes per run (this is the %dth)." % (note_count + 1)
            elif mem is None:
                message = "note is unavailable: operator memory is disabled (--no-memory)."
            else:
                scope = {"soc": [mem_write_features.get("soc") or hardware],
                         "dtype": list(mem_write_features.get("dtype") or []),
                         "form": list(mem_write_features.get("form") or [])}
                try:
                    row = mem.add_note({
                        "statement": statement,
                        "trigger": trigger,
                        "scope": scope,
                        "run_id": run_name,
                    })
                    note_count += 1
                    notes_written.append(row["id"])
                    log("note", json.dumps(row, ensure_ascii=False),
                        meta={"iteration": iteration, "id": row.get("id")})
                    message = ("NOTE RECORDED %s (candidate). It will be reviewed by the dream pass; "
                               "keep iterating." % row["id"])
                except ValueError as exc:
                    message = "note rejected: %s" % exc
        elif kind == "knowledge":
            card_id = str(action.get("id") or "").strip()
            if not card_id:
                message = ("knowledge needs an \"id\" — use a card path from the CANN knowledge cards "
                           "candidates list.")
            else:
                body = read_card(args.kb_root, card_id)
                if body:
                    if card_id not in kb_reads:
                        kb_reads.append(card_id)
                    log("knowledge", "read %s (%d chars)" % (card_id, len(body)),
                        meta={"iteration": iteration})
                    message = ("Knowledge card %s:\n```markdown\n%s\n```\n"
                               "Apply what fits this task, then reply with exactly one JSON action."
                               % (card_id, body))
                else:
                    message = ("No knowledge card at id %r (use a path from the candidates list)."
                               % card_id)
        elif kind == "profile":
            if args.profiler == "off":
                message = "Profiling is disabled (--profiler off). Use write_solution / run_eval / finish."
            elif current_path is None:
                message = "No solution submitted yet. Use write_solution first."
            else:
                text, _meta = do_profile(current_path, iteration)
                message = "Profiling result:\n```\n%s\n```\nReply with exactly one JSON action." % text
        elif kind == "finish":
            finisher = str(action.get("summary", ""))
            log("user", "finish requested: %s" % finisher)
            if best.get("status") not in ("pass", "pass_unstable") and iteration < max_iters and nudge_count < 2:
                nudge_count += 1
                message = ("No passing solution yet and you still have %d iteration(s) of budget — do not "
                           "stop. Switch implementation form (torch fused ops vs triton kernel), load a "
                           "CANN knowledge card if you have not, and use the profiling feedback. "
                           "Reply with exactly one JSON action." % (max_iters - iteration))
            else:
                break
        else:
            message = "Unknown action %r. Use one of: write_solution | run_eval | finish." % kind

        messages.append({"role": "user", "content": message})
        log("user", message)

        if best["status"] in ("pass", "pass_unstable") and best["speedup"] >= target and not args.keep_going:
            log("system", "target speedup %.2fx reached (best %.3fx) -> stopping" % (target, best["speedup"]))
            break

    # ---------------------------------------------------------------- ablation
    # Attribution is only evidence when removing the practice makes the result
    # significantly worse.  The agent generates one ablated variant per strategy
    # (bounded budget); each variant is measured with the same P1 ABAB pipeline.
    ablation_results = []
    if (use_rsi and not args.no_ablate and args.ablate_budget > 0
            and best.get("status") in ("pass", "pass_unstable") and best.get("path")):
        try:
            with open(os.path.join(run_dir, "attempts.jsonl"), encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
        except (OSError, ValueError):
            rows = []
        best_row = next((row for row in reversed(rows)
                         if os.path.abspath(str(row.get("solution") or ""))
                         == os.path.abspath(best["path"])), None)
        try:
            with open(best["path"], "r", encoding="utf-8", errors="replace") as fh:
                best_source = fh.read()
        except OSError:
            best_source = ""
        strategy_ids = list((best_row or {}).get("strategies_used") or [])
        # Only ablate practices the source actually contains (declared-but-absent
        # practices are already claimed_only in distillation).
        strategy_ids = [
            sid for sid in strategy_ids
            if not (store.strategies.get(sid) or {}).get("detector")
            or detector_match((store.strategies.get(sid) or {}).get("detector"), best_source)
        ][:max(0, int(args.ablate_budget))]
        if strategy_ids:
            for sid in strategy_ids:
                strategy = store.strategies.get(sid) or {"id": sid, "statement": sid}
                prompt = build_ablation_prompt(task, best_source, strategy)
                log("user", prompt, meta={"ablation_of": sid})
                try:
                    reply = llm_mod.chat(
                        [{"role": "user", "content": prompt}], system=sys_prompt,
                        provider=provider, model=model, base_url=base_url, api_key=api_key,
                        temperature=temperature, max_tokens=args.max_tokens, replay=replayer,
                    )
                except llm_mod.LLMError as exc:
                    log("system", "ablation LLM error: %s" % exc, meta={"ablation_of": sid})
                    ablation_results.append({"strategy": sid, "status": "ablation_error",
                                             "error": str(exc)})
                    continue
                text = reply.get("text", "")
                log("assistant", text, meta={"ablation_of": sid})
                action, err = parse_action(text)
                content = action.get("content") if (action and not err) else None
                if not isinstance(content, str) or not content.strip():
                    ablation_results.append({"strategy": sid, "status": "ablation_invalid",
                                             "error": err or "no solution content in the reply"})
                    continue
                path = os.path.join(run_dir, "ablation_%s.py" % str(sid).replace("/", "_"))
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(content)
                result = run_evaluation(
                    task=args.task, solution=path, device=args.device, timeout=args.timeout,
                    warmup=args.warmup, rep=args.rep, trials=args.trials,
                    require=args.require or None, run_id=run_name, iteration=iteration,
                    out_dir=run_dir, results_file=args.results_file, quiet=True,
                )
                log("harness", format_summary(result),
                    meta={"iteration": iteration, "ablation_of": sid})
                timing = result.get("timing") or {}
                ablation_valid, ablation_problem = validate_ablation(
                    store.strategies, sid, strategy_ids, best_source, content)
                if not ablation_valid:
                    log("system", "ablation rejected for %s: %s" % (sid, ablation_problem),
                        meta={"ablation_of": sid})
                attempt = {
                    "iter": "ablation:%s" % sid,
                    "kind": "ablation",
                    "ablation_of": sid,
                    "ablation_valid": ablation_valid,
                    "ablation_problem": ablation_problem,
                    "task": task.name,
                    "task_file": os.path.abspath(args.task),
                    "solution": os.path.abspath(path),
                    "status": result.get("status"),
                    "speedup": float(timing.get("speedup") or 0.0),
                    "speedup_ci": timing.get("speedup_ci"),
                    "n_rounds": timing.get("n_rounds"),
                    "stability_delta": timing.get("stability_delta"),
                    "epsilon": timing.get("epsilon"),
                    "unstable": result.get("status") == "pass_unstable",
                    "error": result.get("error"),
                    "solution_source": content,
                    "strategies_declared": [],
                    "strategies_used": [],
                    "distilled": False,
                }
                attempts_file.write(json.dumps(attempt, ensure_ascii=False) + "\n")
                attempts_file.flush()
                ablation_results.append({
                    "strategy": sid,
                    "status": attempt["status"],
                    "speedup": attempt["speedup"],
                    "speedup_ci": attempt["speedup_ci"],
                    "stability_delta": attempt["stability_delta"],
                    "valid": ablation_valid,
                    "problem": ablation_problem,
                })

    attempts_file.close()

    final_path = None
    if best.get("path"):
        final_path = os.path.join(run_dir, "final_solution.py")
        shutil.copyfile(best["path"], final_path)

    # meta.json is written first so trajectory building / distillation can read it
    meta = {
        "task": task.name,
        "task_file": os.path.abspath(args.task),
        "iterations": iteration,
        "provider": provider,
        "model": model,
        "device": resolved_device,
        "hardware": hardware,
        "features": feats,
        "profiler": args.profiler,
        "profile_every": args.profile_every,
        "rsi": {
            "enabled": use_rsi,
            "knowledge_root": args.knowledge_root if use_rsi else "",
            "priors_matched": [{"id": s["id"], "key": s.get("key"), "score": round(score, 3)}
                               for s, score, _match in matched],
            "attempted": sorted(attempted_ids),
            "exemplars": [row["id"] for row in exemplars],
            "steps_shown": [row.get("id") for row in steps_shown],
            "kb_root": args.kb_root if use_rsi else "",
            "kb_candidates": [card["id"] for card in kb_cards],
            "kb_reads": list(dict.fromkeys(kb_reads)),
            "kb_auto": kb_auto,
            "form": form,
            "strict_provenance": bool(args.strict_provenance),
            "memory": ({
                "facts": len(mem.facts),
                "failures": len(mem.failures),
                "open_failures": sum(1 for f in mem.failures if f.get("status") == "open"),
                "skills": len(mem.skills),
            } if mem else None),
            "nudges": nudge_count,
            "ablations": ablation_results,
            "trajectory_attempts": None,
            "distill": None,
        },
        "best": best,
        "final_solution": final_path,
        "target_speedup": target,
        "finish_summary": finisher,
        "usage": usage_total,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    _write_meta(run_dir, meta)

    if use_rsi:
        traj = build_trajectory(run_dir, hardware=hardware)
        distill_summary = None
        if not args.no_distill:
            report = distill_run(run_dir, store=store, verify=args.verify_distill,
                                 device=args.device, timeout=args.timeout, results_file=args.results_file,
                                 strict_provenance=args.strict_provenance)
            distill_summary = {
                "evidence": len(report["evidence"]),
                "created": len(report["created"]),
                "combos": len(report["combos"]),
                "refined": len(report["refined"]),
                "skipped": len(report["skipped"]),
                "replay_ok": report["replay_ok"],
                "provenance_valid": (report.get("provenance") or {}).get("valid"),
                "steps": report.get("steps"),
            }
            log("system", "strategy pool updated: %s" % json.dumps(distill_summary))
            print("strategy pool updated: evidence=%d created=%d combos=%d refined=%d"
                  % (distill_summary["evidence"], distill_summary["created"],
                     distill_summary["combos"], distill_summary["refined"]))
        meta["rsi"]["trajectory_attempts"] = len(traj.get("attempts", []))
        meta["rsi"]["distill"] = distill_summary
        _write_meta(run_dir, meta)

    transcript_jsonl.close()
    transcript_md.close()

    print("run dir: %s" % run_dir)
    print("iterations used: %d | best: %s at %.3fx" % (iteration, best.get("status"), best.get("speedup", 0.0)))
    if final_path:
        print("final solution: %s" % final_path)
    if finisher:
        print("agent summary: %s" % finisher)
    return 0 if best.get("status") in ("pass", "pass_unstable") else 1


if __name__ == "__main__":
    raise SystemExit(main())