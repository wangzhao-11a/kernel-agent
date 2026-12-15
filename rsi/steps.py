"""Step-level credit: what did each edit change, measured against its parent?

The strategy pool used to credit a practice with a solution's *absolute*
speedup over the reference, and only an ablation could turn that into a
success.  That is the strictest possible credit rule, and in practice the pool
learned nothing (P5: kb vs no_rsi +0.0055, CI crosses 0; MLA: 0 verified).
Systems that do learn from their own runs (AccelOpt's slow/fast pairs, KOPE's
parent->child ratios) credit the *edit* instead:

    step  = parent attempt -> child attempt
    ratio = child_speedup / parent_speedup

Both speedups are measured against the same reference, so the ratio is a
task-relative effect that stays comparable across tasks (an EMA of raw
speedups is not: 12x on one task and 0.5x on another average to noise).  The
two measurements are not paired, so the interval is taken conservatively,
[child_lo / parent_hi, child_hi / parent_lo].  A step is `effective` only when
that whole interval clears 1 + epsilon, `negative` when it sits below
1 - epsilon, and `neutral` otherwise -- always neutral on an uncalibrated
device, the same rule as `harness.noise.classify`.

The practices credited with a step are its *delta*: practices the child uses
that its parent did not.  A step whose delta is one practice is the closest
thing to a local A/B the loop produces for free; single-change steps from a
measured parent are what promote a practice to `supported`.  Ablation plus
holdout stay the only route to `verified`.

Correctness: a child that fails correctness is a `broke` step for its delta
only.  Practices the parent already used are not blamed for a new bug.

Effective and negative steps (with a bounded diff) are kept in
`<knowledge root>/steps.jsonl`: a memory of measured edits that later runs can
recall, instead of a textbook statement of the practice.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import math
import os
import time

from rsi._io import _FileLock, write_jsonl as _write_jsonl

PASS = ("pass", "pass_unstable")
STEPS_FILE = "steps.jsonl"
MAX_DIFF_LINES = 80
MAX_DIFF_CHARS = 4000
MAX_ROWS = 2000
KEEP_OUTCOMES = ("effective", "negative", "broke")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _is_pass(status) -> bool:
    return status in PASS


def _interval(attempt: dict):
    """(lo, hi) of an attempt's speedup; the point value when no CI exists."""
    ci = attempt.get("speedup_ci")
    try:
        if ci and len(ci) >= 2:
            lo, hi = float(ci[0]), float(ci[1])
            if lo > 0 and hi > 0:
                return min(lo, hi), max(lo, hi)
    except (TypeError, ValueError):
        pass
    try:
        point = float(attempt.get("speedup") or 0.0)
    except (TypeError, ValueError):
        point = 0.0
    return (point, point) if point > 0 else None


def classify_ratio(child: dict, parent: dict, epsilon):
    """(ratio, [lo, hi], outcome) for a passing child against a passing parent."""
    c, p = _interval(child), _interval(parent)
    if not c or not p:
        return None
    try:
        ratio = float(child.get("speedup") or 0.0) / float(parent.get("speedup") or 0.0)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    lo, hi = c[0] / p[1], c[1] / p[0]
    if epsilon is None:
        outcome = "neutral"
    elif lo > 1.0 + float(epsilon):
        outcome = "effective"
    elif hi < 1.0 - float(epsilon):
        outcome = "negative"
    else:
        outcome = "neutral"
    return round(ratio, 4), [round(lo, 4), round(hi, 4)], outcome


REFERENCE_PARENT = {
    "iter": "reference", "status": "pass", "speedup": 1.0, "speedup_ci": [1.0, 1.0],
    "solution_source": "",
}


def _parent_for(attempt: dict, history: list):
    """Explicit `parent_iter` when it names an earlier measured attempt, else the
    most recent passing attempt, else the reference implementation."""
    explicit = attempt.get("parent_iter")
    if explicit is not None:
        for prev in reversed(history):
            if str(prev.get("iter")) == str(explicit) and _is_pass(prev.get("status")):
                return prev
    for prev in reversed(history):
        if _is_pass(prev.get("status")):
            return prev
    return None


def bounded_diff(parent_source: str, child_source: str):
    """Unified diff capped at MAX_DIFF_LINES / MAX_DIFF_CHARS; (text, truncated)."""
    lines = list(difflib.unified_diff(
        (parent_source or "").splitlines(), (child_source or "").splitlines(),
        fromfile="parent", tofile="child", lineterm="", n=2))
    truncated = len(lines) > MAX_DIFF_LINES
    text = "\n".join(lines[:MAX_DIFF_LINES])
    if len(text) > MAX_DIFF_CHARS:
        text, truncated = text[:MAX_DIFF_CHARS], True
    return text, truncated


def extract_steps(attempts: list, epsilon=None, used_fn=None) -> list:
    """Turn a run's attempts into parent->child steps.

    used_fn(attempt) -> list of strategy ids the attempt verifiably uses
    (defaults to the recorded `strategies_used`).  Ablation rows, stage
    failures (build/import/timeout/...) and unchanged re-evaluations are not
    steps.
    """
    used_fn = used_fn or (lambda a: list(a.get("strategies_used") or []))
    history, steps = [], []
    for attempt in attempts:
        if attempt.get("kind") == "ablation":
            continue
        status = attempt.get("status")
        if status not in PASS and status != "fail_correctness":
            history.append(attempt)
            continue
        parent = _parent_for(attempt, history)
        parent_kind = "attempt" if parent is not None else "reference"
        parent = parent if parent is not None else REFERENCE_PARENT
        child_source = attempt.get("solution_source") or ""
        parent_source = parent.get("solution_source") or ""
        if parent_kind == "attempt" and child_source and child_source == parent_source:
            history.append(attempt)  # a re-run of the same code is not an edit
            continue
        child_used = sorted(set(used_fn(attempt)))
        parent_used = sorted(set(used_fn(parent))) if parent_kind == "attempt" else []
        delta = [sid for sid in child_used if sid not in parent_used]
        removed = [sid for sid in parent_used if sid not in child_used]
        eps = attempt.get("epsilon")
        eps = float(eps) if eps is not None else epsilon
        step = {
            "parent_iter": parent.get("iter"),
            "child_iter": attempt.get("iter"),
            "parent_kind": parent_kind,
            "delta": delta,
            "removed": removed,
            "declared": [str(d) for d in (attempt.get("strategies_declared") or [])],
            "single_change": len(delta) == 1,
            "epsilon": eps,
        }
        if _is_pass(status):
            verdict = classify_ratio(attempt, parent, eps)
            if verdict is None:
                history.append(attempt)
                continue
            step["ratio"], step["ratio_ci"], step["outcome"] = verdict
        else:
            step.update({"ratio": None, "ratio_ci": None, "outcome": "broke",
                         "error": str(attempt.get("error") or "")[:300]})
        if parent_kind == "attempt":
            step["diff"], step["diff_truncated"] = bounded_diff(parent_source, child_source)
        else:
            step["diff"], step["diff_truncated"] = "", False
        steps.append(step)
        history.append(attempt)
    return steps


def step_id(run_id: str, step: dict) -> str:
    seed = "%s|%s|%s" % (run_id, step.get("parent_iter"), step.get("child_iter"))
    return "st-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]


# ------------------------------------------------------------------ persistence
def _path(root: str) -> str:
    return os.path.join(root, STEPS_FILE)


def read_steps(root: str) -> list:
    path = _path(root)
    if not os.path.isfile(path):
        return []
    # Windows: a reader can hit the file while a writer's os.replace (or a
    # scanner) holds it and get PermissionError; retry briefly, like the store.
    last = None
    for _attempt in range(40):
        try:
            rows = []
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        continue
            return rows
        except PermissionError as exc:
            last = exc
            time.sleep(0.05)
    raise last


def append_steps(root: str, rows: list) -> int:
    """Add step rows (deduplicated by id) under the knowledge lock; returns # added."""
    rows = [r for r in rows if r.get("outcome") in KEEP_OUTCOMES]
    if not rows:
        return 0
    os.makedirs(root, exist_ok=True)
    with _FileLock(os.path.join(root, ".steps.lock")):
        existing = read_steps(root)
        seen = {r.get("id") for r in existing}
        added = [r for r in rows if r.get("id") not in seen]
        if not added:
            return 0
        merged = (existing + added)[-MAX_ROWS:]
        _write_jsonl(_path(root), merged)
    return len(added)


def find_step(root: str, step_ref: str):
    for row in read_steps(root):
        if row.get("id") == step_ref:
            return row
    return None


# ------------------------------------------------------------------ retrieval
def retrieve_steps(root: str, feats: dict, hardware: str, top_k: int = 3) -> list:
    """Measured edits for this task's scope: best effective ones plus the worst regression.

    Scope is strict on hardware (an edit measured on another device is not
    evidence here) and requires the same task or the same op class.
    """
    op_class = feats.get("op_class") or ""
    task = feats.get("name") or ""
    effective, negative = [], []
    for row in read_steps(root):
        if row.get("parent_kind") != "attempt" or not row.get("diff"):
            continue
        if hardware and row.get("hardware") != hardware:
            continue
        same_task = bool(task) and row.get("task") == task
        if not same_task and not (op_class and row.get("op_class") == op_class):
            continue
        ratio = float(row.get("ratio") or 0.0)
        score = (1.0 if same_task else 0.0) + (0.5 if row.get("single_change") else 0.0)
        if row.get("outcome") == "effective" and ratio > 0:
            effective.append((score + min(1.0, 5.0 * math.log(ratio)), row))
        elif row.get("outcome") == "negative" and ratio > 0:
            negative.append((score + min(1.0, -5.0 * math.log(ratio)), row))
    effective.sort(key=lambda item: -item[0])
    negative.sort(key=lambda item: -item[0])
    picked = [row for _s, row in effective[:max(0, top_k - 1)]]
    if negative:
        picked.append(negative[0][1])
    elif len(effective) >= top_k:
        picked.append(effective[top_k - 1][1])
    return picked


def render_steps_index(rows: list, max_chars: int = 700) -> str:
    if not rows:
        return ""
    lines = ["## Measured edits — index (parent->child A/B on this scope; load the diff with "
             "{\"action\":\"recall\",\"id\":\"st-XXXXXXXX\"})"]
    used = len(lines[0]) + 1
    for row in rows:
        ci = row.get("ratio_ci") or [None, None]
        what = ", ".join(row.get("delta") or []) or ", ".join(row.get("declared") or []) or "unlabelled edit"
        line = "- [%s] task=%s %s %.2fx (CI %s-%s)%s: %s" % (
            row.get("id"), row.get("task"),
            "WIN" if row.get("outcome") == "effective" else "REGRESSION",
            float(row.get("ratio") or 0.0), ci[0], ci[1],
            " single change" if row.get("single_change") else "", what)
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines) if len(lines) > 1 else ""
