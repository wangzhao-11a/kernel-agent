"""In-run engineering judgment: when to stop, when to switch mechanism, what to drop.

The loop used to feed back only "passed, speedup X, best Y".  Two failure
patterns from real runs motivate this module:

* MLA (2026-11-06): six consecutive correctness failures while the model kept
  re-applying the same prior (mla_absorption) -- nothing told it the practice
  itself was the problem in this run.
* moe_gating (2026-11-19): eleven iterations at ~0.11x with no signal that the
  mechanism, not its tuning, was the problem.

RunJudge watches the attempts of one run and emits short directives:

* a practice that keeps breaking correctness is named, so the model drops or
  fixes it instead of retrying it unchanged.  A failing edit splits its blame
  over the practices it introduced (1/n each) and a practice is named once its
  share reaches 2: before the first pass, co-introduced practices cannot be told
  apart, so one three-practice failure must not condemn all three;
* a plateau (N passing attempts without beating the best by more than the
  device noise) triggers "switch mechanism", with the roofline fraction when
  one is known;
* a solution within NEAR_ROOFLINE of the achievable floor triggers "finish
  unless you can remove work".
"""
from __future__ import annotations

from collections import defaultdict

PASS = ("pass", "pass_unstable")
NEAR_ROOFLINE = 0.85
PLATEAU_WINDOW = 3


class RunJudge:
    def __init__(self, plateau_window: int = PLATEAU_WINDOW, near_roofline: float = NEAR_ROOFLINE):
        self.window = max(2, int(plateau_window))
        self.near = float(near_roofline)
        self.best = 0.0
        self.since_improve = 0
        self.broke = defaultdict(float)
        self.flagged = set()
        self.near_noted = False
        self.history = []

    def observe(self, status: str, speedup: float = 0.0, epsilon=None, delta=(),
                roofline=None, names=None) -> list:
        """Record one evaluated attempt; return directive lines for the feedback."""
        names = names or {}
        notes = []
        self.history.append({"status": status, "speedup": speedup, "delta": list(delta or [])})
        if status == "fail_correctness":
            delta = list(dict.fromkeys(delta or ()))
            for sid in delta:
                self.broke[sid] += 1.0 / len(delta)
                if self.broke[sid] >= 2.0 - 1e-9 and sid not in self.flagged:
                    self.flagged.add(sid)
                    label = names.get(sid) or sid
                    notes.append("Judgment: [%s] %s keeps breaking correctness in this run (the edits "
                                 "that introduced it failed, blame share %.1f). Drop it, or fix the "
                                 "specific bug you can point to; do not re-apply it unchanged."
                                 % (sid, label, self.broke[sid]))
            return notes
        if status not in PASS:
            return notes
        eps = float(epsilon) if epsilon is not None else 0.0
        speedup = float(speedup or 0.0)
        if self.best <= 0 or speedup > self.best * (1.0 + eps):
            self.best = speedup
            self.since_improve = 0
        else:
            self.since_improve += 1
        fraction = (roofline or {}).get("fraction")
        if fraction is not None and self.near <= float(fraction) <= 1.05 and not self.near_noted:
            self.near_noted = True
            notes.append("Judgment: this solution runs at %.0f%% of the achievable %s roofline. Further "
                         "tuning is unlikely to pay; finish unless you can remove work (fewer bytes or "
                         "flops), not just schedule it better."
                         % (100.0 * float(fraction), (roofline or {}).get("bound") or ""))
        elif self.since_improve and self.since_improve % self.window == 0:
            room = ""
            if fraction is not None and float(fraction) < 0.5:
                room = (" while only %.0f%% of the achievable roofline is used"
                        % (100.0 * float(fraction)))
            notes.append("Judgment: plateau — the last %d passing attempts did not beat the best (%.3fx) "
                         "by more than the measurement noise%s. The current mechanism looks exhausted: "
                         "switch mechanism (an untried prior, a measured edit via recall st-..., a knowledge "
                         "card, or a different implementation form) instead of retuning the same code."
                         % (self.since_improve, self.best, room))
        return notes
