"""Robust statistics for benchmark measurements.

Round-level speedups are bootstrapped (percentile method) to a 95% confidence
interval; a single run's speedup is never trusted on its own.
"""
from __future__ import annotations

import math
import random
import statistics


def percentile(values, q: float):
    """Linear-interpolated percentile (numpy-style) without importing numpy."""
    vals = sorted(float(v) for v in values if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    q = max(0.0, min(100.0, float(q)))
    pos = (len(vals) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(vals) - 1)
    frac = pos - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def bootstrap_ci(values, n_boot: int = 4000, alpha: float = 0.05,
                 seed: int = 20261104) -> list:
    """Percentile-bootstrap 95% CI of the median of `values`."""
    vals = [float(v) for v in values if v is not None]
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return [v, v]
    n_boot = max(100, int(n_boot))
    rng = random.Random(int(seed))
    n = len(vals)
    medians = []
    for _ in range(n_boot):
        sample = [vals[rng.randrange(n)] for _ in range(n)]
        medians.append(statistics.median(sample))
    medians.sort()
    lo_index = int((alpha / 2.0) * n_boot)
    hi_index = int((1.0 - alpha / 2.0) * n_boot) - 1
    lo = medians[max(0, min(lo_index, n_boot - 1))]
    hi = medians[max(0, min(hi_index, n_boot - 1))]
    return [float(lo), float(hi)]


# Two-sided 95% Student-t quantiles by degrees of freedom.
_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
         8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
         15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042}


def _t975(df: int) -> float:
    if df in _T975:
        return _T975[df]
    for k in sorted(_T975):
        if k >= df:
            return _T975[k]
    return 1.96


def t_interval_log(values) -> list:
    """95% t-interval of the geometric mean (computed on log values).

    With few rounds the percentile bootstrap of the median collapses to
    [min, max]: for 3 rounds that interval covers the median only ~75% of the
    time, not 95%.  A t-interval on log speedups keeps its nominal coverage for
    small n (it is wider, which is the honest answer).
    """
    vals = [float(v) for v in values if v is not None and float(v) > 0]
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return [v, v]
    logs = [math.log(v) for v in vals]
    mean = statistics.fmean(logs)
    half = _t975(len(logs) - 1) * statistics.stdev(logs) / math.sqrt(len(logs))
    return [float(math.exp(mean - half)), float(math.exp(mean + half))]


SMALL_N = 8


def speedup_ci(values) -> list:
    """95% CI for per-round speedups: t on logs below SMALL_N rounds, bootstrap above."""
    vals = [v for v in values if v is not None]
    if len(vals) < SMALL_N:
        return t_interval_log(vals)
    return bootstrap_ci(vals)
