"""Roofline headroom: how far is a measured time from what the device can do?

`configs/roofline.json` holds *measured* (achievable) peaks per device key --
copy bandwidth and GEMM throughput timed on the device by
`scripts/calibrate_roofline.py` -- not datasheet numbers.  A device without a
calibration gets no roofline line at all.

A task states its minimum work with an optional module-level function

    def work(*inputs) -> {"bytes": int, "flops": int}

Without it, elementwise and reduction tasks fall back to "read every input once,
write every output once" (marked estimated); every other op class gets no
roofline, because gather/sparse/attention ops do not touch all of their inputs
and a floor that is too high is worse than none.

The floor is max(bytes / bandwidth, flops / throughput).  `fraction` is
floor / measured: 1.0 means the kernel runs at the achievable peak.
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "configs", "roofline.json")
NEAR_ROOFLINE = 0.85
FALLBACK_CLASSES = ("elementwise", "reduction")


def _path(path: str = None) -> str:
    return path or os.environ.get("KERNEL_AGENT_ROOFLINE") or DEFAULT_PATH


def load_roofline(path: str = None) -> dict:
    try:
        with open(_path(path), "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return {"schema_version": 1, "devices": {}}
    if not isinstance(data, dict) or not isinstance(data.get("devices"), dict):
        return {"schema_version": 1, "devices": {}}
    return data


def device_entry(device: str = None, hardware: str = None, path: str = None):
    from harness.noise import device_key

    key = device_key(device, hardware)
    entry = (load_roofline(path).get("devices") or {}).get(key)
    if not isinstance(entry, dict):
        return None
    return dict(entry, device_key=key)


def nbytes(obj) -> int:
    """Total bytes of the tensors/arrays in obj (nested tuples/lists/dicts)."""
    if obj is None:
        return 0
    if isinstance(obj, (list, tuple)):
        return sum(nbytes(x) for x in obj)
    if isinstance(obj, dict):
        return sum(nbytes(x) for x in obj.values())
    numel, element_size = getattr(obj, "numel", None), getattr(obj, "element_size", None)
    if callable(numel) and callable(element_size):
        try:
            return int(numel()) * int(element_size())
        except Exception:
            return 0
    size = getattr(obj, "nbytes", None)
    if isinstance(size, int):
        return size
    return 0


def estimate_work(task, inputs, outputs=None, op_class: str = ""):
    """{"bytes", "flops", "estimated", "source"} or None when no honest floor exists."""
    fn = getattr(getattr(task, "module", None), "work", None)
    if callable(fn):
        try:
            declared = fn(*inputs) or {}
            return {"bytes": int(declared.get("bytes") or 0), "flops": int(declared.get("flops") or 0),
                    "estimated": False, "source": "task.work"}
        except Exception as exc:
            return {"bytes": 0, "flops": 0, "estimated": True,
                    "source": "task.work failed: %s" % type(exc).__name__}
    if op_class in FALLBACK_CLASSES:
        return {"bytes": nbytes(inputs) + nbytes(outputs), "flops": 0, "estimated": True,
                "source": "io-bytes (inputs read once + outputs written once)"}
    return None


def headroom(work, time_ms: float, entry, dtype: str = "float32"):
    """Floor vs measured time, or None when the work or the device peak is unknown."""
    if not work or not entry or not time_ms or time_ms <= 0:
        return None
    floors = {}
    bandwidth = entry.get("bandwidth_gbps")
    if work.get("bytes") and bandwidth:
        floors["memory"] = float(work["bytes"]) / (float(bandwidth) * 1e9) * 1e3
    tflops = (entry.get("flops_tflops") or {}).get(str(dtype).lower())
    if work.get("flops") and tflops:
        floors["compute"] = float(work["flops"]) / (float(tflops) * 1e12) * 1e3
    if not floors:
        return None
    bound = max(floors, key=floors.get)
    floor_ms = floors[bound]
    return {
        "bound": bound,
        "floor_ms": round(floor_ms, 6),
        "time_ms": round(float(time_ms), 6),
        "fraction": round(floor_ms / float(time_ms), 4),
        "headroom": round(float(time_ms) / floor_ms, 3) if floor_ms > 0 else None,
        "bytes": int(work.get("bytes") or 0),
        "flops": int(work.get("flops") or 0),
        "estimated": bool(work.get("estimated")),
        "source": work.get("source"),
        "device_key": entry.get("device_key"),
        "peak": {"bandwidth_gbps": bandwidth, "tflops": tflops, "dtype": dtype},
    }


def render(info) -> str:
    """One feedback line (plus a caveat when the estimate is clearly wrong)."""
    if not info:
        return ""
    peak = info.get("peak") or {}
    if info["bound"] == "memory":
        basis = "%.2f MB at %.0f GB/s measured peak" % (info["bytes"] / 1e6, float(peak.get("bandwidth_gbps") or 0))
    else:
        basis = "%.3g GFLOP at %.1f TFLOPS measured %s peak" % (
            info["flops"] / 1e9, float(peak.get("tflops") or 0), peak.get("dtype"))
    line = ("Roofline: %s-bound floor %.4f ms (%s%s) -> measured %.4f ms = %.0f%% of achievable "
            "(headroom %.2fx)." % (info["bound"], info["floor_ms"], basis,
                                   ", estimated work" if info.get("estimated") else "",
                                   info["time_ms"], 100.0 * info["fraction"], info.get("headroom") or 0.0))
    if info["fraction"] > 1.05:
        line += (" The measured time beats the floor, so the work estimate is too high (the op does not "
                 "touch all of its inputs); ignore this line and give the task a work() function.")
    return line


def measure(task, inputs, time_ms: float, device: str, hardware: str = "", reference_fn=None):
    """Best-effort roofline info for one measured solution; never raises."""
    try:
        entry = device_entry(device=device, hardware=hardware)
        if entry is None:
            return None
        op_class, dtype = "", "float32"
        try:
            from rsi.features import task_features

            feats = task_features(task)
            op_class = feats.get("op_class") or ""
            dtype = (feats.get("dtypes") or ["float32"])[0]
        except Exception:
            pass
        outputs = None
        if not callable(getattr(getattr(task, "module", None), "work", None)) and reference_fn is not None:
            outputs = reference_fn(*inputs)
        work = estimate_work(task, inputs, outputs, op_class=op_class)
        return headroom(work, time_ms, entry, dtype=dtype)
    except Exception:
        return None
