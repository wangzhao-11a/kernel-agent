"""Measure achievable peaks for the roofline line in the agent's feedback.

    python scripts/calibrate_roofline.py --device npu            # print only
    python scripts/calibrate_roofline.py --device npu --write    # update configs/roofline.json

Bandwidth: the best of several large device copies (y.copy_(x) moves 2 x size
bytes).  Throughput: one square GEMM per dtype (2*n^3 flops).  Both are
*achievable* numbers on this device and software stack, which is what a
"how close are we" judgment needs; they are below the datasheet peaks.

The entry is keyed like configs/noise.json (`harness.noise.device_key`), so a
950 box writes its own key instead of overwriting the 910B one.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from harness import benchmark as bench  # noqa: E402
from harness import device as dev  # noqa: E402
from harness import noise as noise_mod  # noqa: E402
from harness import roofline as roof  # noqa: E402


def _env(device: str) -> dict:
    t = dev.torch_module()
    env = {"device": device, "python": platform.python_version(), "platform": platform.platform(),
           "host": platform.node(), "torch": getattr(t, "__version__", None)}
    if device.startswith("npu"):
        env["device_name"] = dev.npu_soc_name()
    return env


def copy_bandwidth(device: str, sizes_mb, rep: int) -> dict:
    t = dev.torch_module()
    best, rows = 0.0, []
    for size_mb in sizes_mb:
        n = int(size_mb * 2 ** 20 // 4)
        x = t.empty(n, dtype=t.float32, device=device).uniform_()
        y = t.empty_like(x)
        timing = bench.benchmark(lambda a, b: b.copy_(a), input_sets=[[x, y]], device=device,
                                 warmup=5, rep=rep, flush_l2=False, perturb=False)
        gbps = 2.0 * x.numel() * x.element_size() / (timing["median_ms"] / 1e3) / 1e9
        rows.append({"size_mb": size_mb, "median_ms": round(timing["median_ms"], 6), "gbps": round(gbps, 2)})
        best = max(best, gbps)
        del x, y
    return {"gbps": round(best, 2), "runs": rows}


def gemm_tflops(device: str, n: int, dtypes, rep: int) -> dict:
    t = dev.torch_module()
    out = {}
    for name in dtypes:
        dtype = getattr(t, name, None)
        if dtype is None:
            continue
        try:
            a = t.randn(n, n, device=device).to(dtype)
            b = t.randn(n, n, device=device).to(dtype)
            timing = bench.benchmark(lambda p, q: p @ q, input_sets=[[a, b]], device=device,
                                     warmup=3, rep=rep, flush_l2=False, perturb=False)
        except Exception as exc:  # dtype unsupported on this backend
            print("  %s: skipped (%s)" % (name, type(exc).__name__))
            continue
        out[name] = round(2.0 * n ** 3 / (timing["median_ms"] / 1e3) / 1e12, 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="calibrate_roofline", description=__doc__.splitlines()[0])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--hardware", default="", help="override the device key label (e.g. ascend-950)")
    ap.add_argument("--sizes-mb", default="64,256,512", help="copy sizes in MiB")
    ap.add_argument("--gemm-n", type=int, default=None, help="GEMM size (default 4096, cpu 1024)")
    ap.add_argument("--dtypes", default="float32,float16,bfloat16")
    ap.add_argument("--rep", type=int, default=20)
    ap.add_argument("--out", default=roof.DEFAULT_PATH)
    ap.add_argument("--write", action="store_true", help="write the entry into --out")
    args = ap.parse_args(argv)

    if dev.torch_module() is None:
        print("ERROR: torch is required")
        return 2
    device = dev.resolve_device(args.device)
    key = noise_mod.device_key(device=device, hardware=args.hardware)
    if not key:
        print("ERROR: cannot map device %r to a device key" % device)
        return 2
    gemm_n = args.gemm_n or (1024 if device == "cpu" else 4096)
    sizes = [float(s) for s in args.sizes_mb.split(",") if s.strip()]
    dtypes = [d.strip() for d in args.dtypes.split(",") if d.strip()]

    print("device=%s key=%s" % (device, key))
    bw = copy_bandwidth(device, sizes, args.rep)
    print("copy bandwidth (best): %.1f GB/s  %s" % (bw["gbps"], bw["runs"]))
    flops = gemm_tflops(device, gemm_n, dtypes, max(5, args.rep // 2))
    print("GEMM n=%d TFLOPS: %s" % (gemm_n, flops))

    entry = {
        "bandwidth_gbps": bw["gbps"],
        "flops_tflops": flops,
        "method": "achievable: best of device copies %s MiB; one %dx%d GEMM per dtype" % (
            ",".join("%g" % s for s in sizes), gemm_n, gemm_n),
        "copy_runs": bw["runs"],
        "measured_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": _env(device),
    }
    if args.write:
        data = roof.load_roofline(args.out)
        data.setdefault("devices", {})[key] = entry
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
        print("wrote %s [%s]" % (os.path.relpath(args.out, ROOT), key))
    else:
        print(json.dumps({key: entry}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
