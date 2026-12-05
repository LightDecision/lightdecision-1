"""Measure VRAM / latency of ConvRot quantization for the LightDecision runtime.

Example:
  python benchmarks/quantization/measure.py --method int8 --model /path/to/lightdecision-1-4b \
      --out benchmarks/quantization/results/int8.json
  python benchmarks/quantization/measure.py --method w4a8 --model /path/to/lightdecision-1-4b \
      --baseline benchmarks/quantization/results/baseline.json \
      --out benchmarks/quantization/results/w4a8.json
"""

import argparse
import gc
import json
import os
import statistics
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from lightdecision.runtime.engine import DecisionEngine  # noqa: E402
from lightdecision.models.qwen35.quantize import quantize_backbone  # noqa: E402


def build_suite(image_path):
    ex = json.load(open("examples/decision.json"))
    ex["model"] = "lightdecision-1"
    opts8 = {f"action_{i}": f"Do task number {i} in the environment" for i in range(8)}
    opts32 = {f"action_{i}": f"Do task number {i}" for i in range(32)}
    long_state = "The robot observes a cluttered room with many objects and needs to decide. " * 110
    opts4 = {"pick": "Pick up the red cup", "open": "Open the top drawer",
             "walk": "Walk toward the door", "wait": "Wait and observe"}
    suite = {
        "ex3": ex,
        "opt8": {"model": "lightdecision-1", "state": "A robot at a kitchen counter.",
                 "questions": {"action": {"type": "choice", "instructions": "Choose.", "criteria": opts8}}},
        "opt32": {"model": "lightdecision-1", "state": "A robot at a kitchen counter.",
                  "questions": {"action": {"type": "choice", "instructions": "Choose.", "criteria": opts32}}},
        "long1200": {"model": "lightdecision-1", "state": long_state,
                     "questions": {"action": {"type": "choice", "instructions": "Choose the next action.",
                                              "criteria": opts4}}},
    }
    if image_path:
        suite["vision"] = {"model": "lightdecision-1", "state": "Inspect the supplied image.",
                           "images": [image_path],
                           "questions": {"obj": {"type": "choice", "instructions": "What is shown?",
                                                 "criteria": {"a person": None, "a car": None, "a dog": None}}}}
    return suite


def flatten(obj, prefix=""):
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten(v, f"{prefix}/{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.update(flatten(v, f"{prefix}[{i}]"))
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
        out[prefix] = float(obj)
    return out


def run_workload(engine, body, iters):
    for _ in range(2):
        out = engine.predict(body)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = engine.predict(body)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts.sort()
    return {"median_ms": statistics.median(ts), "mean_ms": statistics.mean(ts),
            "min_ms": ts[0], "peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            "probabilities": flatten(out["answers"]),
            "usage": dict(out["usage"]), "execution": out["runtime"]["execution"]}


def compare(baseline, current):
    report = {}
    for name in baseline:
        bp, cp = baseline[name]["probabilities"], current[name]["probabilities"]
        keys = sorted(set(bp) & set(cp))
        diffs = [abs(bp[k] - cp[k]) for k in keys]
        groups = {}
        for k in bp:
            groups.setdefault(k.split("/")[0] if "/" in k else k, []).append(k)
        agree = sum(int(max(ks, key=lambda k: bp[k]) == max(ks, key=lambda k: cp[k]))
                    for ks in groups.values() if all(k in cp for k in ks))
        report[name] = {"max_abs_diff": max(diffs) if diffs else 0.0,
                        "mean_abs_diff": statistics.mean(diffs) if diffs else 0.0,
                        "choice_agree": agree, "choice_total": len(groups),
                        "speedup": baseline[name]["median_ms"] / current[name]["median_ms"],
                        "base_ms": baseline[name]["median_ms"], "quant_ms": current[name]["median_ms"]}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("int8", "w4a8"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--image", default=None)
    ap.add_argument("--no-vision-quant", action="store_true")
    ap.add_argument("--no-embedding-quant", action="store_true")
    ap.add_argument("--exec", default="auto")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    suite = build_suite(args.image)
    t0 = time.perf_counter()
    engine = DecisionEngine(args.model, device=args.device, execution_mode=args.exec)
    torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    weights_gb = torch.cuda.memory_allocated() / 1e9
    print(f"loaded {load_s:.1f}s weights={weights_gb:.2f}GB", flush=True)

    if args.baseline and os.path.exists(args.baseline):
        baseline = json.load(open(args.baseline))
    else:
        baseline = {n: run_workload(engine, b, args.iters) for n, b in suite.items()}
        base_path = os.path.join(os.path.dirname(args.out), "baseline.json")
        json.dump(baseline, open(base_path, "w"), indent=2)

    info = quantize_backbone(engine.model, method=args.method,
                             include_vision=not args.no_vision_quant,
                             quantize_embedding=not args.no_embedding_quant, verbose=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    info["steady_weights_gb"] = torch.cuda.memory_allocated() / 1e9
    current = {n: run_workload(engine, b, args.iters) for n, b in suite.items()}
    result = {"method": args.method, "load_s": load_s, "bf16_weights_gb": weights_gb,
              "baseline": baseline, "quant": info, "current": current,
              "parity": compare(baseline, current)}
    json.dump(result, open(args.out, "w"), indent=2)

    print(f"bf16 {weights_gb:.2f}GB -> {args.method} {info['steady_weights_gb']:.2f}GB")
    for n, p in result["parity"].items():
        b, c = baseline[n], current[n]
        print(f"  {n:9s} {p['base_ms']:7.1f} -> {p['quant_ms']:7.1f} ms x{p['speedup']:4.2f} "
              f"peak {b['peak_alloc_gb']:.2f}->{c['peak_alloc_gb']:.2f}GB "
              f"max|dp|={p['max_abs_diff']:.4f} choice {p['choice_agree']}/{p['choice_total']}")


if __name__ == "__main__":
    main()
