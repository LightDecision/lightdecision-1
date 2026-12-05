# ConvRot quantization benchmarks

Reproduces the VRAM / latency / quality measurements in
[`docs/quantization.md`](../../docs/quantization.md).

Requirements: a CUDA GPU (compute capability ≥ 8.0), the installed runtime
(`pip install -e ".[cuda,serve,quant]"`), and a local checkpoint.

```bash
# 1) bf16 baseline + INT8 (writes results/baseline.json)
python benchmarks/quantization/measure.py \
  --method int8 --model /path/to/lightdecision-1-4b \
  --out results/int8.json

# 2) W4A8, reusing the bf16 baseline
python benchmarks/quantization/measure.py \
  --method w4a8 --model /path/to/lightdecision-1-4b \
  --baseline results/baseline.json --out results/w4a8.json

# 3) Decision-quality parity (24 labeled + 12 ambiguous cases)
python benchmarks/quantization/quality.py \
  --method int8 --model /path/to/lightdecision-1-4b --out results/eval_int8.json
python benchmarks/quantization/quality.py \
  --method w4a8 --model /path/to/lightdecision-1-4b \
  --baseline results/eval_baseline.json --out results/eval_w4a8.json
```

`measure.py` reports per-workload median latency, peak VRAM, top-1 agreement
and per-probability drift vs bf16. `quality.py` reports labeled top-1 accuracy
and agreement/Jensen–Shannon drift against the bf16 baseline.

The committed `results/*.json` are the exact runs summarized in the docs.
Hardware: RTX 5060 Ti 16 GB (sm_120), PyTorch 2.13, Transformers 5.12.1,
`fla-core==0.5.2`, `comfy-kitchen`.

Note: run with `env -u LD_LIBRARY_PATH` if your shell points at a CUDA that
ships a cuDNN different from PyTorch's bundled one.
