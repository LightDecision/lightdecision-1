# VRAM-First Inference Optimization: ConvRot INT8 / W4A8

This document records the investigation and measured results for running the
LightDecision-1 4B runtime with substantially less GPU memory. It is written to
be reproducible: every number below came from the scripts in
[`benchmarks/quantization/`](../benchmarks/quantization) on the hardware listed
in [Environment](#environment).

**TL;DR**

| Config | Steady weights | Peak VRAM (worst workload) | vs bf16 | Decisions preserved |
| --- | --- | --- | --- | --- |
| bf16 (baseline) | 9.12 GB | 9.68 GB | 1.00x | — |
| `--quant int8` | **4.59 GB** | **5.15 GB** | **1.99x** | 24/24 labeled, 100% agreement, mean JS 5e-5 |
| `--quant w4a8` | **2.88 GB** | **3.44 GB** | **3.16x** | 24/24 labeled, 100% agreement, mean JS 1.4e-3 |

![LightDecision ConvRot quantization overview](assets/quantization-overview.png)

Recommended default: **`--quant w4a8`** when VRAM is the constraint and the
slightly larger numeric drift is acceptable; **`--quant int8`** when numerical
fidelity must be near-lossless. Both keep bf16 activations/outputs and the FP32
decision head, so the published compute contract is unchanged.

Quantization is implemented with the precompiled [Comfy-Kitchen](https://github.com/comfyanonymous/ComfyUI)
ConvRot CUDA kernels (`comfy-kitchen`) and needs no Triton/inductor compilation.

---

## 1. Goal framing

The stated north star was "100x more efficient". For *single-request VRAM* that
is not physically reachable: a 4B-parameter model needs at least ~2 GB even at
4 bits, so the weight floor is ~4.5x below bf16, not 100x. What is reachable,
and what this document delivers first, is:

1. **VRAM reduction** of 2x (INT8) to 3.2x (W4A8) with decisions preserved.
2. A measured basis for the *throughput* path to much larger efficiency gains
   (batching, prefix caching, kernel fusion) — see [Roadmap](#9-roadmap-to-higher-efficiency).

"Efficiency" is therefore split into two independent axes: **memory per model**
(done here) and **decisions per GPU-second** (next).

---

## 2. Environment

| Item | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB, GB206, **sm_120** (Blackwell consumer) |
| SMs | 36 |
| Driver / CUDA | 580.126.09 / CUDA 13.0 |
| PyTorch | 2.13.0+cu130 |
| Transformers | 5.12.1 |
| FLA | `fla-core==0.5.2` (chunked Gated-DeltaNet) |
| Quant kernels | `comfy-kitchen` (precompiled `_C` CUDA extension) |
| CPU / RAM | i7-9700F (8 threads), 15 GB RAM + 37 GB swap |

Two environment gotchas found during setup:

* **cuDNN mismatch.** The login shell sets `LD_LIBRARY_PATH=/usr/local/cuda-13.1/...`
  while PyTorch bundles cuDNN 9.20 and the system has 9.19, raising
  `cuDNN version incompatibility`. Run with `env -u LD_LIBRARY_PATH` (the
  systemd unit does not set it, so the service was unaffected).
* **Cold-start compile.** The first process compiles FLA Triton kernels
  (~20 s on the first inference) and reads 9 GB of weights at ~122 MB/s.
  After `~/.triton` is warm, model load is ~70–100 s. Quantized kernels are
  precompiled, so they add no compile time.

---

## 3. Model and baseline cost

LightDecision-1 4B backbone (Qwen3.5 hybrid):

* 32 decoder layers: **24 gated-delta linear-attention** + **8 full-attention**
  (`full_attention_interval=4`).
* `hidden_size=2560`, `head_dim=256`, 16 attention heads / 4 KV heads,
  MLP intermediate 9216, vocab 248320, RMSNorm, partial RoPE (factor 0.25).
* Vision tower: 24-layer ViT (hidden 1024, patch 16).
* Decision head: 2 pre-norm set-attention blocks, `set_dim=512`, 8 heads,
  FP32 scoring.
* Weights: **9.12 GB** bf16 (346 `nn.Linear` layers = 7.80 GB; token embedding
  1.27 GB; norms/conv/head ≈ 0.05 GB).

Baseline latency and peak VRAM (median of CUDA-synchronized runs, 10 iters,
bf16, `execution_mode=auto`):

| Workload | Prompt shape | Median | Peak VRAM |
| --- | --- | --- | --- |
| `ex3` | short state, 3 options | **58.6 ms** | 9.18 GB |
| `opt8` | short state, 8 options | 91.3 ms | 9.21 GB |
| `opt32` | short state, 32 options | 360.0 ms | 9.21 GB |
| `long1200` | ~1.3k-token state, 4 options | 433.0 ms | 9.68 GB |
| `vision` | one 512px+ image, 3 options | 136.3 ms | 9.28 GB |

The short-prompt cost is dominated by **streaming the 9.12 GB of weights from
HBM** each call. That is exactly why weight quantization is the highest-leverage
VRAM *and* long-sequence lever.

---

## 4. Method: ConvRot weight quantization

[QuaRot/SpinQuant](https://arxiv.org/abs/2404.00456)-style rotation quantizes
weights and activations in a rotated basis so that outliers are spread out and
per-row INT8 is accurate.

For a linear `Y = X Wᵀ`:

1. Build a normalized **regular Hadamard** matrix `H` of size `G` (G a power of
   4: 4/16/64/256). The runtime uses `G=256`.
2. Offline: rotate weights `W_rot = W · (I ⊗ H)ᵀ` and quantize `W_rot` to
   per-row INT8 → `qweight` (int8 `[N,K]`) + `qscale` (fp32 `[N]`).
3. Online: rotate the activation with the same `H`, then dynamically quantize
   to row-wise INT8 and run an INT8 tensor-core GEMM fused with dequant.

The rotation makes per-row scaling sufficient, so weights shrink from 2 B/param
to ~1 B/param (INT8) with tiny scale overhead.

**W4A8** is the same idea one step further: the rotated weights are grouped
(group size 16) and packed to signed INT4 with fp8 group scales and optional
Lloyd-Max codebook; activations stay INT8. This is the layout ComfyUI already
ships for W4A8 ConvRot text encoders, and it works on any CUDA GPU with
compute capability ≥ 8.0 (this GPU is 12.0).

### Dimension compatibility

Every text and vision projection has `in_features ∈ {2560, 4096, 1024, 9216}`,
all divisible by 256, so the natural ConvRot group size covers **all** Linear
layers. The token embedding (248320×2560) is quantized separately with
tensor-wise INT8 and only gathered/dequantized rows are materialized.

### Why these kernels

`comfy-kitchen` ships precompiled CUDA kernels that fuse rotation + quantization
+ INT8 GEMM + dequant, including a GEMV path for `M=1` and CUTLASS INT8 paths
for larger `M`. Microbenchmarks on this GPU (random weights with injected
outliers, median of 40 runs):

| Shape (M,K,N) | bf16 | INT8 ConvRot | W4A8 ConvRot | INT8 err | W4A8 err | INT8 bytes | W4A8 bytes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1, 2560, 9216 | 0.140 ms | **0.089 ms (1.58x)** | 0.123 ms | 1.3% | 6.5% | 23.6 MB | 13.3 MB |
| 16, 2560, 9216 | 0.145 ms | **0.112 ms (1.29x)** | 0.193 ms | 1.2% | 6.6% | 23.6 MB | 13.3 MB |
| 128, 2560, 9216 | 0.157 ms | **0.131 ms (1.20x)** | 0.219 ms | 1.2% | 6.8% | 23.6 MB | 13.3 MB |
| 512, 2560, 9216 | 0.517 ms | **0.234 ms (2.21x)** | 0.474 ms | 1.2% | 6.8% | 23.6 MB | 13.3 MB |
| 128, 9216, 2560 (down_proj) | 0.168 ms | 0.271 ms (0.62x) | 0.303 ms | 1.4% | 6.8% | 23.6 MB | 13.3 MB |

Takeaways:

* INT8 ConvRot is **faster** than bf16 for most shapes, dramatically at large M.
* W4A8 buys **3.55x smaller weights** but is roughly bf16-speed (sometimes
  slower); it is a VRAM trade, not a speed win.
* The wide-`K`, narrow-`N` `down_proj` is the one shape where INT8 is slower;
  it is kept quantized for VRAM but is a candidate for a bf16 exception if
  latency ever matters more than memory.

---

## 5. Integration

### Install

```bash
python -m pip install -e ".[cuda,serve,quant]"
```

### Serve with quantization

```bash
lightdecision serve \
  --model /path/to/lightdecision-1-4b \
  --host 0.0.0.0 --port 8091 \
  --quant w4a8          # or: --quant int8
```

### One-shot inference

```bash
lightdecision infer \
  --model /path/to/lightdecision-1-4b \
  --request examples/decision.json \
  --quant w4a8
```

Flags:

* `--quant {none,int8,w4a8}` — method (default `none` preserves old behavior).
* `--no-quant-vision` — keep the ViT in bf16 (put it back if vision accuracy is
  ever sensitive; costs ~0.15 GB).
* `--no-quant-embedding` — keep the token table in bf16 (costs +0.64 GB).

`GET /health` reports `"quantization": "int8" | "w4a8" | null`.

### Offline packed artifact (recommended for serving)

Rather than quantizing after every load, export a self-contained checkpoint once:

```bash
lightdecision quantize-artifact \
  --model /path/to/lightdecision-1-4b \
  --output /path/to/lightdecision-1-4b-w4a8 \
  --method w4a8 \
  --base-name shenjunhao/lightdecision-1-4b
```

The result (~2.9 GB for W4A8) contains packed linears, the INT8 token embedding,
the non-linear backbone tensors, the FP32 head, tokenizer/processor, and a
manifest. The runtime detects it and builds the Qwen3.5 skeleton on the **meta
device**, installs the packed modules, then assigns the remaining tensors — so
the 9 GB bf16 linears are **never materialized**:

```bash
lightdecision serve --model /path/to/lightdecision-1-4b-w4a8 --port 8091
# or straight from the Hugging Face Hub
lightdecision serve --model <owner>/lightdecision-1-4b-w4a8-convrot --port 8091
```

Measured on this machine: **load 9 s, 2.88 GB peak** (2.95 GB including a short
inference) versus ~100 s and a 9.2 GB transient for online quantization.

A prebuilt W4A8 artifact is published at
[`ruwwww/lightdecision-1-4b-w4a8-convrot`](https://huggingface.co/ruwwww/lightdecision-1-4b-w4a8-convrot)
and was validated end-to-end with `--model ruwwww/lightdecision-1-4b-w4a8-convrot`.

### What is replaced

The loader builds the model, then walks `model.adapter.backbone` and replaces:

* every `nn.Linear` whose `in_features % 256 == 0` with
  `Int8ConvRotLinear` / `W4A8ConvRotLinear`;
* `language_model.embed_tokens` with `Int8Embedding`.

Norms, the depthwise `conv1d`, `A_log`/`dt_bias`, RoPE, the vision patch embed,
and the FP32 decision head stay in their original precision. The original bf16
tensors are dropped, so steady VRAM falls to the packed size.

**Load-time peak caveat.** Online quantization (`--quant`) loads bf16 onto the
GPU first (≈9.1 GB transient) and then packs it down. Steady-state and
inference peaks are the numbers in the table above. If you need a low load
peak, export the self-contained packed artifact once (previous subsection):
it loads at **2.88 GB with no bf16 transient** in ~9 s.

---

## 6. Results

All runs: `execution_mode=auto`, `branch_microbatch_size=8`, same request suite,
CUDA-synchronized median of 10 iterations after 2 warmups.

### 6.1 VRAM

| Workload | bf16 peak | INT8 peak | W4A8 peak |
| --- | --- | --- | --- |
| `ex3` | 9.18 GB | 4.65 GB | **2.95 GB** |
| `opt8` | 9.21 GB | 4.68 GB | **2.97 GB** |
| `opt32` | 9.21 GB | 4.68 GB | **2.97 GB** |
| `long1200` | 9.68 GB | 5.15 GB | **3.44 GB** |
| `vision` | 9.28 GB | 4.76 GB | **3.06 GB** |

Steady weights exclude activations: bf16 9.12 GB → INT8 **4.59 GB** (1.99x) →
W4A8 **2.88 GB** (3.16x). The remaining W4A8 budget is ~0.64 GB embedding +
~2.2 GB packed linears + head/norms.

### 6.2 Latency

| Workload | bf16 | INT8 | W4A8 | INT8 x | W4A8 x |
| --- | --- | --- | --- | --- | --- |
| `ex3` | 58.6 ms | 79.6 ms | 78.6 ms | 0.74x | 0.75x |
| `opt8` | 91.3 ms | 75.8 ms | 78.5 ms | 1.20x | 1.16x |
| `opt32` | 360.0 ms | 298.9 ms | 307.2 ms | 1.20x | 1.17x |
| `long1200` | 433.0 ms | 298.9 ms | 314.5 ms | **1.45x** | 1.38x |
| `vision` | 136.3 ms | 183.2 ms | 183.8 ms | 0.74x | 0.74x |

Interpretation: quantization is a **memory** optimization. Long, compute-bound
prompts get faster (1.4–1.5x); short prompts and the vision tower get slower
because each layer now launches rotate-quantize + INT8 GEMM + dequant kernels
instead of one cuBLAS call, and the work is launch/overhead-bound at small M.
If short-prompt latency matters, keep serving bf16 there or batch requests.

### 6.3 Decision quality

A suite of 24 decisions with an intended best option plus 12 realistic/ambiguous
decisions was run on bf16 and quantized weights (`benchmarks/quantization/quality.py`).

| Metric | INT8 | W4A8 |
| --- | --- | --- |
| Labeled top-1 accuracy | 24/24 | 24/24 |
| Labeled top-1 changed vs bf16 | 0/24 | 0/24 |
| Ambiguous top-1 agreement | 100% | 100% |
| Mean Jensen–Shannon divergence | **5e-5** | 1.4e-3 |
| Max JS divergence | 3e-4 | 7.7e-3 |
| Worst single-probability delta | 0.024 | **0.069** |
| Worst-case latency sweep choice flip | none | 1 near-tie in a separate 5-workload latency sweep |

W4A8 is behaviorally faithful on this suite but has ~30x more numeric drift than
INT8. The one observed flip (a ~1.3k-token prompt in the latency sweep) was a
near-tie; on the dedicated 36-case quality suite no top-1 changed. For
safety-critical or near-tie-sensitive routing, prefer `int8`; for maximum VRAM
savings, `w4a8` is the better default.

---

## 7. Research survey (options considered)

| Approach | Weight size | Status here | Why |
| --- | --- | --- | --- |
| **ConvRot INT8 (W8A8)** | ~1.06 B/param | **implemented** | Precompiled, sm_120-ready, near-lossless, sometimes faster. |
| **ConvRot W4A8 (INT4 w, INT8 a)** | ~0.56 B/param | **implemented** | Same stack ComfyUI uses for text encoders; 3.55x smaller linears. |
| ConvRot W4A4 (INT4 w+a) | ~0.56 B/param | available | Same weight bytes as W4A8, more activation error; no VRAM benefit over W4A8. |
| NVFP4 / MXFP8 / SVDQuant / AWQ | ~0.5 B/param | available in kit | Fine on Blackwell but more calibration/complexity and no better VRAM than W4A8 for this model. |
| `torchao` int4/int8/fp8 | ~0.5–1 B/param | not used | Generic kernels; Comfy-Kitchen ConvRot is already tuned for this GPU and handles rotation internally. |
| GGUF / llama.cpp Q4_K_M | ~0.6 B/param | not used | Excellent memory/speed but returns tokens, not the hidden states the decision head needs; requires exporting hidden-state support. |
| FP8 weights | ~1 B/param | not used | Same size as INT8 but lower accuracy for this workload and no clear speed edge. |
| vLLM / SGLang | — | not used | Would require hidden-state extraction, hybrid linear-attention support, and a custom head; large rewrite for uncertain gain on one 16 GB GPU. |

Kernel/runtime opportunities found but **not** required for the VRAM win:

* `models/qwen35/kernels.py` currently sets `FusedRMSNormGated = None`, i.e. it
  deliberately disables the fused RMSNorm+gate. Re-enabling it should cut a
  memory round-trip per linear-attention layer.
* `causal_conv1d` and `flash_attn` are not installed; the depthwise conv and
  attention fall back to PyTorch. Installing them may speed long prompts.
* The service holds a single `Lock` and runs one uvicorn worker, so concurrent
  requests are serialized. Adding continuous batching is the largest
  throughput lever (see below).

---

## 8. Reproduce

```bash
cd lightdecision
python -m pip install -e ".[cuda,serve,quant,test]"

# Latency + VRAM, INT8, then W4A8 (reuses the bf16 baseline)
python benchmarks/quantization/measure.py --method int8 --model /path/to/lightdecision-1-4b \
    --out benchmarks/quantization/results/int8.json
python benchmarks/quantization/measure.py --method w4a8 --model /path/to/lightdecision-1-4b \
    --baseline benchmarks/quantization/results/baseline.json \
    --out benchmarks/quantization/results/w4a8.json

# Decision-quality parity
python benchmarks/quantization/quality.py --method int8 --model /path/to/lightdecision-1-4b \
    --out benchmarks/quantization/results/eval_int8.json
python benchmarks/quantization/quality.py --method w4a8 --model /path/to/lightdecision-1-4b \
    --baseline benchmarks/quantization/results/eval_baseline.json \
    --out benchmarks/quantization/results/eval_w4a8.json
```

The committed `results/*.json` are the exact runs summarized above.

---

## 9. Roadmap to higher efficiency

VRAM is now ~3x lower. The remaining large efficiency gains are throughput, not
memory, and are ordered by expected leverage:

1. **Continuous / cross-request batching.** The engine serializes on a lock.
   Batching N independent decisions amortizes the single weight stream and can
   raise decisions/GPU-second roughly linearly until compute-bound. This is the
   credible path to 10–50x system efficiency, and it composes with quantization.
2. **Cross-request prefix cache.** The runtime explicitly drops all caches per
   request (`"no cache survives a request"`). Agent/game loops reuse long
   states and instructions; caching the encoded prefix would remove most prefill
   work for repeated contexts.
3. ~~**Offline packed checkpoint.**~~ **Done.** `lightdecision quantize-artifact`
   writes a self-contained ~2.9 GB checkpoint; the meta-device loader installs
   packed modules without materializing bf16 linears (9 s load, 2.88 GB peak).
4. **Selective precision.** Keep `down_proj` (and optionally the vision tower)
   bf16 if its latency/accuracy matters; keep everything else packed.
5. **Kernel fusion.** Re-enable `FusedRMSNormGated`, add `causal_conv1d`, and
   consider a fused SwiGLU quantizer so the MLP's `act(gate(x)) * up(x)` never
   round-trips through HBM in bf16.
6. **Long-context KV/recurrent cache quantization** for the 8 full-attention
   layers and the Gated-DeltaNet state, if very long prompts become common.

---

## 10. Limitations

* Results are one GPU (RTX 5060 Ti, sm_120) and one model (4B). The 27B
  checkpoint was not run (it needs ~52 GB bf16; W4A8 would bring it to ~16 GB but
  still needs a larger card or CPU/disk offload).
* The quality suite is intentionally small and synthetic. Calibrate on your own
  task distribution before switching a production router to W4A8.
* W4A8 speed is bf16-class, not faster; it is chosen for VRAM.
* Online quantization has a ~9.1 GB load-time GPU transient; see item 3 above.
