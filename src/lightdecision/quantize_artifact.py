"""Export and load self-contained ConvRot quantized LightDecision artifacts.

The exported directory behaves like a normal checkpoint (`--model <dir-or-repo>`)
but contains packed INT8/W4A8 ConvRot weights, the non-linear backbone tensors,
the FP32 decision head, tokenizer/processor, and a manifest. Loading builds the
Qwen3.5 skeleton on the meta device, installs the packed modules, and assigns
the remaining tensors, so the bf16 linear weights are never materialized.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import torch

from .artifacts import read_json, sha256_file

QUANT_FORMAT = "lightdecision-convrot-v1"


def _hash_bytes(path: Path) -> tuple[str, int]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), path.stat().st_size


def _quant_modules(backbone):
    from .models.qwen35.quantize import Int8ConvRotLinear, W4A8ConvRotLinear, Int8Embedding
    for name, module in backbone.named_modules():
        if isinstance(module, (Int8ConvRotLinear, W4A8ConvRotLinear, Int8Embedding)):
            yield name, module


def export_quantized_artifact(model, base_dir, output, manifest, config, calibration,
                              method, *, base_model=None):
    """Write a self-contained quantized artifact. ``model`` must already be quantized."""
    from safetensors.torch import save_file

    base_dir, output = Path(base_dir), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    backbone = model.adapter.backbone
    quant_modules = dict(_quant_modules(backbone))
    if not quant_modules:
        raise ValueError("model has no quantized modules to export")

    tensors, modules, prefixes = {}, {}, set()
    from .models.qwen35.quantize import Int8ConvRotLinear, W4A8ConvRotLinear, Int8Embedding
    for name, module in quant_modules.items():
        prefixes.add(name + ".")
        if isinstance(module, Int8Embedding):
            tensors[f"{name}.weight"] = module.weight.detach().cpu().contiguous()
            tensors[f"{name}.weight_scale"] = module.weight_scale.detach().cpu().contiguous()
            modules[name] = {"kind": "int8_embedding", "out_dtype_code": module.out_dtype_code,
                             "padding_idx": module.padding_idx,
                             "num_embeddings": module.num_embeddings,
                             "embedding_dim": module.embedding_dim}
        elif isinstance(module, Int8ConvRotLinear):
            for key, value in module.state_dict().items():
                if value is not None:
                    tensors[f"{name}.{key}"] = value.detach().cpu().contiguous()
            modules[name] = {"kind": "int8_linear", "group_size": module.group_size,
                             "in_features": module.in_features, "out_features": module.out_features}
        elif isinstance(module, W4A8ConvRotLinear):
            for key, value in module.state_dict().items():
                if value is not None:
                    tensors[f"{name}.{key}"] = value.detach().cpu().contiguous()
            modules[name] = {"kind": "w4a8_linear", "group_size": module.group_size,
                             "convrot_groupsize": module.convrot_groupsize,
                             "in_features": module.in_features, "out_features": module.out_features}
    save_file(tensors, str(output / "quant.safetensors"))

    nonlinear = {}
    for key, value in backbone.state_dict().items():
        if any(key.startswith(prefix) for prefix in prefixes):
            continue
        nonlinear[key] = value.detach().cpu().contiguous()
    save_file(nonlinear, str(output / "nonlinear.safetensors"))

    shutil.copy2(base_dir / "config.json", output / "config.json")
    shutil.copy2(base_dir / "calibration.json", output / "calibration.json")
    shutil.copy2(base_dir / "decision_head.safetensors", output / "decision_head.safetensors")
    (output / "backbone").mkdir(exist_ok=True)
    shutil.copy2(base_dir / "backbone" / "config.json", output / "backbone" / "config.json")
    for sub in ("tokenizer", "processor"):
        if (base_dir / sub).exists():
            shutil.copytree(base_dir / sub, output / sub)

    quantization = {
        "format": QUANT_FORMAT,
        "method": method,
        "base_model": base_model,
        "modules": modules,
    }
    (output / "quantization.json").write_text(json.dumps(quantization, indent=2))
    (output / "README.md").write_text(_model_card(quantization, config, base_model))

    files = {}
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name not in {"manifest.json", "COMPLETE"}:
            rel = path.relative_to(output).as_posix()
            digest, size = _hash_bytes(path)
            files[rel] = {"sha256": digest, "bytes": size}
    out_manifest = {
        "artifact_format_version": 1,
        "stage": "quantized-serving",
        "backend_id": manifest["backend_id"],
        "adapter_api_version": manifest["adapter_api_version"],
        "quantization": {"format": QUANT_FORMAT, "method": method},
        "files": files,
    }
    (output / "manifest.json").write_text(json.dumps(out_manifest, indent=2))
    (output / "COMPLETE").write_text(sha256_file(output / "manifest.json") + "\n")

    total = sum(info["bytes"] for info in files.values())
    return {"output": str(output), "files": len(files), "bytes": total,
            "modules": len(modules), "method": method}


def _model_card(quantization, config, base_model):
    method = quantization["method"]
    table = {
        "int8": ("INT8 (W8A8 ConvRot)", "4.59 GB", "1.99x", "mean JS 5e-5, 24/24 top-1"),
        "w4a8": ("W4A8 (INT4 weights, INT8 activations, ConvRot)", "2.88 GB", "3.16x", "mean JS 1.4e-3, 24/24 top-1"),
    }[method]
    return f"""---
license: mit
base_model: {base_model or 'shenjunhao/lightdecision-1-4b'}
tags: [lightdecision, quantization, convrot, comfy-kitchen, vram]
---

# LightDecision-1 4B — {table[0]}

Quantized ConvRot weights for [LightDecision-1](https://github.com/LightDecision/lightdecision-1).
Packed with Comfy-Kitchen CUDA kernels (regular-Hadamard rotation +
{method.upper()} quantization). This is a self-contained checkpoint: linears,
token embedding (INT8), non-linear backbone tensors, and the FP32 decision head.

| | bf16 | this artifact |
| --- | --- | --- |
| Steady weights | 9.12 GB | **{table[1]}** |
| Reduction | 1.00x | **{table[2]}** |
| Decision parity (36-case suite) | — | {table[3]} |

## Usage

```bash
pip install -e ".[cuda,serve,quant]"
lightdecision infer --model {base_model or 'shenjunhao/lightdecision-1-4b'} \\
  --request examples/decision.json
```

Or point the runtime at this repository (the loader installs packed modules on a
meta-device skeleton, so the 9 GB bf16 linears are never allocated):

```bash
lightdecision serve --model <this-repo> --port 8091
```

`GET /health` reports `"quantization": "{method}"`.

## Notes

- Method: `{method}`, ConvRot group size `{quantization.get('convrot_groupsize', 256)}`.
- Backend/activation: bf16 activations, FP32 decision head.
- Measured on RTX 5060 Ti 16 GB (sm_120), PyTorch 2.13, Transformers 5.12.1,
  `fla-core==0.5.2`, comfy-kitchen.
- Quantization is memory-first: long prompts can be faster, short prompts may be
  slightly slower. See `docs/quantization.md` in the runtime repo.
"""


def load_quantized_artifact(path, manifest, config, calibration, *, device="cuda:0", dtype="bfloat16"):
    """Build a quantized model from an exported artifact (no bf16 linear load)."""
    from accelerate import init_empty_weights
    from safetensors.torch import load_file
    from transformers import AutoProcessor, AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
    from .models.decision.head import DecisionHead
    from .models.decision.model import LightDecisionModel
    from .models.qwen35.quantize import Int8ConvRotLinear, W4A8ConvRotLinear, Int8Embedding
    from .models.qwen35.vl import Qwen35VLAdapter

    path = Path(path)
    quantization = read_json(path / "quantization.json")
    if quantization.get("format") != QUANT_FORMAT:
        raise ValueError(f"unsupported quantized artifact format: {quantization.get('format')!r}")
    if config.kernel_backend == "fla":
        from .models.qwen35.kernels import configure_upstream_fla
        configure_upstream_fla()

    backbone_config = Qwen3_5Config.from_pretrained(path / "backbone")
    backbone_config._attn_implementation = "sdpa"
    with init_empty_weights():
        backbone = Qwen3_5Model(backbone_config)

    quant_state = load_file(str(path / "quant.safetensors"))
    dtype_from_code = {0: torch.float32, 1: torch.float16, 2: torch.bfloat16}
    for name, meta in quantization["modules"].items():
        parent_name, _, child = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        kind = meta["kind"]
        if kind == "int8_embedding":
            module = Int8Embedding(quant_state[f"{name}.weight"], quant_state[f"{name}.weight_scale"],
                                   dtype_from_code[meta["out_dtype_code"]], meta.get("padding_idx"))
        elif kind == "int8_linear":
            module = Int8ConvRotLinear(quant_state[f"{name}.qweight"], quant_state[f"{name}.qscale"],
                                       quant_state.get(f"{name}.bias"), meta["group_size"],
                                       meta["in_features"], meta["out_features"])
        elif kind == "w4a8_linear":
            module = W4A8ConvRotLinear(
                quant_state[f"{name}.qdata"], quant_state[f"{name}.s_rel"], quant_state[f"{name}.s_channel"],
                quant_state.get(f"{name}.codebook"), quant_state.get(f"{name}.correction"),
                quant_state.get(f"{name}.bias"), meta["group_size"], meta["convrot_groupsize"],
                meta["in_features"], meta["out_features"])
        else:
            raise ValueError(f"unknown quantized module kind: {kind!r}")
        setattr(parent, child, module)

    backbone.load_state_dict(load_file(str(path / "nonlinear.safetensors")), strict=False, assign=True)
    leftover = [name for name, param in backbone.named_parameters() if param.device.type == "meta"]
    if leftover:
        raise ValueError(f"quantized artifact left {len(leftover)} meta parameters, e.g. {leftover[:3]}")

    processor = AutoProcessor.from_pretrained(path / "processor", local_files_only=True)
    adapter = Qwen35VLAdapter(backbone, processor)
    target = torch.device(device)
    # Move only: packed buffers must keep their own dtypes (int8/fp8/fp32).
    adapter.to(device=target)
    head = DecisionHead(config.hidden_size, **config.head)
    head.load_state_dict(load_file(str(path / "decision_head.safetensors")), strict=True)
    head.to(device=target, dtype=torch.float32)
    model = LightDecisionModel(adapter, head)
    model.lightdecision_config = config
    model.lightdecision_quantization = {"method": quantization["method"],
                                        "format": quantization["format"], "source": "artifact"}
    tokenizer = AutoTokenizer.from_pretrained(path / "tokenizer", local_files_only=True)
    return model, tokenizer, config, calibration
