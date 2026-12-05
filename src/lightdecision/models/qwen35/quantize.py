"""Comfy-Kitchen ConvRot quantization for the Qwen3.5 backbone.

Two VRAM-first methods, both executed by precompiled comfy-kitchen CUDA
kernels (no Triton/inductor compile at load):

* ``int8`` : W8A8 ConvRot. Offline regular-Hadamard weight rotation + per-row
  INT8 weights; online activation rotation + dynamic row-wise INT8. ~2x smaller
  weights than bf16, INT8 tensor cores.
* ``w4a8`` : W4A8 ConvRot. Grouped INT4 weights with fp8 group scales and a
  Lloyd-Max codebook, INT8 activations. ~3.5x smaller weights.

The original ``nn.Linear`` / ``nn.Embedding`` are replaced in place, so the
bf16 tensors are freed and steady-state VRAM drops to the packed size.

This module imports only ``torch`` at import time. ``comfy_kitchen`` is loaded
lazily so a base (unquantized) install is unaffected.
"""

from __future__ import annotations

import gc
from typing import Any

import torch
from torch import nn

_DTYPE_CODE = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_IMPL_CACHE: dict[tuple[str, str], Any] = {}
_CK = None


def _ck():
    global _CK
    if _CK is None:
        try:
            import comfy_kitchen
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "quantization requires comfy-kitchen; install with `pip install comfy-kitchen`"
            ) from exc
        _CK = comfy_kitchen
    return _CK


def _impl(name: str, backend: str = "cuda") -> Any:
    key = (name, backend)
    fn = _IMPL_CACHE.get(key)
    if fn is None:
        fn = _ck().registry.get_implementation(name, backend=backend)
        _IMPL_CACHE[key] = fn
    return fn


def available() -> bool:
    try:
        _ck()
        return True
    except RuntimeError:
        return False


class Int8ConvRotLinear(nn.Module):
    """W8A8 ConvRot linear (packed int8 weights)."""

    def __init__(self, qweight, qscale, bias, group_size=256, in_features=None, out_features=None):
        super().__init__()
        self.register_buffer("qweight", qweight.contiguous())
        self.register_buffer("qscale", qscale.to(torch.float32).contiguous())
        self.register_buffer("bias", None if bias is None else bias.contiguous())
        self.group_size = group_size
        self.in_features = in_features if in_features is not None else qweight.shape[1]
        self.out_features = out_features if out_features is not None else qweight.shape[0]

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = 256, backend: str = "cuda"):
        qweight, qscale = _impl("quantize_int8_convrot_weight", backend)(
            lin.weight.detach().contiguous(), group_size)
        bias = None if lin.bias is None else lin.bias.detach().clone()
        return cls(qweight, qscale, bias, group_size, lin.in_features, lin.out_features)

    def forward(self, x):
        return _impl("int8_linear")(x, self.qweight, self.qscale, self.bias, x.dtype, True, self.group_size)

    def storage_nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.qweight, self.qscale, self.bias) if t is not None)


class W4A8ConvRotLinear(nn.Module):
    """W4A8 grouped ConvRot linear (packed int4 weights, int8 activations)."""

    def __init__(self, qdata, s_rel, s_channel, codebook, correction, bias,
                 group_size=16, convrot_groupsize=256, in_features=None, out_features=None):
        super().__init__()
        self.register_buffer("qdata", qdata.contiguous())
        self.register_buffer("s_rel", s_rel.contiguous())
        self.register_buffer("s_channel", s_channel.to(torch.float32).contiguous())
        self.register_buffer("codebook", None if codebook is None else codebook.contiguous())
        self.register_buffer("correction", None if correction is None else correction.contiguous())
        self.register_buffer("bias", None if bias is None else bias.contiguous())
        self.group_size = group_size
        self.convrot_groupsize = convrot_groupsize
        self.in_features = in_features if in_features is not None else qdata.shape[1] * 2
        self.out_features = out_features if out_features is not None else qdata.shape[0]

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = 16, convrot_groupsize: int = 256,
                    symmetric: bool = True, codebook: bool = True, backend: str = "cuda"):
        qdata, s_rel, s_channel, correction, cb = _impl("quantize_w4a8_int8_weight", backend)(
            lin.weight.detach().contiguous(), group_size=group_size,
            convrot_groupsize=convrot_groupsize, symmetric=symmetric, codebook=codebook)
        bias = None if lin.bias is None else lin.bias.detach().clone()
        return cls(qdata, s_rel, s_channel, cb, correction, bias,
                   group_size, convrot_groupsize, lin.in_features, lin.out_features)

    def forward(self, x):
        return _impl("w4a8_int8_linear")(
            x, self.qdata, self.s_rel, self.s_channel,
            codebook=self.codebook, correction=self.correction, bias=self.bias,
            group_size=self.group_size, convrot_groupsize=self.convrot_groupsize, out_dtype=x.dtype)

    def storage_nbytes(self):
        return sum(t.numel() * t.element_size() for t in
                   (self.qdata, self.s_rel, self.s_channel, self.codebook, self.correction, self.bias)
                   if t is not None)


class Int8Embedding(nn.Module):
    """Tensorwise INT8 embedding; only the requested rows are dequantized."""

    def __init__(self, qweight, scale, out_dtype, padding_idx=None):
        super().__init__()
        self.register_buffer("weight", qweight.contiguous())
        self.register_buffer("weight_scale", scale.contiguous())
        self.out_dtype_code = _DTYPE_CODE[out_dtype]
        self.padding_idx = padding_idx
        self.num_embeddings, self.embedding_dim = qweight.shape

    @classmethod
    def from_embedding(cls, emb: nn.Embedding, chunk: int = 8192):
        # Chunked tensorwise INT8: bounded temp memory, math identical to
        # (x / (absmax/127)).round().clamp(-128,127).
        weight = emb.weight.detach()
        vocab = weight.shape[0]
        amax = torch.zeros((), device=weight.device, dtype=torch.float32)
        for i in range(0, vocab, chunk):
            amax = torch.maximum(amax, weight[i:i + chunk].float().abs().max())
        scale = (amax / 127.0).clamp_min(1e-12)
        qdata = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
        for i in range(0, vocab, chunk):
            qdata[i:i + chunk] = (weight[i:i + chunk].float() / scale).round_().clamp_(-128, 127).to(torch.int8)
        return cls(qdata, scale, emb.weight.dtype, emb.padding_idx)

    def forward(self, indices):
        _ck()  # ensure the CUDA extension's torch.ops namespace is registered
        out = torch.ops.comfy_kitchen.dequantize_int8_embedding(
            self.weight, self.weight_scale, indices, 0, self.out_dtype_code)
        if self.padding_idx is not None:
            out = out.masked_fill((indices == self.padding_idx).unsqueeze(-1), 0)
        return out

    def storage_nbytes(self):
        return self.weight.numel() + self.weight_scale.numel() * self.weight_scale.element_size()


def _select_targets(named_modules, include_vision, skip_first_last, num_layers):
    skip = {"language_model.embed_tokens"}
    if num_layers and skip_first_last:
        skip.add("language_model.layers.0")
        skip.add(f"language_model.layers.{num_layers - 1}")
    targets = []
    for name, module in named_modules:
        if not isinstance(module, nn.Linear) or name in skip:
            continue
        if not include_vision and name.startswith("visual."):
            continue
        if any(name.startswith(s + ".") for s in skip):
            continue
        targets.append(name)
    return targets


def quantize_backbone(model, method="int8", *, include_vision=True,
                      group_size=256, convrot_groupsize=256, w4_group_size=16,
                      symmetric=True, codebook=True, skip_first_last=False,
                      quantize_embedding=True, backend="cuda", verbose=False):
    """Quantize ``model.adapter.backbone`` in place. Returns a summary dict."""
    if method not in {"int8", "w4a8"}:
        raise ValueError(f"unknown quantization method {method!r}")
    _ck()
    backbone = model.adapter.backbone
    named = list(backbone.named_modules())
    language = getattr(backbone, "language_model", None)
    num_layers = len(language.layers) if language is not None and hasattr(language, "layers") else None
    names = _select_targets(named, include_vision, skip_first_last, num_layers)
    del named  # release old modules so their bf16 weights can be freed
    replaced, before, after = 0, 0, 0
    for name in names:
        parent_name, _, child_name = name.rpartition(".")
        parent = backbone.get_submodule(parent_name) if parent_name else backbone
        lin = getattr(parent, child_name)
        if method == "int8":
            if lin.in_features % group_size != 0:
                continue
            new = Int8ConvRotLinear.from_linear(lin, group_size=group_size, backend=backend)
        else:
            if lin.in_features % convrot_groupsize != 0:
                continue
            new = W4A8ConvRotLinear.from_linear(
                lin, group_size=w4_group_size, convrot_groupsize=convrot_groupsize,
                symmetric=symmetric, codebook=codebook, backend=backend)
        before += lin.weight.numel() * lin.weight.element_size()
        after += new.storage_nbytes()
        setattr(parent, child_name, new)
        replaced += 1

    embed_before = embed_after = 0
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if quantize_embedding and language is not None:
        emb = getattr(language, "embed_tokens", None)
        if isinstance(emb, nn.Embedding):
            embed_before = emb.weight.numel() * emb.weight.element_size()
            new_emb = Int8Embedding.from_embedding(emb)
            embed_after = new_emb.storage_nbytes()
            language.embed_tokens = new_emb

    info = {
        "method": method,
        "linear_layers": replaced,
        "linear_before_bytes": before,
        "linear_after_bytes": after,
        "embedding_before_bytes": embed_before,
        "embedding_after_bytes": embed_after,
        "include_vision": include_vision,
        "w4_group_size": w4_group_size if method == "w4a8" else None,
        "convrot_groupsize": convrot_groupsize,
    }
    if verbose:
        print(f"  quantized {replaced} Linear layers: {before/1e6:.1f}MB -> {after/1e6:.1f}MB "
              f"(x{before/max(after, 1):.2f})", flush=True)
        if embed_before:
            print(f"  embedding: {embed_before/1e6:.1f}MB -> {embed_after/1e6:.1f}MB "
                  f"(x{embed_before/max(embed_after, 1):.2f})", flush=True)
    return info
