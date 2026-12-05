"""Render the LightDecision ConvRot quantization system diagram (SVG + PNG)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

BG = "#0d1117"
FG = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#1f6feb"
GREEN = "#238636"
PURPLE = "#8957e5"
ORANGE = "#d29922"
PANEL = "#161b22"

fig = plt.figure(figsize=(16, 9), dpi=170)
fig.patch.set_facecolor(BG)


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02",
                                facecolor=color, edgecolor="#30363d", linewidth=2))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
            fontsize=12.5, weight="bold", color=FG)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
            fontsize=9.5, color="#c9d1d9", linespacing=1.15)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", lw=2.2, color=MUTED,
                                shrinkA=2, shrinkB=2))


fig.text(0.035, 0.945, "LightDecision-1 4B — VRAM-first ConvRot quantization",
         fontsize=23, weight="bold", color=FG, ha="left")
fig.text(0.035, 0.905, "Qwen3.5 hybrid decision model · packed INT8 / W4A8 weights · decisions preserved",
         fontsize=12.5, color=MUTED, ha="left")

# ---- decision pipeline ----
ax = fig.add_axes([0.03, 0.56, 0.94, 0.32])
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.set_facecolor(BG)
steps = [
    ("Inputs", "state · query · image", BLUE),
    ("Qwen3.5-4B backbone", "24 gated-delta + 8 full\nattention layers", BLUE),
    ("Shared prefix", "encode state+query\nonce per request", PURPLE),
    ("Option branches", "N candidates, batched\ncontinuations", PURPLE),
    ("Set-attention head", "2 layers · FP32\noptions interact", ORANGE),
    ("Probabilities", "softmax over P(optionᵢ)", GREEN),
]
w, gap, y0, h = 0.145, 0.023, 0.18, 0.64
xs = [0.01 + i * (w + gap) for i in range(len(steps))]
for (title, sub, color), x in zip(steps, xs):
    box(ax, x, y0, w, h, title, sub, color)
for i in range(len(steps) - 1):
    arrow(ax, xs[i] + w + 0.001, y0 + h / 2, xs[i + 1] - 0.001, y0 + h / 2)

# ---- quantization stack ----
ax2 = fig.add_axes([0.03, 0.38, 0.94, 0.15])
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off"); ax2.set_facecolor(BG)
ax2.text(0.0, 0.9, "Quantization stack (Comfy-Kitchen CUDA kernels, no runtime compile)",
         fontsize=12, color=MUTED, weight="bold", ha="left")
qsteps = [
    ("bf16 weights", "9.12 GB", "#30363d"),
    ("ConvRot rotate", "regular Hadamard · G=256", "#1f3b5c"),
    ("pack", "INT8 W8A8 ~1.06 B/param\nor W4A8 ~0.56 B/param", "#1f3b5c"),
    ("INT8 tensor cores", "online activation rotation\n+ fused dequant", "#1f3b5c"),
    ("packed weights", "4.59 GB  |  2.88 GB", GREEN),
]
qw, qgap, qy, qh = 0.185, 0.019, 0.05, 0.62
qxs = [0.01 + i * (qw + qgap) for i in range(len(qsteps))]
for (title, sub, color), x in zip(qsteps, qxs):
    box(ax2, x, qy, qw, qh, title, sub, color)
for i in range(len(qsteps) - 1):
    arrow(ax2, qxs[i] + qw + 0.001, qy + qh / 2, qxs[i + 1] - 0.001, qy + qh / 2)

# ---- VRAM bars ----
axb = fig.add_axes([0.06, 0.09, 0.40, 0.20])
axb.set_facecolor(BG)
labels = ["bf16", "INT8\n(W8A8)", "W4A8\n(INT4 w, INT8 a)"]
vals = [9.12, 4.59, 2.88]
colors = ["#484f58", BLUE, GREEN]
bars = axb.bar(labels, vals, color=colors, width=0.6, edgecolor="#30363d")
for rect, v, tag in zip(bars, vals, ["9.12 GB", "4.59 GB · 2.0x", "2.88 GB · 3.2x"]):
    axb.text(rect.get_x() + rect.get_width() / 2, v + 0.25, tag,
             ha="center", va="bottom", color=FG, fontsize=10.5, weight="bold")
axb.set_ylim(0, 11)
axb.set_ylabel("steady weights (GB)", color=MUTED, fontsize=10)
axb.set_title("VRAM per model", color=FG, fontsize=12.5, weight="bold", loc="left")
axb.tick_params(colors=MUTED, labelsize=10)
for spine in axb.spines.values():
    spine.set_color("#30363d")
axb.grid(axis="y", color="#21262d", linewidth=0.8)
axb.set_axisbelow(True)

# ---- stats panel ----
axs = fig.add_axes([0.53, 0.08, 0.44, 0.23])
axs.set_facecolor(PANEL); axs.set_xticks([]); axs.set_yticks([])
for spine in axs.spines.values():
    spine.set_color("#30363d")
axs.text(0.04, 0.92, "Measured results", fontsize=12.5, weight="bold", color=FG, va="top")
stats = [
    ("Decision parity · INT8 24/24 · mean JS 5e-5", BLUE),
    ("Decision parity · W4A8 24/24 · mean JS 1.4e-3", GREEN),
    ("Packed load: 9 s · 2.88 GB peak (no bf16 transient)", ORANGE),
    ("Long prompts: up to 1.45x faster", PURPLE),
]
yy = 0.74
for line, color in stats:
    axs.text(0.04, yy, line, fontsize=10.3, color=color, va="top", weight="bold")
    yy -= 0.17

fig.text(0.06, 0.022,
         "RTX 5060 Ti 16 GB · sm_120 · PyTorch 2.13   |   "
         "github.com/LightDecision/lightdecision-1 (PR #3)   |   "
         "HF: ruwwww/lightdecision-1-4b-w4a8-convrot",
         fontsize=8.6, color=MUTED, ha="left")

out = Path(__file__).resolve().parent
fig.savefig(out / "quantization-overview.png", facecolor=BG, bbox_inches="tight")
fig.savefig(out / "quantization-overview.svg", facecolor=BG, bbox_inches="tight")
print("wrote", out / "quantization-overview.png", "and .svg")
