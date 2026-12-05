<p align="center">
  <img src="assets/lightdecision-1.svg" width="540" alt="LightDecision-1" />
</p>

<p align="center"><strong>An Open-Vocabulary Probabilistic Multimodal Decision Model</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.37375"><img src="assets/paper.svg" alt="Paper" /></a>
  <a href="https://paperswithcode.co/api/v1/papers/2611.37375/leaderboard-badge-link?eval=51314"><img src="assets/mmdm-results.svg" alt="Papers with Code: MMDM results" /></a>
  <a href="https://lightdecision.github.io/"><img src="assets/project-page.svg" alt="Project Page" /></a>
  <a href="https://huggingface.co/shenjunhao/lightdecision-1-4b"><img src="assets/model-4b.svg" alt="Hugging Face · 4B Weights" /></a>
  <a href="https://huggingface.co/shenjunhao/lightdecision-1-27b"><img src="assets/model-27b.svg" alt="Hugging Face · 27B Weights" /></a>
  <a href="#quick-start"><img src="assets/quick-start.svg" alt="Quick Start" /></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#request-format">Request format</a> ·
  <a href="#runtime-controls">Runtime controls</a>
</p>

---

**LightDecision-1** predicts probabilities over candidate choices supplied with each request. It supports text and image inputs, action selection, binary judgments, and rubric scoring without generating an answer token by token. This repository provides the inference runtime, Python interface, and [HTTP service](#http-service) for both released models.

## ✨ Highlights

<p align="center">
  <img src="assets/highlights.svg" width="100%" alt="Open vocabulary, dynamic candidate sets: describe options in natural language and add candidates within memory limits. Reuse computation for the same state: share cached attention and recurrent states across option branches. Reorder the options, preserve the judgments: shared set blocks keep probabilities aligned with their options. Understand relationships between options: bidirectional attention lets candidates influence one another's relative scores." />
</p>

## 📊 Highlighted Results

<p align="center">
  <img src="assets/figures/benchmarks.png" width="100%" alt="Multimodal decision benchmarks. LightDecision-1 4B and 27B are compared with Jev 1.14, Clef-Omni, Perplexity Decider-V1, Intern-Decision, and GPT-6 Luna Decisions on GameWorld, EmbodiedBench-ALFRED, EmbodiedBench-Habitat, and InfographicVQA." />
</p>

LightDecision-1 is evaluated on games, embodied tasks, and visual question answering, as well as text decisions and tool calling.

## 🧠 Architecture

<p align="center">
  <img src="assets/figures/architecture.png" width="100%" alt="LightDecision-1 architecture. A Qwen3.5 multimodal backbone encodes the state and query once into a shared prefix cache. Each option is decoded as its own branch, two bidirectional set-attention blocks let the options interact, and a compatibility layer with softmax returns a probability for each option." />
</p>

The state, image, and query are encoded once and cached. Each candidate option continues from that shared prefix in parallel. A set-attention head then compares the options jointly and returns one probability per option.

## 🎮 Games & Embodied Task Examples

Games and embodied tasks are driven by the same loop: observe, list candidate actions, and pick one. Each replay below plays automatically in a loop and shows the selected action at the top of the frame. Select a replay to open the full-quality video.

<table>
  <tr>
    <td align="center" valign="top" width="25%"><a href="assets/videos/game-2048.mp4"><img src="assets/videos/anim/game-2048.webp" width="100%" alt="Animated replay: 2048" /></a><br /><b>2048</b><br /><sub>Games · A number-merging puzzle · 0:58</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/game-snake.mp4"><img src="assets/videos/anim/game-snake.webp" width="100%" alt="Animated replay: Snake" /></a><br /><b>Snake</b><br /><sub>Games · The classic Snake game · 0:20</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/game-core-ball.mp4"><img src="assets/videos/anim/game-core-ball.webp" width="100%" alt="Animated replay: Core Ball" /></a><br /><b>Core Ball</b><br /><sub>Games · Timing with a rotating target · 0:19</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/game-gentlemans-adventure.mp4"><img src="assets/videos/anim/game-gentlemans-adventure.webp" width="100%" alt="Animated replay: Another Gentleman's Adventure" /></a><br /><b>Another Gentleman's Adventure</b><br /><sub>Games · Side-scrolling platformer · 0:08</sub></td>
  </tr>
  <tr>
    <td align="center" valign="top" width="25%"><a href="assets/videos/alfred-organize-two-books.mp4"><img src="assets/videos/anim/alfred-organize-two-books.webp" width="100%" alt="Animated replay: Organize two books" /></a><br /><b>Organize two books</b><br /><sub>ALFRED · Move both books from the bed to the desk · 0:22</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/alfred-keys-and-lamp.mp4"><img src="assets/videos/anim/alfred-keys-and-lamp.webp" width="100%" alt="Animated replay: Pick up keys, switch on lamp" /></a><br /><b>Pick up keys, switch on lamp</b><br /><sub>ALFRED · Pick up the keys and turn on the floor lamp · 0:12</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/habitat-find-cleaning-supplies.mp4"><img src="assets/videos/anim/habitat-find-cleaning-supplies.webp" width="100%" alt="Animated replay: Find cleaning supplies" /></a><br /><b>Find cleaning supplies</b><br /><sub>Habitat · Find an item to clean a spill, place it on the left counter · 0:09</sub></td>
    <td align="center" valign="top" width="25%"><a href="assets/videos/habitat-find-red-disc.mp4"><img src="assets/videos/anim/habitat-find-red-disc.webp" width="100%" alt="Animated replay: Find a red disc by appearance" /></a><br /><b>Find a red disc by appearance</b><br /><sub>Habitat · Move a flat red round object to the right counter · 0:25</sub></td>
  </tr>
</table>

<a id="installation"></a>

## 🛠️ Installation

Use Python 3.11 or later and a CUDA-enabled PyTorch installation with BF16 support. Install the appropriate PyTorch build for your CUDA environment first, then:

```bash
git clone https://github.com/LightDecision/lightdecision-1.git
cd lightdecision-1
python -m pip install -e ".[cuda,serve]"
lightdecision doctor
```

The released checkpoints require `bfloat16` backbone loading, FP32 head computation, and `fla-core==0.5.2`. The runtime pins Transformers and Flash Linear Attention to the versions required by its cache and CUDA kernel interfaces; a missing or incompatible kernel installation raises a configuration error. Weight files occupy approximately 9.2 GB for 4B and 52.3 GB for 27B; GPU memory must also accommodate image processing, activations, and caches.

Both checkpoints have been checked with Python 3.12, PyTorch 2.11.0 (CUDA 12.9), Transformers 5.12.1, and `fla-core==0.5.2`, including text decisions, shared image inputs, candidate images, and HTTP requests.

<a id="quick-start"></a>

## 🚀 Quick Start

### Checkpoint loading

`--model /path/to/checkpoint` loads local files. The Python and HTTP interfaces load the complete checkpoint: vision-language backbone, decision head, tokenizer, processor, configuration, and temperature metadata. Configuration is resolved from the checkpoint manifest. Load the entire directory rather than its `backbone/` subdirectory.

```bash
lightdecision validate-artifact shenjunhao/lightdecision-1-4b
lightdecision validate-artifact /path/to/checkpoint --verify-hashes
```

Full hash verification reads all weight files. `--revision <commit>`, `--cache-dir`, and `--local-files-only` are available for loading, serving, and checkpoint validation. An online Hub load resolves one immutable commit before downloading files.

The default device is `cuda:0`. Select another GPU with `--device cuda:1` or `CUDA_VISIBLE_DEVICES`.

### Run a decision

```bash
lightdecision infer \
  --model shenjunhao/lightdecision-1-4b \
  --request examples/decision.json
```

Use `shenjunhao/lightdecision-1-27b` to select the larger model. Hub checkpoints are downloaded automatically.

```python
from lightdecision.runtime.engine import DecisionEngine

engine = DecisionEngine("shenjunhao/lightdecision-1-4b")
result = engine.predict({
    "model": "lightdecision-1",
    "state": "A robot needs to fill an empty mug at a sink.",
    "questions": {
        "action": {
            "type": "choice",
            "instructions": "Choose the next action.",
            "criteria": {
                "Move the mug under the tap": None,
                "Open a drawer": None,
            },
        }
    },
})
print(result["answers"]["action"]["choice"])
print(result["answers"]["action"]["probabilities"])
```

### Batch inference

Use `predict_decisions()` for independent decisions with their own states and candidate sets. It accepts a list of `Decision` records and returns one probability list per decision, preserving decision and option order.

```python
from lightdecision.models.decision.schema import Decision, Option

# Reuse the engine loaded above.
decisions = [
    Decision(
        id="robot",
        state="A robot holds an empty mug next to a sink.",
        question="Choose the next action to fill the mug.",
        options=(Option("tap", "Place the mug under the tap"),
                 Option("drawer", "Open a drawer")),
    ),
    Decision(
        id="support",
        state="A customer was charged twice for one order.",
        question="Choose the next customer-support action.",
        options=(Option("investigate", "Investigate the duplicate charge"),
                 Option("shipping", "Send a shipping update"),
                 Option("close", "Close the ticket")),
    ),
]

probabilities = engine.predict_decisions(decisions)
for decision, scores in zip(decisions, probabilities):
    print(decision.id, dict(zip((option.id for option in decision.options), scores)))
```

Text decisions are collated for batched model execution. Choose batches with similar input lengths and candidate counts to limit padding and memory use; `branch_microbatch_size` bounds the candidate branches processed together. For image decisions, pass an aligned list such as `images=[["scene-a.jpg"], ["scene-b.jpg"]]`. That path processes decisions individually and shares each decision's image prefix across its options.

For the JSON request format, use `engine.predict_batch([request_a, request_b])` or the [HTTP batch endpoint](#batch-requests). A single `predict()` call can also answer multiple `questions` sharing one `state`.

### Image inputs

```bash
lightdecision infer \
  --model shenjunhao/lightdecision-1-4b \
  --request examples/vision.json \
  --image /path/to/image.jpg
```

Repeat `--image` for multiple images. For a shared image prefix in a JSON request, supply an `images` array containing local file paths or image data URLs. Local paths refer to the machine running inference. For HTTP clients, prefer embedded PNG/JPEG bytes through named assets:

```python
import base64
from pathlib import Path

request = {
    "model": "lightdecision-1",
    "assets": {
        "@scene": {
            "type": "image",
            "format": "jpg",
            "data_base64": base64.b64encode(Path("scene.jpg").read_bytes()).decode(),
        }
    },
    "state": {"observation": "@scene", "goal": "Find a clear walking path."},
    "questions": {
        "action": {
            "type": "choice",
            "instructions": "Choose a direction.",
            "criteria": {"Go left": None, "Go right": None, "Stay still": None},
        }
    },
}
```

References may occur in the state, instructions, or candidate descriptions. Repeated references retain their positions. Every declared asset must be used. `data_base64` contains standard padded base64 without a data-URL prefix. Formats are `png`, `jpg`, or `jpeg`.

Multipart HTTP requests put the JSON `request` part first. An asset can use `"part": "image_file"` in place of `data_base64`, followed by a file part named `image_file`. Each file part must be referenced exactly once by an asset.

<a id="request-format"></a>

## 📋 Request format

```json
{
  "model": "lightdecision-1",
  "state": "The situation to assess.",
  "questions": {
    "task_id": {
      "type": "choice",
      "instructions": "Choose the best candidate.",
      "criteria": {"Candidate A": "Description A", "Candidate B": null}
    }
  }
}
```

`state`, `instructions`, and candidate descriptions accept strings or structured JSON. Question IDs identify outputs and do not enter the model's decision text. Multiple questions may share one state. The `model` value must match the alias (`lightdecision-1` by default) or the identifier returned by `/v1/models`.

| Type | Criteria | Output |
| --- | --- | --- |
| `choice` | Map of candidate names to descriptions or `null` | Selected `choice`, per-candidate `probabilities`, and `confidence` |
| `noul` | Optional descriptions under `false` and `true` | `noul`: probability of true |
| `score` | Ordered array of rubric-level descriptions | `score`: expected zero-based level index, `probabilities`, `legend`, and `confidence` |

For example, three score levels produce a score between 0 and 2. `confidence` summarizes the returned distribution; it is not a separate prediction.

<a id="http-service"></a>

## 🌐 HTTP service

```bash
export LIGHTDECISION_API_KEY='your-service-key'
lightdecision serve \
  --model shenjunhao/lightdecision-1-4b \
  --host 127.0.0.1 --port 8080
```

```bash
curl http://127.0.0.1:8080/v1/systemone \
  -H "Authorization: Bearer $LIGHTDECISION_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/decision.json
```

`GET /health` reports readiness; `GET /v1/models` lists the model identifier and service alias. `POST /v1/systemone` returns `model`, `answers`, and `usage`. Answers are keyed by question ID. `usage.output_tokens` is zero because the runtime computes candidate probabilities directly. The Python interface includes execution metadata; HTTP includes it only with `--include-runtime-metrics`.

Set `LIGHTDECISION_API_KEY` to require bearer authentication for `/v1/models`, `/v1/systemone`, and `/v1/systemone/batch`. If it is unset, the service runs without authentication. `/health` remains a readiness endpoint. The default bind address is `127.0.0.1`; choose `--host 0.0.0.0` when deploying behind your network gateway.

Each process loads one model on the selected GPU and serializes inference requests through that instance. Increasing web-worker count duplicates model memory. Use separate ports and `--device` values for multiple model instances.

Invalid model IDs, malformed questions, unused assets, or exceeded token budgets return validation errors.

### Batch requests

`POST /v1/systemone/batch` accepts `{"requests": [request_a, request_b]}`. Each item uses the [request format](#request-format), including its own `model`, `state`, and `questions`. See [examples/batch.json](examples/batch.json) for a complete two-request batch.

```bash
curl http://127.0.0.1:8080/v1/systemone/batch \
  -H "Authorization: Bearer $LIGHTDECISION_API_KEY" \
  -H 'Content-Type: application/json' \
  --data-binary @examples/batch.json
```

The response contains `model`, an ordered `results` array, and aggregate `usage`. Each result contains the usual `model`, `answers`, and `usage`; question IDs are scoped to their request and may repeat across items. `results[0]` corresponds to `requests[0]`.

Pure-text batches use batched model execution across requests. Batches containing images follow the existing image inference path one request at a time, including support for embedded image assets in states, questions, or candidates. Send image data URLs or base64 assets in JSON. The batch endpoint accepts JSON; multipart uploads use `/v1/systemone`.

The HTTP batch limit defaults to **8 requests** and is configurable with `--max-batch-size`. Token limits apply to each item. All items are parsed and checked before model execution; invalid or oversized batches return **422** without partial results. With `--include-runtime-metrics`, batch metadata reports `batched_text` or `sequential_multimodal`. Separate HTTP calls continue to execute serially through each engine instance.

<a id="runtime-controls"></a>

## ⚙️ Runtime controls

- `--branch-microbatch-size`: bounds the number of candidate branches executed together; default 8.
- `--max-batch-size`: maximum independent requests per HTTP batch; default 8 (HTTP service only).
- `--max-request-tokens`: bounds logical request tokens; default 65,536, also subject to the checkpoint's limits.
- `--execution-mode`: `auto`, `shared_prefix`, or `expanded`.
- `--include-runtime-metrics`: adds timing and execution counters to HTTP responses.
- `--quant`: `none`, `int8`, or `w4a8` ConvRot weight quantization to cut VRAM (requires `comfy-kitchen`; see [low-VRAM quantization](#-low-vram-quantization)).
- `--no-quant-vision` / `--no-quant-embedding`: keep the vision tower or token table in bf16 when quantizing.

`auto` selects shared-prefix or expanded execution according to the backend and request. Shared-prefix execution reuses state/question computation and forks request-local caches for candidate continuations. Images referenced only in the prefix share their visual encoding; images in candidate descriptions use complete visual branches with one branch resident at a time.

Candidates are scored as a complete set. Their count is determined by the request and available memory; token limits are checked explicitly and inputs are never silently truncated. Reducing the branch microbatch size lowers branch activation memory while retaining every candidate. Image resolution and the complete option-set interaction also contribute to memory use.

## 🧊 Low-VRAM quantization

Add `--quant` to run the Qwen3.5 backbone with [Comfy-Kitchen](https://github.com/comfyanonymous/ComfyUI)
ConvRot weights (precompiled CUDA kernels, no Triton compile). This trades a
little numerical drift for a large drop in memory:

```bash
lightdecision serve --model /path/to/lightdecision-1-4b --quant w4a8 --port 8091
lightdecision infer --model /path/to/lightdecision-1-4b --request examples/decision.json --quant int8
```

| Config | Steady weights | Peak VRAM | vs bf16 | Decision parity vs bf16 |
| --- | --- | --- | --- | --- |
| bf16 | 9.12 GB | 9.68 GB | 1.00x | — |
| `--quant int8` | 4.59 GB | 5.15 GB | 1.99x | 24/24 top-1, mean JS 5e-5 |
| `--quant w4a8` | 2.88 GB | 3.44 GB | 3.16x | 24/24 top-1, mean JS 1.4e-3 |

![LightDecision ConvRot quantization overview](docs/assets/quantization-overview.png)

For serving, use the published packed checkpoint
[`ruwwww/lightdecision-1-4b-w4a8-convrot`](https://huggingface.co/ruwwww/lightdecision-1-4b-w4a8-convrot)
(≈2.9 GB; loads at **2.88 GB with no bf16 transient** in ~9 s), or export your own:

```bash
lightdecision quantize-artifact --model /path/to/lightdecision-1-4b \
  --output /path/to/lightdecision-1-4b-w4a8 --method w4a8
lightdecision serve --model /path/to/lightdecision-1-4b-w4a8 --port 8091
```

Quantization keeps bf16 activations, the Vision tower (optional), and the FP32
decision head. On a 16 GB RTX 5060 Ti this cuts the 4B server from ~9.2 GB to
~2.9 GB so it can co-reside with other work or serve longer contexts. Full
method, kernel microbenchmarks, latency trade-offs, and the efficiency roadmap
are in [`docs/quantization.md`](docs/quantization.md); reproduction scripts live
in [`benchmarks/quantization/`](benchmarks/quantization).

> VRAM is the first axis. Quantization is memory-first: long, compute-bound
> prompts get faster (up to ~1.45x), while short/vision prompts can be slower
> because each layer adds quantize/GEMM/dequant launches. The next efficiency
> lever is continuous batching (the service currently serializes requests).

## 🧪 Inference tests

```bash
python -m pip install -e ".[serve,test]"
pytest -q
```

The tests exercise request parsing, image assets, probability outputs, checkpoint loading, prefix-cache isolation, and HTTP serving without downloading model weights.

## 📄 License

[MIT](LICENSE). Model weights and runtime dependencies retain their respective licenses.

## 📚 Citation

If you use LightDecision-1 in your work, please cite:

```bibtex
@article{lightdecision1team2026lightdecision1,
  title = {{LightDecision-1}: An Open-Vocabulary Probabilistic Multimodal Decision Model},
  author = {{LightDecision-1 Team} and Shen, Junhao and Gao, Mingqi and Xu, Zishan
            and Du, Enjun and Chen, Zirong and Li, Xinye and Huang, Jinyang
            and Zhang, Zhanqiu and Guo, Yiwen and Cheng, Hong},
  journal = {arXiv preprint arXiv:2611.37375},
  year = {2026}
}
```
