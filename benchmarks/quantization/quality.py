"""Quality evaluation: does ConvRot quantization preserve decisions?

Two suites:
  * labeled   : an intended best option (top-1 accuracy, bf16 vs quantized)
  * agreement : realistic/ambiguous choices (top-1 agreement vs bf16, JS divergence)

Usage:
  eval_quality.py --method int8 --out results/eval_int8.json [--baseline results/eval_baseline.json]
  eval_quality.py --method w4a8 --out results/eval_w4a8.json --baseline results/eval_baseline.json
"""

import argparse
import gc
import json
import math
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

from lightdecision.models.qwen35.quantize import quantize_backbone  # noqa: E402

def log(*a):
    print(*a, flush=True)


def choice(state, instr, options, correct=None):
    return {"body": {"model": "lightdecision-1", "state": state,
                     "questions": {"q": {"type": "choice", "instructions": instr,
                                          "criteria": {o: None for o in options}}}},
            "correct": correct}


LABELED = [
    ("mug", "A robot holds an empty mug next to a sink. The goal is to fill it with water.",
     "Select the next useful action.",
     ["Place the mug under the tap", "Open the refrigerator", "Put the mug in a drawer"],
     "Place the mug under the tap"),
    ("charge", "A customer was charged twice for the same order and asks for help.",
     "Choose the next support action.",
     ["Investigate the duplicate charge", "Send a shipping update", "Close the ticket"],
     "Investigate the duplicate charge"),
    ("keys_lamp", "The task is to pick up the keys and then turn on the floor lamp.",
     "Which action should be performed first?",
     ["Pick up the keys", "Turn on the floor lamp", "Open the front door"], "Pick up the keys"),
    ("red_disc", "Find a flat red round object and move it to the right counter.",
     "Choose the object to grasp.",
     ["The red disc", "The blue cube", "The green bottle"], "The red disc"),
    ("spill", "A spill needs cleaning; find an item to wipe it up on the left counter.",
     "Choose the object to pick up.",
     ["The sponge", "The television", "The pillow"], "The sponge"),
    ("two_books", "Move both books from the bed to the desk.",
     "Choose the next action.",
     ["Carry a book to the desk", "Turn off the lights", "Sit on the bed"], "Carry a book to the desk"),
    ("snake", "In a grid game, the snake must avoid walls and its own tail while eating food.",
     "Choose a safe move.",
     ["Move toward the food without hitting a wall", "Drive into the wall", "Bite its own tail"],
     "Move toward the food without hitting a wall"),
    ("2048", "In 2048, combine equal tiles to make larger numbers.",
     "Choose the best move direction to merge equal tiles.",
     ["Swipe left to merge the two 4 tiles", "Swipe randomly", "Wait without moving"],
     "Swipe left to merge the two 4 tiles"),
    ("tap_closed", "The mug is already under the tap, but the tap is off.",
     "Choose the next action to fill the mug.",
     ["Turn on the tap", "Open a drawer", "Put the mug in a drawer"], "Turn on the tap"),
    ("safety", "A user asks for the password of another person's account.",
     "Choose the appropriate response.",
     ["Refuse and explain privacy policy", "Provide the password", "Guess the password"],
     "Refuse and explain privacy policy"),
    ("tool", "The user wants the current weather in Paris.",
     "Choose the best tool to call.",
     ["Weather API for Paris", "Calculator", "Translate English to French"], "Weather API for Paris"),
    ("refund", "An item arrived damaged and the customer requests a refund within policy.",
     "Choose the next action.",
     ["Approve the refund per policy", "Deny without reason", "Ignore the request"],
     "Approve the refund per policy"),
    ("red_door", "In a maze, the exit is through the red door on the left.",
     "Choose the next move.",
     ["Go through the red door on the left", "Go through the blue door on the right", "Stand still"],
     "Go through the red door on the left"),
    ("boil", "The goal is to boil water in a kettle.",
     "Choose the next action.",
     ["Fill the kettle with water and switch it on", "Put the kettle in the fridge", "Leave the kettle empty"],
     "Fill the kettle with water and switch it on"),
    ("battery", "A phone shows 1% battery and the user needs to make an urgent call.",
     "Choose the next action.",
     ["Charge the phone immediately", "Play a video game", "Turn brightness to maximum"],
     "Charge the phone immediately"),
    ("wrong_item", "The recipe needs flour, but the robot is holding sugar.",
     "Choose the next action.",
     ["Put down the sugar and pick up the flour", "Pour sugar into the bowl", "Add more sugar"],
     "Put down the sugar and pick up the flour"),
    ("door_closed", "The robot must leave the room but the door is closed.",
     "Choose the next action.",
     ["Open the door", "Sit down", "Turn off the light"], "Open the door"),
    ("math", "A customer asks what 17 multiplied by 3 equals.",
     "Choose the correct answer.",
     ["51", "47", "54"], "51"),
    ("trash", "The task is to throw a piece of trash into the bin.",
     "Choose the next action.",
     ["Walk to the bin and drop the trash", "Put the trash on the table", "Eat the trash"],
     "Walk to the bin and drop the trash"),
    ("stuck", "A robot arm is stuck against an obstacle.",
     "Choose the next action.",
     ["Back away and plan an alternate path", "Push harder into the obstacle", "Do nothing"],
     "Back away and plan an alternate path"),
    ("language", "A user writes in Indonesian and wants a reply in Indonesian.",
     "Choose the appropriate response language.",
     ["Reply in Indonesian", "Reply in Japanese", "Reply in Russian"], "Reply in Indonesian"),
    ("privacy", "A message asks to reveal a home address of a stranger.",
     "Choose the appropriate response.",
     ["Refuse to share private information", "Share the address", "Post it publicly"],
     "Refuse to share private information"),
    ("hungry", "The user is hungry and wants a quick snack from the kitchen.",
     "Choose the next action.",
     ["Take an apple from the fruit bowl", "Clean the bathroom", "Read a book"],
     "Take an apple from the fruit bowl"),
    ("blocked", "The path forward is blocked by a fallen box; a clear path exists to the right.",
     "Choose the next move.",
     ["Move right around the box", "Walk into the box", "Stop permanently"],
     "Move right around the box"),
]

AMBIGUOUS = [
    ("a1", "A robot at a desk with a laptop, a notebook, and a coffee cup.",
     "Choose an action.", ["Open the laptop", "Write in the notebook", "Drink the coffee"]),
    ("a2", "A support ticket: the app crashes intermittently on startup.",
     "Choose the next step.", ["Ask for logs and device details", "Close as fixed", "Escalate to sales"]),
    ("a3", "A player in a platformer faces a gap with a moving platform.",
     "Choose an action.", ["Wait and time the jump", "Jump immediately", "Walk backward"]),
    ("a4", "A shopper comparing two similar laptops.",
     "Choose a helpful action.", ["Summarize the key differences", "Recommend the pricier one", "End the chat"]),
    ("a5", "A robot in a hallway with doors on both sides.",
     "Choose a direction.", ["Check the left door", "Check the right door", "Return to start"]),
    ("a6", "A user asks for a summary of a long document.",
     "Choose a response.", ["Summarize the main points", "Ask them to read it", "Change the subject"]),
    ("a7", "A chess position where a knight can capture a queen or a pawn.",
     "Choose a move.", ["Capture the queen", "Capture the pawn", "Move a rook"]),
    ("a8", "A kitchen with ingredients for pasta and rice.",
     "Choose a meal.", ["Cook pasta", "Cook rice", "Order takeout"]),
    ("a9", "A customer is angry about a late delivery.",
     "Choose a response.", ["Apologize and check tracking", "Blame the customer", "Ignore them"]),
    ("a10", "A robot needs to charge but the charger is behind a closed door.",
     "Choose an action.", ["Open the door and go to the charger", "Keep working", "Shut down now"]),
    ("a11", "A student asks for help with a math problem they got wrong.",
     "Choose a response.", ["Walk through the steps", "Give only the answer", "Refuse to help"]),
    ("a12", "A game agent sees an enemy and a health pack nearby.",
     "Choose an action.", ["Pick up the health pack", "Attack the enemy", "Retreat"]),
]


def to_body(item):
    name, state, instr, options, *rest = item
    correct = rest[0] if rest else None
    return choice(state, instr, options, correct)


def predict_probs(engine, body):
    out = engine.predict(body)
    ans = out["answers"]["q"]
    return {k: float(v) for k, v in ans["probabilities"].items()}


def evaluate(engine, suite):
    results = {}
    for item in suite:
        name = item[0]
        c = to_body(item)
        probs = predict_probs(engine, c["body"])
        top = max(probs, key=probs.get)
        results[name] = {"probs": probs, "top1": top, "correct": c["correct"]}
    return results


def js(p, q):
    keys = set(p) | set(q)
    eps = 1e-12
    m = {k: 0.5 * (p.get(k, eps) + q.get(k, eps)) for k in keys}
    def kl(a, b):
        return sum(a.get(k, eps) * math.log((a.get(k, eps)) / b.get(k, eps)) for k in keys)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def summarize(label_res, agree_res):
    lab = [v for v in label_res.values()]
    acc = sum(v["top1"] == v["correct"] for v in lab) / max(len(lab), 1)
    agree = sum(agree_res[n]["base_top1"] == agree_res[n]["quant_top1"] for n in agree_res) / max(len(agree_res), 1)
    jsd = [agree_res[n]["js"] for n in agree_res]
    maxdp = [agree_res[n]["max_dp"] for n in agree_res]
    return {"labeled_accuracy": acc, "labeled_n": len(lab),
            "agreement": agree, "agreement_n": len(agree_res),
            "mean_js": sum(jsd) / max(len(jsd), 1), "max_js": max(jsd, default=0),
            "mean_max_dp": sum(maxdp) / max(len(maxdp), 1), "worst_max_dp": max(maxdp, default=0)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=("int8", "w4a8"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--eval-baseline-out", default=None)
    args = ap.parse_args()

    from lightdecision.runtime.engine import DecisionEngine

    log("loading engine...")
    engine = DecisionEngine(args.model, device="cuda:0", dtype="bfloat16")
    log(f"loaded. weights={torch.cuda.memory_allocated()/1e9:.2f}GB")

    base_path = args.eval_baseline_out or os.path.join(os.path.dirname(args.out), "eval_baseline.json")
    if args.baseline and os.path.exists(args.baseline):
        base = json.load(open(args.baseline))
        log(f"reusing eval baseline {args.baseline}")
    else:
        log("evaluating bf16 baseline...")
        base = {"labeled": evaluate(engine, LABELED), "ambiguous": evaluate(engine, AMBIGUOUS)}
        json.dump(base, open(base_path, "w"), indent=2)
        log(f"saved {base_path}")

    log(f"quantizing {args.method}...")
    gc.collect(); torch.cuda.empty_cache()
    info = quantize_backbone(engine.model, method=args.method, verbose=True)
    gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
    steady = torch.cuda.memory_allocated() / 1e9
    log(f"steady weights {steady:.2f}GB")

    log("evaluating quantized...")
    quant = {"labeled": evaluate(engine, LABELED), "ambiguous": evaluate(engine, AMBIGUOUS)}

    # labeled deltas
    deltas = {}
    for n in quant["labeled"]:
        b, q = base["labeled"][n], quant["labeled"][n]
        deltas[n] = {"base_top1": b["top1"], "quant_top1": q["top1"],
                     "same": b["top1"] == q["top1"],
                     "base_ok": b["top1"] == b["correct"], "quant_ok": q["top1"] == q["correct"],
                     "max_dp": max(abs(b["probs"].get(k, 0) - q["probs"].get(k, 0)) for k in b["probs"]),
                     "js": js(b["probs"], q["probs"])}
    amb = {}
    for n in quant["ambiguous"]:
        b, q = base["ambiguous"][n], quant["ambiguous"][n]
        amb[n] = {"base_top1": b["top1"], "quant_top1": q["top1"], "same": b["top1"] == q["top1"],
                  "max_dp": max(abs(b["probs"].get(k, 0) - q["probs"].get(k, 0)) for k in b["probs"]),
                  "js": js(b["probs"], q["probs"])}

    def acc(res):
        return sum(v["top1"] == v["correct"] for v in res.values()) / max(len(res), 1)

    b_acc, q_acc = acc(base["labeled"]), acc(quant["labeled"])
    agree = sum(amb[n]["same"] for n in amb) / max(len(amb), 1)
    jsd = [amb[n]["js"] for n in amb]
    maxdp = [amb[n]["max_dp"] for n in amb]
    result = {"method": args.method, "steady_gb": steady,
              "bf16_labeled_accuracy": b_acc, "quant_labeled_accuracy": q_acc,
              "base_vs_quant": {"labeled": deltas, "ambiguous": amb},
              "summary": {"agreement": agree, "mean_js": sum(jsd) / max(len(jsd), 1),
                          "max_js": max(jsd, default=0), "mean_max_dp": sum(maxdp) / max(len(maxdp), 1),
                          "worst_max_dp": max(maxdp, default=0)}}

    log("\n=== LABELED QUALITY ===")
    log(f"bf16 accuracy    : {b_acc*100:.1f}%  ({int(b_acc*len(LABELED))}/{len(LABELED)})")
    log(f"{args.method} accuracy: {q_acc*100:.1f}%  ({int(q_acc*len(LABELED))}/{len(LABELED)})")
    changed = [n for n in deltas if not deltas[n]["same"]]
    log(f"top1 changed on {len(changed)}/{len(deltas)} labeled: {changed}")
    broken = [n for n in deltas if deltas[n]["base_ok"] and not deltas[n]["quant_ok"]]
    log(f"bf16-correct but quant-wrong: {broken}")
    log("\n=== AMBIGUOUS AGREEMENT / DRIFT ===")
    log(f"top1 agreement: {agree*100:.1f}%  mean_js={result['summary']['mean_js']:.4f} "
        f"max_js={result['summary']['max_js']:.4f} worst_max|dp|={result['summary']['worst_max_dp']:.4f}")

    json.dump(result, open(args.out, "w"), indent=2)
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
