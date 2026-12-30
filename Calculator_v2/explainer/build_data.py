"""
Exports what the explainer page needs:
  data/model_small.js  : weights of checkpoints/calculator.pth (float32, base64)
  data/facts.js        : neuron cards (what each neuron responds to) and saved results
                         (training history, expansion checks, fine-tuning races, 99+1 story)
Run from anywhere:  python explainer/build_data.py
"""
import base64
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "probe"))
from model import load_checkpoint                                       # noqa: E402
from common import probe_set, record, variables, correlations          # noqa: E402

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)


def b64(t):
    return base64.b64encode(np.ascontiguousarray(t.detach().numpy(), dtype="<f4").tobytes()).decode()


def export_model(path, name, big=False):
    if big:
        sys.path.insert(0, os.path.join(ROOT, "bignum"))
        from bigcalc import load as load_big
        m, ck = load_big(path)
        fmt = {"D": m.fmt.D, "nOut": m.fmt.n_out, "signed": True}
        in_dim = m.fmt.in_dim
    else:
        m, ck = load_checkpoint(path)
        fmt = {"D": 3, "nOut": 4, "signed": m.input_dim > 63}
        in_dim = m.input_dim
    sd = m.state_dict()
    obj = {"hidden": list(m.hidden), "input_dim": in_dim, "fmt": fmt,
           "layers": [{"W": b64(sd[f"layers.{i}.weight"]), "b": b64(sd[f"layers.{i}.bias"]),
                       "shape": list(sd[f"layers.{i}.weight"].shape)} for i in range(len(m.hidden))],
           "readout": {"W": b64(sd["readout.weight"]), "b": b64(sd["readout.bias"]),
                       "shape": list(sd["readout.weight"].shape)}}
    with open(os.path.join(OUT, f"model_{name}.js"), "w") as f:
        f.write(f"window.MODELS=window.MODELS||{{}};window.MODELS[{json.dumps(name)}]=" + json.dumps(obj) + ";\n")
    return m


FRIENDLY = {
    "add: carry out of units": "carry from the units column (addition)",
    "add: carry out of tens": "carry from the tens column (addition)",
    "add: carry out of hundreds": "carry into the thousands (addition)",
    "add: chained carry (tens = 9)": "carry passed along a tens column of 9 (addition)",
    "add: chained carry (hundreds = 9)": "carry passed along a hundreds column of 9 (addition)",
    "sub: result negative (a < b)": "answer is negative, a < b (subtraction)",
    "sub: borrow from tens": "borrow from the tens column (subtraction)",
    "sub: borrow from hundreds": "borrow from the hundreds column (subtraction)",
    "sub: chained borrow (tens equal)": "borrow passed along equal tens digits (subtraction)",
    "mul: units x units >= 10": "units digits multiply to 10 or more (multiplication)",
    "mul: product >= 1000": "product is 1000 or more (multiplication)",
    "mul: an operand is 0": "one number is 0 (multiplication)",
}


def neuron_cards(model):
    a, b, o = probe_set()
    from common import DEVICE
    R = record(model.to(DEVICE), a, b, o)
    model.cpu()
    V = variables(a, b, o)
    cards = {}
    for L in ["h1", "h2"]:
        act = R[L]
        fire = act > 0
        rates = {op: fire[o == k].mean(0) for k, op in enumerate("+-*")}
        cors = {vn: np.nan_to_num(correlations(act, V[vn])) for vn in V if vn in FRIENDLY}
        out = []
        for j in range(act.shape[1]):
            top = sorted(((abs(r[j]), vn, float(r[j])) for vn, r in cors.items()), reverse=True)[:3]
            out.append({"rate": {op: round(float(rates[op][j]), 3) for op in "+-*"},
                        "dead": bool(fire[:, j].sum() == 0),
                        "roles": [{"what": FRIENDLY[vn], "r": round(r, 2)} for _, vn, r in top if abs(r) >= 0.3]})
        cards[L] = out
    return cards


def load(p):
    with open(os.path.join(ROOT, p)) as f:
        return json.load(f)


def holdout_grids():
    """Times-table hold-out experiment: for the model trained on 80% of the table,
    which products were seen in training and which does it get right?"""
    from dataset import encode_inputs, encode_targets, compute
    m, _ = load_checkpoint(os.path.join(ROOT, "runs", "v1_mul_holdout", "wd0.1_512.pth"))
    d = np.load(os.path.join(ROOT, "data", "splits_v1_mul_holdout.npz"))
    out = {}
    for k, op in [(2, "*"), (0, "+")]:
        a, b = np.meshgrid(np.arange(100), np.arange(100), indexing="ij"); a, b = a.ravel(), b.ravel()
        o = np.full(len(a), k)
        with torch.no_grad():
            pred = m.predict(torch.from_numpy(encode_inputs(a, b, o))).numpy()
        ok = (pred == encode_targets(compute(a, b, o))).all(1)
        ta, tb = d[f"train_{k}_a"], d[f"train_{k}_b"]
        seen = np.isin(a * 1000 + b, ta * 1000 + tb)
        out[op] = {"seen": "".join("1" if x else "0" for x in seen), "ok": "".join("1" if x else "0" for x in ok),
                   "seen_acc": float(ok[seen].mean()), "unseen_acc": float(ok[~seen].mean()) if (~seen).any() else None,
                   "n_seen": int(seen.sum())}
    return out


def main():
    model = export_model(os.path.join(ROOT, "checkpoints", "calculator.pth"), "small")
    export_model(os.path.join(ROOT, "checkpoints", "calculator_signed.pth"), "signed")
    export_model(os.path.join(ROOT, "checkpoints", "calculator_d4.pth"), "d4", big=True)
    facts = {
        "cards": neuron_cards(model),
        "history": [{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}
                    for r in load("checkpoints/calculator_history.json")],
        "expansion": load("expand/results/expansion_summary.json"),
        "finetune_seeds": load("expand/results/finetune_seeds_summary.json"),
        "race_warm": [{"epoch": r["epoch"], "new": r["new_heldout"],
                       "old": min(r.get("old_val_+", 1), r.get("old_val_-", 1), r.get("old_val_*", 1))}
                      for r in load("expand/results/finetune_history_warm100_seed0.json")["deep_wide_warm"]],
        "race_scratch": [{"epoch": r["epoch"], "new": r["new_heldout"],
                          "old": min(r.get("old_val_+", 1), r.get("old_val_-", 1), r.get("old_val_*", 1))}
                         for r in load("expand/results/finetune_history_scratch130_seed0.json")["deep_wide_scratch"]],
        "p5": load("probe/results/p5_failure.json"),
        "p4": load("probe/results/p4_ablation_patching.json"),
        "signed": load("results/small_warm_summary.json") if os.path.exists(os.path.join(ROOT, "results/small_warm_summary.json")) else None,
        "d4": load("bignum/results/d4_warm_summary.json"),
        "holdout": holdout_grids(),
        "p6": load("probe/results/p6_sign_logic_small_warm.json"),
        "signed_hist": {k: [round(r["val_exact"], 5) for r in load(f"runs/signed/{k}_history.json")] for k in ["small_warm", "small_scratch"]},
        "d4_hist": [round(r["val_exact"], 5) for r in load("bignum/runs/d4_warm_history.json")],
        "longmul": load("longmul/results/long_multiply_verification.json"),
    }
    # drop the long dead-neuron lists from expansion steps (keep counts)
    for k, v in facts["expansion"].items():
        for s in v.get("steps", []):
            s.pop("dead_neurons", None)
    txt = json.dumps(facts, default=lambda x: None if x != x else x)
    with open(os.path.join(OUT, "facts.js"), "w") as f:
        f.write("window.FACTS=" + txt.replace("NaN", "null") + ";\n")
    for fn in os.listdir(OUT):
        print(f"{fn}: {os.path.getsize(os.path.join(OUT, fn)) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
