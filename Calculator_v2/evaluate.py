"""
Evaluate a DigitCalculator checkpoint.

    python evaluate.py                                   # checkpoints/calculator.pth
    python evaluate.py --ckpt runs/other.pth

Reports, per operator:
  * exact accuracy on the held-out test split
  * exact accuracy on EVERY possible problem, separated into problems seen in
    training and problems never seen
  * accuracy of each output position (sign, thousands, hundreds, tens, units)
  * for models with sign inputs (65 inputs): accuracy per sign case
    (a >= 0 / a < 0) x (b >= 0 / b < 0), over all 8,031,603 signed problems
Writes results/<ckpt>_summary.json and results/<ckpt>_errors.csv (every wrong answer).
"""
import argparse
import csv
import json
import os

import numpy as np
import torch

from dataset import (OPS, all_problems, compute, decode_targets, encode_inputs, encode_targets,
                     load_split, problem_key)
from model import load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))
POSITIONS = ["sign", "thousands", "hundreds", "tens", "units"]


@torch.no_grad()
def predict_all(model, a, b, o, batch=65536):
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(a), batch):
        x = torch.from_numpy(encode_inputs(a[i:i + batch], b[i:i + batch], o[i:i + batch], model.signed)).to(device)
        out.append(model.predict(x).cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "calculator.pth"))
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    args = p.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)

    model, ck = load_checkpoint(args.ckpt)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    signed = model.signed
    print(f"Checkpoint {args.ckpt} | hidden {model.hidden} | epoch {ck.get('epoch')} | "
          f"{'signed (negative operands allowed)' if signed else 'unsigned'}")

    ta, tb, to = load_split("train", signed=signed)
    summary = {"checkpoint": args.ckpt, "hidden": list(model.hidden), "signed": signed, "ops": {}}
    errors = []

    # Held-out test split
    sa, sb, so = load_split("test", signed=signed)
    test_ok = (predict_all(model, sa, sb, so) == encode_targets(compute(sa, sb, so))).all(1)

    print(f"\n{'op':>3} | {'test exact':>10} | {'all problems':>12} | {'seen':>8} | {'unseen':>8} | per-position accuracy (all problems)")
    for k, op in enumerate(OPS):
        a, b = all_problems(op, signed)
        o = np.full(len(a), k)
        y = encode_targets(compute(a, b, o))
        pred = predict_all(model, a, b, o)
        pos_ok = pred == y
        ok = pos_ok.all(1)

        seen = np.isin(problem_key(a, b, op, signed), problem_key(ta[to == k], tb[to == k], op, signed))
        r = {
            "test_exact": float(test_ok[so == k].mean()),
            "all_exact": float(ok.mean()),
            "seen_exact": float(ok[seen].mean()),
            "unseen_exact": float(ok[~seen].mean()) if (~seen).any() else None,
            "n_all": int(len(a)), "n_seen": int(seen.sum()), "n_wrong": int((~ok).sum()),
            "position_accuracy": {pn: float(pos_ok[:, i].mean()) for i, pn in enumerate(POSITIONS)},
        }
        if signed:
            r["by_sign_case"] = {f"a{'<' if sa_ else '>='}0, b{'<' if sb_ else '>='}0":
                                 float(ok[((a < 0) == sa_) & ((b < 0) == sb_)].mean())
                                 for sa_ in (False, True) for sb_ in (False, True)}
        summary["ops"][op] = r
        print(f"{op:>3} | {r['test_exact']:>10.4%} | {r['all_exact']:>12.4%} | {r['seen_exact']:>8.3%} | "
              + (f"{r['unseen_exact']:>8.3%}" if r['unseen_exact'] is not None else f"{'n/a':>8}") + " | " + " ".join(f"{pn[:4]} {v:.4f}" for pn, v in r["position_accuracy"].items()))
        if signed:
            print("      by sign case: " + ", ".join(f"{c} {v:.4%}" for c, v in r["by_sign_case"].items()))

        pv = decode_targets(pred)
        tv = compute(a, b, o)
        for i in np.flatnonzero(~ok):
            errors.append((int(a[i]), op, int(b[i]), int(tv[i]), int(pv[i]), bool(seen[i]),
                           "".join("x" if not pos_ok[i, j] else "." for j in range(5))))

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(HERE, "results", f"{name}_errors.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["a", "op", "b", "true", "pred", "seen_in_training", "wrong_positions(sign,th,h,t,u)"])
        w.writerows(errors)
    print(f"\n{len(errors):,} wrong answers written to results/{name}_errors.csv")


if __name__ == "__main__":
    main()
