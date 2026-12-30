"""
Interactive demo:  python demo.py

Type expressions such as  456 + 789,  12 - 950,  37 * 84
(with a signed model also  -456 + 789,  12 - -950,  -37 * 84).

    python demo.py                                   # checkpoints/calculator.pth
    python demo.py --ckpt checkpoints/signed.pth     # negative numbers allowed
For each answer it also shows how many neurons fired in each hidden layer.
Type 'q' to quit.
"""
import argparse
import os

import numpy as np
import torch

from dataset import OPS, compute, decode_targets, encode_inputs, parse_expression
from model import load_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(HERE, "checkpoints", "calculator.pth"))
    args = p.parse_args()
    model, ck = load_checkpoint(args.ckpt)
    rng = "-999..999, * on -99..99" if model.signed else "0..999, * on 0..99"
    print(f"DigitCalculator {model.hidden}  (+,- on {rng}). 'q' to quit.")
    while True:
        try:
            expr = input("\n> ").strip()
        except EOFError:
            break
        if expr.lower() in {"q", "quit", "exit"}:
            break
        try:
            a, b, k = parse_expression(expr, model.signed)
        except ValueError as e:
            print(f"  {e}")
            continue
        x = torch.from_numpy(encode_inputs(np.array([a]), np.array([b]), np.array([k]), model.signed))
        with torch.no_grad():
            logits, acts = model(x, return_acts=True)
        pred = int(decode_targets(model.predict(x).numpy())[0])
        true = int(compute(a, b, k))
        print(f"  model: {a} {OPS[k]} {b} = {pred}   (true {true}) {'OK' if pred == true else 'WRONG'}")
        for i in range(1, len(model.hidden) + 1):
            h = acts[f"h{i}"][0]
            firing = (h > 0).nonzero().flatten().tolist()
            top = h.argsort(descending=True)[:5].tolist()
            print(f"  layer {i}: {len(firing)}/{len(h)} neurons firing; strongest "
                  + ", ".join(f"N{j}={h[j]:.2f}" for j in top))


if __name__ == "__main__":
    main()
