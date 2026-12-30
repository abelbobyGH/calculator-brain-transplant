"""
Interactive demo for the 4-digit calculator:  python demo_big.py
Type e.g.  -4567 + 8901,  1234 - -9999,  -37 * 84.  'q' to quit.
"""
import argparse
import os
import re

import torch

from bigcalc import OPS, compute, decode, encode, load

HERE = os.path.dirname(os.path.abspath(__file__))
EXPR = re.compile(r"^\s*([+-]?\d+)\s*([+\-*x])\s*([+-]?\d+)\s*$")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(HERE, "..", "checkpoints", "calculator_d4.pth"))
    args = p.parse_args()
    model, _ = load(args.ckpt)
    f = model.fmt
    print(f"Calculator {model.hidden}: + and - on -{10 ** f.D - 1}..{10 ** f.D - 1}, "
          f"* on -{10 ** f.M - 1}..{10 ** f.M - 1}. 'q' to quit.")
    while True:
        try:
            expr = input("\n> ").strip()
        except EOFError:
            break
        if expr.lower() in {"q", "quit", "exit"}:
            break
        m = EXPR.match(expr)
        if not m:
            print("  expected something like '-4567 + 8901'"); continue
        a, op, b = int(m.group(1)), m.group(2).replace("x", "*"), int(m.group(3))
        k = OPS.index(op)
        if max(abs(a), abs(b)) > f.max_operand(k):
            print(f"  operands for '{op}' must be in -{f.max_operand(k)}..{f.max_operand(k)}"); continue
        A, B, O = torch.tensor([a]), torch.tensor([b]), torch.tensor([k])
        with torch.no_grad():
            x = encode(A, B, O, f)
            _, acts = model(x, return_acts=True)
            pred = int(decode(model.predict(x), f)[0])
        true = int(compute(A, B, O)[0])
        print(f"  model: {a} {op} {b} = {pred}   (true {true}) {'OK' if pred == true else 'WRONG'}")
        for i in range(1, len(model.hidden) + 1):
            h = acts[f"h{i}"][0]
            print(f"  layer {i}: {(h > 0).sum().item()}/{len(h)} neurons firing")


if __name__ == "__main__":
    main()
