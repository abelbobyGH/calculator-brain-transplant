"""
Step 3b: does multiplication grok if we train long enough with strong weight decay?

The calculator memorised the times table: with 20% of the 100x100 table held
out it got 100% on seen pairs but only ~47% on unseen pairs (runs of <= 100
epochs). Grokking usually needs (1) strong weight decay and (2) a very long
training run at a constant learning rate, long after training accuracy hits 100%.

This script trains the same kind of network (DigitCalculator, ReLU MLP, the
calculator's one-hot digit inputs and 4-digit outputs) on the SAME seen/unseen
split as the earlier experiment (Calculator_v2/data/splits_v1_mul_holdout.npz:
8,000 seen pairs, 2,000 unseen), multiplication only, full batch, for many
thousands of steps.

    python -u train_mul_grok.py --weight_decay 1.0 --steps 100000 --tag wd1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import CALC_DIR, Progress, fmt_time  # noqa: E402

sys.path.insert(0, CALC_DIR)
from dataset import make_tensors, DATA_DIR  # noqa: E402
from model import DigitCalculator, loss_fn, save_checkpoint  # noqa: E402

OUT = os.path.join(os.path.dirname(HERE), "checkpoints", "mul_grok")
os.makedirs(OUT, exist_ok=True)


def mul_split():
    d = np.load(os.path.join(DATA_DIR, "splits_v1_mul_holdout.npz"))
    seen = (d["train_2_a"], d["train_2_b"])
    unseen = (np.concatenate([d["val_2_a"], d["test_2_a"]]), np.concatenate([d["val_2_b"], d["test_2_b"]]))
    return seen, unseen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    ap.add_argument("--weight_decay", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="wd1")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    (sa, sb), (ua, ub) = mul_split()
    xs, ys = (t.to(dev) for t in make_tensors(sa, sb, np.full(len(sa), 2)))
    xu, yu = (t.to(dev) for t in make_tensors(ua, ub, np.full(len(ua), 2)))
    print(f"x only: {len(sa)} seen pairs (trained on), {len(ua)} unseen pairs (held out); "
          f"weight decay {args.weight_decay}, {args.steps:,} full-batch steps on {dev}")

    model = DigitCalculator(args.hidden).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    @torch.no_grad()
    def acc(x, y):
        model.eval()
        pred = model.predict(x)
        model.train()
        exact = (pred == y).all(1).float().mean().item()
        per_digit = (pred[:, 1:] == y[:, 1:]).float().mean(0).tolist()   # thousands..units
        return exact, per_digit

    save_steps = set(np.unique(np.geomspace(100, args.steps, 30).astype(int) // 100 * 100).tolist())
    hist = []
    bar, t0 = Progress(args.steps), time.time()
    for step in range(1, args.steps + 1):
        loss = loss_fn(model(xs), ys)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == 1:
            se, _ = acc(xs, ys)
            ue, ud = acc(xu, yu)
            wn = sum(p.pow(2).sum() for p in model.parameters()).sqrt().item()
            hist.append({"step": step, "loss": loss.item(), "seen_exact": se, "unseen_exact": ue,
                         "unseen_digit_acc": ud, "weight_norm": wn})
            if step % (args.eval_every * 40) == 0:
                bar.clear()
                print(f"step {step:7,d} | loss {loss.item():.4f} | seen {se:7.2%} | unseen {ue:7.2%} "
                      f"| unseen digits T/H/t/u {' '.join(f'{d:.0%}' for d in ud)} | |w| {wn:.1f}")
            bar.draw(step, f"x wd={args.weight_decay}", f" | seen {se:6.1%} unseen {ue:6.1%}")
        if step in save_steps:
            save_checkpoint(model, os.path.join(OUT, f"{args.tag}_step{step:07d}.pth"), step=step)
    bar.clear()
    save_checkpoint(model, os.path.join(OUT, f"{args.tag}_final.pth"), step=args.steps)
    with open(os.path.join(OUT, f"{args.tag}_history.json"), "w") as f:
        json.dump({"args": vars(args), "history": hist}, f)
    best = max(h["unseen_exact"] for h in hist)
    print(f"done in {fmt_time(time.time() - t0)} | final unseen {hist[-1]['unseen_exact']:.2%} "
          f"(best {best:.2%}) | final seen {hist[-1]['seen_exact']:.2%}")


if __name__ == "__main__":
    main()
