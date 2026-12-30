"""
Step 3b - Does "train small, then grow" pay off?

New task (same input/output format): 3-digit x 1-digit multiplication,
    a in 100..999, b in 0..9   and the mirrored   a in 0..9, b in 100..999
(18,000 new problems, answers <= 8,991). Half are used for fine-tuning, the
other half are held out to test whether the skill generalises. Each epoch also
replays an equal number of rows from the ORIGINAL training data, so we can
measure forgetting.

Conditions (same data, same epochs, same optimiser):
    small_continued   original 512x512 model, keeps training
    wider_warm        expanded 1024x1024 (Net2Wider), warm start
    deep_wide_warm    expanded 4 x 1024, warm start
    deep_wide_scratch 4 x 1024, random initialisation

    python -u finetune.py                 # all conditions
    python -u finetune.py --only deep_wide_warm --epochs 10
Writes results/finetune_history.json, results/finetune_final.json,
checkpoints/ft_<condition>.pth, figures/finetune_curves.png
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dataset import OPS, compute, encode_inputs, load_split, make_tensors, decode_targets  # noqa: E402
from model import DigitCalculator, load_checkpoint, loss_fn, save_checkpoint  # noqa: E402
from expand import domain  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONDITIONS = {
    "small_continued": ("load", os.path.join(ROOT, "checkpoints", "calculator.pth")),
    "wider_warm": ("load", os.path.join(HERE, "checkpoints", "wider.pth")),
    "deep_wide_warm": ("load", os.path.join(HERE, "checkpoints", "deep_wide.pth")),
    "deep_wide_scratch": ("scratch", (1024, 1024, 1024, 1024)),
}


def new_task(seed=0):
    big = np.arange(100, 1000); small = np.arange(10)
    A1, B1 = np.meshgrid(big, small, indexing="ij")
    a = np.concatenate([A1.ravel(), B1.ravel()]); b = np.concatenate([B1.ravel(), A1.ravel()])
    perm = np.random.default_rng(seed).permutation(len(a))
    half = len(a) // 2
    tr, te = perm[:half], perm[half:]
    return (a[tr], b[tr]), (a[te], b[te])


@torch.no_grad()
def exact(model, a, b, o, batch=65536):
    ok = 0
    for s in range(0, len(a), batch):
        x = torch.from_numpy(encode_inputs(a[s:s + batch], b[s:s + batch], o[s:s + batch])).to(DEVICE)
        p = decode_targets(model.predict(x).cpu().numpy())
        ok += (p == compute(a[s:s + batch], b[s:s + batch], o[s:s + batch])).sum()
    return ok / len(a)


def make_model(kind, arg, seed):
    torch.manual_seed(seed)
    if kind == "load":
        m, _ = load_checkpoint(arg)
    else:
        m = DigitCalculator(arg)
    return m.to(DEVICE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--new_repeat", type=int, default=20)
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    (na, nb), (ta, tb) = new_task(args.seed)
    no, to = np.full(len(na), 2), np.full(len(ta), 2)
    oa, ob, oo = load_split("train")
    mul = oo == 2   # replay pool balanced like the original training: times table repeated 15x
    oa = np.concatenate([oa[~mul]] + [oa[mul]] * 15)
    ob = np.concatenate([ob[~mul]] + [ob[mul]] * 15)
    oo = np.concatenate([oo[~mul]] + [oo[mul]] * 15)
    va, vb, vo = load_split("val")
    da, db, do = domain()
    rng = np.random.default_rng(args.seed)
    n_new = len(na) * args.new_repeat
    x_new, y_new = (t.to(DEVICE) for t in make_tensors(np.tile(na, args.new_repeat), np.tile(nb, args.new_repeat),
                                                         np.tile(no, args.new_repeat)))
    x_old_all, y_old_all = (t.to(DEVICE) for t in make_tensors(oa, ob, oo))

    def evaluate(model):
        model.eval()
        r = {"new_train": exact(model, na, nb, no), "new_heldout": exact(model, ta, tb, to)}
        for k, op in enumerate(OPS):
            m = vo == k
            r[f"old_val_{op}"] = exact(model, va[m], vb[m], vo[m])
        return {k: float(v) for k, v in r.items()}

    history, final = {}, {}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    for name, (kind, arg) in CONDITIONS.items():
        if args.only and name not in args.only:
            continue
        model = make_model(kind, arg, args.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps = args.epochs * ((2 * n_new + args.batch_size - 1) // args.batch_size)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
        ev = evaluate(model)
        history[name] = [{"epoch": 0, "seconds": 0.0, **ev}]
        print(f"\n=== {name} | hidden {model.hidden} | {sum(q.numel() for q in model.parameters()):,} params")
        print(f"ep   0 | new held-out {ev['new_heldout']:.2%} | old + {ev['old_val_+']:.2%} - {ev['old_val_-']:.2%} * {ev['old_val_*']:.2%}")
        t_total = 0.0
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            old_idx = torch.from_numpy(rng.choice(len(oa), n_new, replace=False)).to(DEVICE)
            x = torch.cat([x_new, x_old_all[old_idx]]); y = torch.cat([y_new, y_old_all[old_idx]])
            perm = torch.randperm(len(x), device=DEVICE)
            for s in range(0, len(x), args.batch_size):
                idx = perm[s:s + args.batch_size]
                loss = loss_fn(model(x[idx]), y[idx])
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t_total += time.time() - t0
            ev = evaluate(model)
            history[name].append({"epoch": ep, "seconds": t_total, **ev})
            print(f"ep {ep:3d} | new train {ev['new_train']:.2%} held-out {ev['new_heldout']:.2%} | "
                  f"old + {ev['old_val_+']:.2%} - {ev['old_val_-']:.2%} * {ev['old_val_*']:.2%} | {t_total:.0f}s")

        # Exhaustive check of the ORIGINAL task after fine-tuning (forgetting, and is 99 + 1 fixed?)
        model.eval()
        with torch.no_grad():
            x99 = torch.from_numpy(encode_inputs(np.array([99]), np.array([1]), np.array([0]))).to(DEVICE)
            ans99 = int(decode_targets(model.predict(x99).cpu().numpy())[0])
        final[name] = {"original_task_all_problems_exact": float(exact(model, da, db, do)),
                       "99+1": ans99, "train_seconds": t_total, **history[name][-1]}
        print(f"  original task, all 2,010,000 problems: {final[name]['original_task_all_problems_exact']:.5%} | 99 + 1 = {ans99}")
        save_checkpoint(model.cpu(), os.path.join(HERE, "checkpoints", f"ft_{name}_seed{args.seed}.pth"), condition=name)
        tag = ("_".join(args.only) if args.only else "all") + f"_seed{args.seed}"
        with open(os.path.join(HERE, "results", f"finetune_history_{tag}.json"), "w") as f:
            json.dump(history, f, indent=2)
        with open(os.path.join(HERE, "results", f"finetune_final_{tag}.json"), "w") as f:
            json.dump(final, f, indent=2)


if __name__ == "__main__":
    main()
