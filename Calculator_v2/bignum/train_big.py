"""
Train a BigCalculator with D-digit operands for + and -.

    # warm start: grow the 3-digit signed calculator to 4 digits, then fine-tune
    python -u train_big.py --digits 4 --init ../checkpoints/calculator_signed.pth --epochs 40 --lr 1e-3 --out runs/d4_warm.pth
    # from scratch
    python -u train_big.py --digits 4 --hidden 512 512 --epochs 100 --out runs/d4_scratch.pth

Training set: a FIXED random set of --n_train problems per +/- operator (saved in
data/, so evaluation can tell seen from unseen problems). For D = 4 that is under
1% of the 400 million problems per operator. Multiplication uses its full table
when it is small enough. Problems are encoded on the GPU batch by batch.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from progress import Progress, fmt_time
from bigcalc import (OPS, BigCalculator, Fmt, compute, domain, encode, full_domain, grow, load,
                     sample_operands, save, targets)

HERE = os.path.dirname(os.path.abspath(__file__))


def train_set(fmt, n_train, seed):
    path = os.path.join(HERE, "data", f"train_D{fmt.D}_M{fmt.M}_n{n_train}_seed{seed}.npz")
    if os.path.exists(path):
        d = np.load(path)
        return d["a"], d["b"], d["o"]
    rng = np.random.default_rng(seed)
    A, B, O = [], [], []
    for k in range(3):
        digits = fmt.M if k == 2 else fmt.D
        if (2 * 10 ** digits - 1) ** 2 <= 2_000_000:            # small table: use all of it
            a, b, _ = domain(fmt, k)
            a, b = a.numpy(), b.numpy()
        else:
            a, b = sample_operands(n_train, digits, rng), sample_operands(n_train, digits, rng)
        A.append(a); B.append(b); O.append(np.full(len(a), k))
    a, b, o = np.concatenate(A), np.concatenate(B), np.concatenate(O)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, a=a, b=b, o=o)
    return a, b, o


def val_set(fmt, n, seed):
    rng = np.random.default_rng(seed + 1000)
    A, B, O = [], [], []
    for k in range(3):
        digits = fmt.M if k == 2 else fmt.D
        A.append(sample_operands(n, digits, rng)); B.append(sample_operands(n, digits, rng)); O.append(np.full(n, k))
    return np.concatenate(A), np.concatenate(B), np.concatenate(O)


@torch.no_grad()
def accuracy(model, a, b, o, batch=50_000):
    model.eval()
    ok = torch.cat([(model.predict(encode(a[i:i + batch], b[i:i + batch], o[i:i + batch], model.fmt))
                     == targets(compute(a[i:i + batch], b[i:i + batch], o[i:i + batch]), model.fmt)).all(1)
                    for i in range(0, len(a), batch)])
    return {op: ok[o == k].float().mean().item() for k, op in enumerate(OPS)}, ok.float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--mul_digits", type=int, default=2)
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    p.add_argument("--init", default=None, help="warm start (grown to --digits if it has fewer)")
    p.add_argument("--n_train", type=int, default=2_000_000, help="training problems per +/- operator")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--mul_repeat", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fmt = Fmt(args.digits, args.mul_digits)

    if args.init:
        model, _ = load(args.init)
        if model.fmt.D < fmt.D:
            old = model.fmt
            n_old = sum((2 * old.max_operand(k) + 1) ** 2 for k in range(3))
            if n_old <= 20_000_000:
                dom = full_domain(old, dev)
            else:                                              # too many to enumerate: calibrate on a sample
                a, b, o = val_set(old, 1_000_000, args.seed + 7)
                dom = tuple(torch.from_numpy(t).to(dev) for t in (a, b, o))
            model = grow(model.to(dev), fmt, dom, seed=args.seed)
            print(f"Warm start from {args.init}: grown {old} -> {fmt}")
        args.hidden = list(model.hidden)
    else:
        model = BigCalculator(args.hidden, fmt)
    model.to(dev)

    a, b, o = train_set(fmt, args.n_train, args.seed)
    mul = o == 2
    a, b, o = (np.concatenate([t[~mul]] + [t[mul]] * args.mul_repeat) for t in (a, b, o))
    a, b, o = (torch.from_numpy(t).long().to(dev) for t in (a, b, o))
    va, vb, vo = (torch.from_numpy(t).long().to(dev) for t in val_set(fmt, 20_000, args.seed))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = (len(a) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps)
    per_op, overall = accuracy(model, va, vb, vo)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    log_path = os.path.splitext(args.out)[0] + ".log"
    log = open(log_path, "w")

    def say(line):                       # print to the screen and to the log file
        print(line, flush=True); log.write(line + "\n"); log.flush()

    say(f"{fmt} | model {args.hidden}: {sum(p.numel() for p in model.parameters()):,} params | {len(a):,} training rows/epoch | {args.epochs} epochs")
    say(f"ep   0 | val exact {overall:.4%} | " + " ".join(f"{op} {v:.2%}" for op, v in per_op.items()))
    history, best = [{"epoch": 0, "val_exact": overall, **{f"val_exact_{op}": v for op, v in per_op.items()}}], -1.0
    prog = Progress(args.epochs * steps)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(a), device=dev)
        total = torch.zeros((), device=dev)
        for s, i in enumerate(range(0, len(a), args.batch_size)):
            idx = perm[i:i + args.batch_size]
            A, B, O = a[idx], b[idx], o[idx]
            loss = model.loss(model(encode(A, B, O, fmt)), targets(compute(A, B, O), fmt))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            total += loss.detach() * len(idx)
            prog.draw((epoch - 1) * steps + s + 1, label=f"epoch {epoch}/{args.epochs}",
                      extra=f" | best val {max(best, 0):.3%}")
        per_op, overall = accuracy(model, va, vb, vo)
        rec = {"epoch": epoch, "train_loss": total.item() / len(a), "val_exact": overall,
               **{f"val_exact_{op}": v for op, v in per_op.items()}, "seconds": time.time() - t0}
        history.append(rec)
        prog.clear()
        say(f"ep {epoch:3d} | loss {rec['train_loss']:.4f} | val exact {overall:.4%} | "
            + " ".join(f"{op} {v:.2%}" for op, v in per_op.items())
            + f" | {rec['seconds']:.1f}s | remaining {fmt_time(prog.eta())}")
        if overall >= best:
            best = overall
            save(model, args.out, epoch=epoch, val_exact=overall, args=vars(args))
        with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
            json.dump(history, f, indent=2)
    say(f"Best val exact accuracy {best:.4%} -> {args.out} (total {fmt_time(time.time() - prog.t0)})")
    log.close()


if __name__ == "__main__":
    main()
