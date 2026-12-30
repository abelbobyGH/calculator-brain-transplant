"""
Step 1: train the modular-addition transformer (a + b mod 97) and watch it grok.

    python -u train_modular.py                 # 2500 epochs, ~minutes on the RTX 3050 Ti

Same settings as the earlier TensorFlow run: AdamW lr 1e-3, weight decay 1.0,
batch 512, 40% train / 60% validation. A checkpoint is saved every 10 epochs up
to 400 (where the transition happens) and every 50 after that, so the analysis
can follow the model through memorisation -> grokking -> clean-up.
"""
import argparse
import json
import os
import time

import torch
import torch.nn.functional as F

from common import CKPT_DIR, ModularTransformer, Progress, fmt_time, make_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, y, tr, va = make_dataset(seed=args.seed)
    x, y = x.to(dev), y.to(dev)
    xtr, ytr, xva, yva = x[tr], y[tr], x[va], y[va]
    print(f"train {len(tr)} / val {len(va)} pairs on {dev}")

    model = ModularTransformer().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def save(epoch):
        torch.save({"epoch": epoch, "state_dict": model.state_dict(), "args": vars(args)},
                   os.path.join(CKPT_DIR, f"epoch_{epoch:05d}.pth"))

    def should_save(e):
        return e <= 400 and e % 10 == 0 or e % 50 == 0 or e in (1, 2, 5)

    @torch.no_grad()
    def evaluate(xs, ys):
        model.eval()
        logits = model(xs)
        model.train()
        return F.cross_entropy(logits, ys).item(), (logits.argmax(-1) == ys).float().mean().item()

    hist = {k: [] for k in ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm"]}
    save(0)
    bar, t0 = Progress(args.epochs), time.time()
    g = torch.Generator(device=dev).manual_seed(args.seed)
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(len(xtr), device=dev, generator=g)
        for i in range(0, len(xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = F.cross_entropy(model(xtr[idx]), ytr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        tl, ta = evaluate(xtr, ytr)
        vl, vacc = evaluate(xva, yva)
        wn = sum(p.pow(2).sum() for p in model.parameters()).sqrt().item()
        for k, v in zip(hist, [epoch, tl, ta, vl, vacc, wn]):
            hist[k].append(v)
        if should_save(epoch):
            save(epoch)
        if epoch % 100 == 0:
            bar.clear()
            print(f"epoch {epoch:5d} | train acc {ta:7.2%} loss {tl:.4f} | val acc {vacc:7.2%} "
                  f"loss {vl:.4f} | weight norm {wn:.1f}")
        bar.draw(epoch, "training", f" | train {ta:6.1%} val {vacc:6.1%}")
    bar.clear()
    with open(os.path.join(CKPT_DIR, "history.json"), "w") as f:
        json.dump({"args": vars(args), **hist}, f)
    print(f"done in {fmt_time(time.time() - t0)}; final val acc {hist['val_acc'][-1]:.2%}")


if __name__ == "__main__":
    main()
