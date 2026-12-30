"""
Train DigitCalculator.

    python -u train.py                    # default 512-512 model, weight decay 0.1, 100 epochs
    python -u train.py --hidden 128 128 --epochs 40 --out checkpoints/small.pth

Negative operands (65 inputs: the two sign inputs are appended):
    python -u train.py --signed --out checkpoints/signed_scratch.pth
    python -u train.py --signed --init checkpoints/calculator.pth --epochs 30 --lr 1e-3 \
        --out checkpoints/signed_warm.pth          # warm start: old model + new sign inputs

Multiplication has far fewer problems (10k) than +/- (1M each), so its
training rows are repeated `--mul_repeat` times per epoch to balance the ops.
The checkpoint with the best validation exact-accuracy is kept.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from dataset import OPS, load_split, make_tensors
from dataset import input_dim
from model import DigitCalculator, add_inputs, load_checkpoint, loss_fn, save_checkpoint

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def exact_accuracy(model, x, y, op_idx, batch=8192):
    model.eval()
    preds = torch.cat([model.predict(x[i:i + batch]) for i in range(0, len(x), batch)])
    ok = (preds == y).all(dim=1)
    return {op: ok[op_idx == k].float().mean().item() for k, op in enumerate(OPS)}, ok.float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hidden", type=int, nargs="+", default=[512, 512])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--mul_repeat", type=int, default=15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    p.add_argument("--out", default=os.path.join(HERE, "checkpoints", "calculator.pth"))
    p.add_argument("--signed", action="store_true", help="allow negative operands (65 inputs)")
    p.add_argument("--init", default=None, help="warm-start from this checkpoint (new inputs are added if needed)")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    a, b, o = load_split("train", args.seed, signed=args.signed)
    mul = o == 2
    a = np.concatenate([a[~mul]] + [a[mul]] * args.mul_repeat)
    b = np.concatenate([b[~mul]] + [b[mul]] * args.mul_repeat)
    o = np.concatenate([o[~mul]] + [o[mul]] * args.mul_repeat)
    # The whole dataset (~200 MB) is moved to the device once, so batches never cross the PCIe bus.
    x_tr, y_tr = (t.to(device) for t in make_tensors(a, b, o, args.signed))

    va, vb, vo = load_split("val", args.seed, signed=args.signed)
    x_va, y_va = (t.to(device) for t in make_tensors(va, vb, vo, args.signed))
    vo = torch.from_numpy(vo).to(device)

    if args.init:
        model, _ = load_checkpoint(args.init)
        if model.input_dim < input_dim(args.signed):
            model = add_inputs(model, input_dim(args.signed), seed=args.seed)
            print(f"Warm start from {args.init}: added {input_dim(args.signed) - 63} sign inputs")
        args.hidden = list(model.hidden)
        model = model.to(device)
    else:
        model = DigitCalculator(args.hidden, input_dim(args.signed)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = (len(x_tr) + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch)

    print(f"Model {args.hidden}: {sum(p.numel() for p in model.parameters()):,} params | "
          f"{len(x_tr):,} training rows/epoch")
    per_op, overall = exact_accuracy(model, x_va, y_va, vo)
    print(f"ep   0 | val exact {overall:.4%} | " + " ".join(f"{op} {v:.2%}" for op, v in per_op.items()))
    history, best = [{"epoch": 0, "val_exact": overall, **{f"val_exact_{op}": v for op, v in per_op.items()}}], -1.0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(x_tr), device=device)
        total = 0.0
        for i in range(0, len(x_tr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.detach() * len(idx)  # stays on device: no GPU->CPU sync every step
        total = total.item()
        per_op, overall = exact_accuracy(model, x_va, y_va, vo)
        rec = {"epoch": epoch, "train_loss": total / len(x_tr), "val_exact": overall,
               **{f"val_exact_{op}": v for op, v in per_op.items()}}
        history.append(rec)
        print(f"ep {epoch:3d} | loss {rec['train_loss']:.4f} | val exact {overall:.4%} | "
              + " ".join(f"{op} {v:.2%}" for op, v in per_op.items()) + f" | {time.time() - t0:.1f}s")
        if overall >= best:  # ties go to the later, longer-trained epoch
            best = overall
            save_checkpoint(model, args.out, epoch=epoch, val_exact=overall, args=vars(args))

    with open(os.path.splitext(args.out)[0] + "_history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"Best val exact accuracy {best:.4%} -> {args.out}")


if __name__ == "__main__":
    main()
