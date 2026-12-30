"""Check: (1) the converted 3-digit model matches the original; (2) growing it to
more digits changes no answer and no hidden activation on the old problems."""
import argparse, time
import numpy as np, torch
from bigcalc import Fmt, load, grow, full_domain, encode, targets, compute, save
from dataset import encode_inputs
from model import load_checkpoint

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default="../checkpoints/calculator_signed.pth")
p.add_argument("--digits", type=int, default=4)
p.add_argument("--out", default="checkpoints/grown_D4.pth")
args = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
old, _ = load_checkpoint(args.ckpt); old.to(dev)
small, _ = load(args.ckpt); small.to(dev)
a, b, o = full_domain(small.fmt, dev)
x_old = None
same_logits, n = 0.0, len(a)
big = grow(small, Fmt(args.digits, small.fmt.M), (a, b, o)).to(dev)
ok_small = ok_big = same = 0; max_act = max_logit = 0.0
with torch.no_grad():
    for i in range(0, n, 200_000):
        A, B, O = a[i:i+200_000], b[i:i+200_000], o[i:i+200_000]
        xo = torch.from_numpy(encode_inputs(A.cpu().numpy(), B.cpu().numpy(), O.cpu().numpy(), True)).to(dev)
        xs, xb = encode(A, B, O, small.fmt), encode(A, B, O, big.fmt)
        assert torch.equal(xo, xs)
        lo, ls = old(xo), small(xs)
        max_logit = max(max_logit, (lo - ls).abs().max().item())
        (lb, actb), (_, acts) = big(xb, return_acts=True), small(xs, return_acts=True)
        for L in acts:
            if L.startswith("h"): max_act = max(max_act, (acts[L] - actb[L]).abs().max().item())
        ps, pb = small.predict(xs), big.predict(xb)
        ts, tb = targets(compute(A, B, O), small.fmt), targets(compute(A, B, O), big.fmt)
        ok_small += (ps == ts).all(1).sum().item(); ok_big += (pb == tb).all(1).sum().item()
        extra = big.fmt.n_out - small.fmt.n_out
        same += ((pb[:, 0] == ps[:, 0]) & (pb[:, 1 + extra:] == ps[:, 1:]).all(1) & (pb[:, 1:1 + extra] == 0).all(1)).sum().item()
print(f"old problems: {n:,}")
print(f"converted model vs original: identical encoding, max logit diff {max_logit:.2e}")
print(f"{small.fmt}: correct {ok_small:,}/{n:,}")
print(f"{big.fmt}: correct {ok_big:,}/{n:,}; same answer as before on {same:,}/{n:,}; "
      f"max hidden-activation diff {max_act:.2e}")
W = big.layers[0].weight
print(f"zero weights in grown first layer: {(W == 0).float().mean().item():.4%}; params {sum(p.numel() for p in big.parameters()):,}")
import os; os.makedirs(os.path.dirname(args.out), exist_ok=True)
save(big.cpu(), args.out, grown_from=args.ckpt)
print(f"saved {args.out} ({time.time()-t0:.0f}s)")
