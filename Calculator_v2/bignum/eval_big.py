"""
Evaluate a BigCalculator on EVERY problem of its format (or a random sample
with --sample N when the format is too large to enumerate).

    python eval_big.py --ckpt runs/d4_warm.pth

Reports per operator: exact accuracy overall, on problems seen / never seen in
training, by the length of the longer operand, and per output position.
Writes results/<name>_summary.json and results/<name>_errors.csv (up to 200k rows).
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from progress import Progress
from bigcalc import OPS, compute, decode, encode, load, sample_operands, targets

HERE = os.path.dirname(os.path.abspath(__file__))


def ndigits(x):
    x = x.abs()
    n = torch.ones_like(x)
    for k in range(1, 12):
        n += (x >= 10 ** k).long()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--sample", type=int, default=0, help="evaluate N random problems per operator instead of all")
    p.add_argument("--chunk", type=int, default=250_000)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load(args.ckpt)
    model.to(dev).eval()
    fmt = model.fmt
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    tr = (ck.get("args") or {})
    print(f"{args.ckpt} | {fmt} | hidden {model.hidden} | epoch {ck.get('epoch')}")

    seen_keys = {}
    if tr.get("n_train"):
        path = os.path.join(HERE, "data", f"train_D{fmt.D}_M{fmt.M}_n{tr['n_train']}_seed{tr.get('seed', 0)}.npz")
        if os.path.exists(path):
            d = np.load(path)
            for k in range(3):
                m = fmt.max_operand(k); span = 2 * m + 1
                sel = d["o"] == k
                seen_keys[k] = torch.from_numpy(np.unique((d["a"][sel] + m) * span + (d["b"][sel] + m))).to(dev)

    summary = {"checkpoint": args.ckpt, "fmt": fmt.to_dict(), "hidden": list(model.hidden), "ops": {}}
    errors, n_err_total = [], 0
    pos_names = ["sign"] + [f"10^{fmt.n_out - 1 - i}" for i in range(fmt.n_out)]
    grand = sum(min((2 * fmt.max_operand(k) + 1) ** 2, args.sample or 10 ** 30) for k in range(3))
    prog, done_before = Progress(grand), 0
    for k, op in enumerate(OPS):
        t0 = time.time()
        m = fmt.max_operand(k); span = 2 * m + 1
        n_total = span * span
        exhaustive = not args.sample or args.sample >= n_total
        Ldig = fmt.M if k == 2 else fmt.D
        ok_n = tot = seen_ok = seen_n = 0
        pos_ok = torch.zeros(fmt.n_out + 1, device=dev, dtype=torch.long)
        len_ok = torch.zeros(Ldig + 1, device=dev, dtype=torch.long); len_n = torch.zeros_like(len_ok)
        if exhaustive:
            rows_per = max(1, args.chunk // span)
            starts = range(-m, m + 1, rows_per)
            bs = torch.arange(-m, m + 1, device=dev)

            def batches():
                for s in starts:
                    av = torch.arange(s, min(s + rows_per, m + 1), device=dev)
                    yield av.repeat_interleave(span), bs.repeat(len(av))
        else:
            rng = np.random.default_rng(123 + k)

            def batches():
                for i in range(0, args.sample, args.chunk):
                    n = min(args.chunk, args.sample - i)
                    yield (torch.from_numpy(sample_operands(n, Ldig, rng)).to(dev),
                           torch.from_numpy(sample_operands(n, Ldig, rng)).to(dev))
        with torch.no_grad():
            for A, B in batches():
                O = torch.full_like(A, k)
                t = targets(compute(A, B, O), fmt)
                pred = model.predict(encode(A, B, O, fmt))
                pok = pred == t
                ok = pok.all(1)
                ok_n += ok.sum().item(); tot += len(A)
                prog.draw(done_before + tot, label=f"checking '{op}'",
                          extra=f" | {done_before + tot:,}/{grand:,} problems")
                pos_ok += pok.sum(0)
                L = torch.maximum(ndigits(A), ndigits(B))
                len_n += torch.bincount(L, minlength=Ldig + 1)
                len_ok += torch.bincount(L[ok], minlength=Ldig + 1)
                if k in seen_keys:
                    key = (A + m) * span + (B + m)
                    ix = torch.searchsorted(seen_keys[k], key).clamp(max=len(seen_keys[k]) - 1)
                    s = seen_keys[k][ix] == key
                    seen_n += s.sum().item(); seen_ok += (ok & s).sum().item()
                bad = torch.nonzero(~ok).flatten()
                n_err_total += len(bad)
                if len(bad) and len(errors) < 200_000:
                    bad = bad[:200_000 - len(errors)]
                    pv = decode(pred[bad], fmt)
                    for ai, bi, tv, pv_ in zip(A[bad].tolist(), B[bad].tolist(),
                                               compute(A[bad], B[bad], O[bad]).tolist(), pv.tolist()):
                        errors.append((ai, op, bi, tv, pv_))
        done_before += tot
        prog.clear()
        unseen_n = tot - seen_n
        r = {"n": tot, "exhaustive": exhaustive, "exact": ok_n / tot, "n_wrong": tot - ok_n,
             "seen_exact": seen_ok / seen_n if seen_n else None, "n_seen": seen_n,
             "unseen_exact": (ok_n - seen_ok) / unseen_n if unseen_n else None,
             "by_longest_operand_digits": {int(L): (len_ok[L] / len_n[L]).item() for L in range(1, Ldig + 1) if len_n[L] > 0},
             "position_accuracy": {pn: (pos_ok[i] / tot).item() for i, pn in enumerate(pos_names)}}
        summary["ops"][op] = r
        print(f"\n{op}: {'all' if exhaustive else 'sample of'} {tot:,} problems -> exact {r['exact']:.5%} "
              f"({r['n_wrong']:,} wrong) [{time.time() - t0:.0f}s]")
        if r["seen_exact"] is not None:
            print(f"   seen in training {seen_n:,}: {r['seen_exact']:.5%} | never seen {unseen_n:,}: "
                  + (f"{r['unseen_exact']:.5%}" if r["unseen_exact"] is not None else "n/a"))
        print("   by longest operand: " + ", ".join(f"{L}-digit {v:.4%}" for L, v in r["by_longest_operand_digits"].items()))
        print("   per position: " + " ".join(f"{pn} {v:.5f}" for pn, v in r["position_accuracy"].items()))

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", f"{name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(HERE, "results", f"{name}_errors.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["a", "op", "b", "true", "pred"]); w.writerows(errors)
    print(f"\n{n_err_total:,} wrong answers in total; {len(errors):,} written to results/{name}_errors.csv")


if __name__ == "__main__":
    main()
