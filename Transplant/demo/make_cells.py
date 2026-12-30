"""
For the "find the broken cell" game: switch off each of the original calculator's 1,024 cells, one at a time.
What does it answer to 99 + 1 then, and how many of ALL other 2,009,999 sums does that break?

    python demo/make_cells.py      -> demo/data/cells.json   (one GPU job, a few minutes)
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import Calculator, Progress, compute, encode_inputs, undigits    # noqa: E402


@torch.no_grad()
def main(chunk=30000):
    net = Calculator("calculator").net.cuda()
    W1, W2, W3 = net.layers[0], net.layers[1], net.readout
    g, m = torch.arange(1000), torch.arange(100)
    big, small = torch.cartesian_prod(g, g), torch.cartesian_prod(m, m)
    a = torch.cat([big[:, 0], big[:, 0], small[:, 0]]); b = torch.cat([big[:, 1], big[:, 1], small[:, 1]])
    o = torch.cat([torch.zeros(len(big)), torch.ones(len(big)), torch.full((len(small),), 2)]).long()
    truth = torch.cat([compute(big[:, 0], big[:, 1], 0), compute(big[:, 0], big[:, 1], 1), compute(small[:, 0], small[:, 1], 2)])
    broken = torch.zeros(2, 512, 3, dtype=torch.long)
    says, bar = torch.zeros(2, 512, dtype=torch.long), Progress(len(a))

    def answer(logits):
        s, d = net.split_logits(logits)
        return torch.where(s.argmax(-1) == 1, -1, 1) * undigits(d.argmax(-1))
    for i in range(0, len(a), chunk):
        A, B, O = a[i:i + chunk], b[i:i + chunk], o[i:i + chunk]
        T, x = truth[i:i + chunk].cuda(), torch.from_numpy(encode_inputs(A.numpy(), B.numpy(), O.numpy())).cuda()
        O, special = O.cuda(), ((A == 99) & (B == 1) & (O == 0)).cuda()
        h1 = torch.relu(W1(x)); z2 = W2(h1); h2 = torch.relu(z2); out = W3(h2)
        for layer, h in ((0, h1), (1, h2)):
            for k in range(512):
                rows = (h[:, k] > 0).nonzero()[:, 0]                      # a silent cell changes nothing
                if special.any() and not special[rows].any():
                    says[layer, k] = answer(out[special])[0]
                if not len(rows):
                    continue
                v = h[rows, k, None]
                new = out[rows] - v * W3.weight[:, k] if layer else W3(torch.relu(z2[rows] - v * W2.weight[:, k]))
                r = answer(new)
                bad = (r != T[rows]) & ~special[rows]
                broken[layer, k] += torch.bincount(O[rows][bad], minlength=3).cpu()
                if special[rows].any():
                    says[layer, k] = r[special[rows]][0]
        bar.draw(min(len(a), i + chunk), "switching cells off")
    bar.clear()
    x = torch.from_numpy(encode_inputs([99], [1], [0])).cuda()
    h1 = torch.relu(W1(x)); h2 = torch.relu(W2(h1))
    fire = [[round(v / h.max().item(), 3) for v in h[0].tolist()] for h in (h1, h2)]
    total = broken.sum(-1)
    cures = [(l + 1, k, total[l, k].item()) for l in range(2) for k in range(512) if says[l, k] == 100]
    print("cells that cure 99 + 1 (layer, cell, other sums broken):", cures)
    print("cells that change nothing at all:", int(((total == 0) & (says == 0)).sum()), "| most sums broken by one cell:", total.max().item())
    out = {"says": says.tolist(), "broken": total.tolist(), "fire": fire}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cells.json"), "w"), separators=(",", ":"))


if __name__ == "__main__":
    main()
