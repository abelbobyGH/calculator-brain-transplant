"""
Step 3 - Transfer the trained small calculator into bigger networks that give
EXACTLY the same answers, without zero padding.

The network is handled as a list of affine maps [(W, b), ...] with ReLU between
them. Three exact operations are combined:

1. recycle_dead(i)  Hidden layer i has neurons that never fire on any of the
                    2,010,000 possible problems. Each dead neuron is overwritten
                    with a copy of a live neuron, and that live neuron's outgoing
                    weights are split between the two. On the whole problem
                    domain the output is unchanged.

2. deepen(i)        Insert a new ReLU layer after hidden layer i (activations h >= 0, dim n).
                    P (n x n) is orthogonal: its rows are the principal directions of h
                    (from an SVD of real activations). The new layer computes
                        u = ReLU([P h ; -P h])        (2n neurons)
                    and since ReLU(z) - ReLU(-z) = z and P^T P = I,
                        h = P^T (u_top - u_bottom)
                    which is folded into the next layer: W_next <- W_next P^T [I, -I].
                    Each new neuron is the positive or negative half of a principal
                    direction of the old layer, so the new layer is dense and interpretable.

3. widen(i, m)      Net2WiderNet (Chen et al., 2016): grow hidden layer i to m neurons
                    by cloning neurons; each original neuron's outgoing weights are split
                    between its copies with RANDOM positive fractions summing to 1. The
                    function is unchanged, but clones have different outgoing weights,
                    so they receive different gradients and can diverge during fine-tuning.

Recipes (python expand.py --recipe ...):
    deeper     512, 1024, 512, 1024           (4 hidden layers)
    wider      1024, 1024                     (2 hidden layers, 2x width)
    deep_wide  1024, 1024, 1024, 1024         (4 hidden layers, 2x width)  [default]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dataset import OPS, all_problems, compute, decode_targets, encode_inputs  # noqa: E402
from model import DigitCalculator, load_checkpoint, save_checkpoint  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ----------------------------------------------------------------------------- conversion
def to_layers(model):
    return [(l.weight.detach().double().cpu().numpy(), l.bias.detach().double().cpu().numpy())
            for l in [*model.layers, model.readout]]


def to_model(layers):
    model = DigitCalculator([W.shape[0] for W, _ in layers[:-1]])
    with torch.no_grad():
        for lin, (W, b) in zip([*model.layers, model.readout], layers):
            lin.weight.copy_(torch.from_numpy(W).float())
            lin.bias.copy_(torch.from_numpy(b).float())
    return model.eval()


def domain():
    """Every valid problem: (a, b, op_idx)."""
    A, B, O = [], [], []
    for k, op in enumerate(OPS):
        a, b = all_problems(op)
        A.append(a); B.append(b); O.append(np.full(len(a), k))
    return np.concatenate(A), np.concatenate(B), np.concatenate(O)


@torch.no_grad()
def layer_stats(layers, i, a, b, o, batch=65536, sample=None):
    """Max pre-activation per neuron of hidden layer i over the given problems, and (optionally)
    a random sample of its post-ReLU activations."""
    Ws = [(torch.from_numpy(W).double().to(DEVICE), torch.from_numpy(bb).double().to(DEVICE)) for W, bb in layers]
    mx = None; keep = []
    rng = np.random.default_rng(0)
    for s in range(0, len(a), batch):
        h = torch.from_numpy(encode_inputs(a[s:s + batch], b[s:s + batch], o[s:s + batch])).double().to(DEVICE)
        for li in range(i + 1):
            z = h @ Ws[li][0].T + Ws[li][1]
            h = torch.relu(z)
        m = z.max(0).values
        mx = m if mx is None else torch.maximum(mx, m)
        if sample:
            take = rng.random(len(h)) < sample / len(a)
            keep.append(h[torch.from_numpy(take).to(DEVICE)].cpu().numpy())
    return mx.cpu().numpy(), (np.concatenate(keep) if sample else None)


# ----------------------------------------------------------------------------- operations
def recycle_dead(layers, i, dom, rng):
    """Replace neurons of hidden layer i that never fire on the domain with split copies of live ones."""
    mx, _ = layer_stats(layers, i, *dom)
    dead = np.flatnonzero(mx <= 0)
    live = np.flatnonzero(mx > 0)
    if len(dead) == 0:
        return layers, {"layer": i, "recycled": 0}
    W, b = layers[i]; Wn, bn = layers[i + 1]
    W, b, Wn = W.copy(), b.copy(), Wn.copy()
    donors = rng.choice(live, len(dead), replace=len(dead) > len(live))
    for d, src in zip(dead, donors):
        alpha = rng.uniform(0.25, 0.75)
        W[d], b[d] = W[src], b[src]
        Wn[:, d] = Wn[:, src] * (1 - alpha)
        Wn[:, src] = Wn[:, src] * alpha
    out = list(layers)
    out[i] = (W, b); out[i + 1] = (Wn, bn)
    return out, {"layer": i, "recycled": int(len(dead)), "dead_neurons": dead.tolist()}


@torch.no_grad()
def layer_moments(layers, i, a, b, o, batch=65536):
    """Exact mean and covariance of hidden layer i's post-ReLU activations over the given problems."""
    Ws = [(torch.from_numpy(W).double().to(DEVICE), torch.from_numpy(bb).double().to(DEVICE)) for W, bb in layers]
    n = layers[i][0].shape[0]
    s1 = torch.zeros(n, dtype=torch.float64, device=DEVICE)
    s2 = torch.zeros(n, n, dtype=torch.float64, device=DEVICE)
    for s in range(0, len(a), batch):
        h = torch.from_numpy(encode_inputs(a[s:s + batch], b[s:s + batch], o[s:s + batch])).double().to(DEVICE)
        for li in range(i + 1):
            h = torch.relu(h @ Ws[li][0].T + Ws[li][1])
        s1 += h.sum(0); s2 += h.T @ h
    N = len(a)
    mu = s1 / N
    cov = s2 / N - torch.outer(mu, mu)
    return mu.cpu().numpy(), cov.cpu().numpy()


def deepen(layers, i, dom, width, rng, tol=1e-9):
    """
    Insert a principal-direction split layer after hidden layer i, then clone it up to `width`.

    Only the r directions in which h actually varies over the domain are used
    (P: r x n, orthonormal rows). On the domain, h = P^T P h + c with the constant
    c = (I - P^T P) mu, so the next layer becomes
        W_next P^T [I, -I]   with bias   b_next + W_next c.
    """
    mu, cov = layer_moments(layers, i, *dom)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = np.clip(evals[order], 0, None), evecs[:, order]
    r = int((evals > tol * evals[0]).sum())
    P = evecs[:, :r].T                                         # r x n
    n = P.shape[1]
    W_new = np.concatenate([P, -P], 0)                         # 2r x n
    b_new = np.zeros(2 * r)
    D = P.T @ np.concatenate([np.eye(r), -np.eye(r)], 1)       # n x 2r
    c = mu - P.T @ (P @ mu)
    Wn, bn = layers[i + 1]
    out = list(layers)
    out[i + 1:i + 2] = [(W_new, b_new), (Wn @ D, bn + Wn @ c)]
    var = evals / evals.sum()
    info = {"after_layer": i, "rank_used": r, "of_dims": n, "split_width": 2 * r,
            "variance_top10": var[:10].round(4).tolist(),
            "dims_for_99pct_variance": int(np.searchsorted(np.cumsum(var), 0.99) + 1)}
    if width and width > 2 * r:
        out, _ = widen(out, i + 1, width, rng)
        info["cloned_to"] = width
    return out, info


def widen(layers, i, m, rng):
    """Net2WiderNet with random unequal outgoing splits."""
    W, b = layers[i]; Wn, bn = layers[i + 1]
    n = W.shape[0]
    g = np.concatenate([np.arange(n), rng.choice(n, m - n, replace=m - n > n)])
    counts = np.bincount(g, minlength=n)
    frac = np.empty(m)
    for j in range(n):
        idx = np.flatnonzero(g == j)
        frac[idx] = rng.dirichlet(np.full(len(idx), 4.0)) if counts[j] > 1 else 1.0
    out = list(layers)
    out[i] = (W[g], b[g])
    out[i + 1] = (Wn[:, g] * frac[None, :], bn)
    return out, {"layer": i, "from": n, "to": m}


RECIPES = {
    #            steps applied in order: (op, layer index, arg)
    "deeper":    [("recycle", 1, None), ("deepen", 0, 1024), ("deepen", 2, 1024)],
    "wider":     [("recycle", 1, None), ("widen", 0, 1024), ("widen", 1, 1024)],
    "deep_wide": [("recycle", 1, None), ("deepen", 0, 1024), ("deepen", 2, 1024),
                  ("widen", 0, 1024), ("widen", 2, 1024)],
}


def build(small_layers, recipe, seed=0):
    rng = np.random.default_rng(seed)
    dom = domain()
    layers, log = small_layers, []
    for op, i, arg in RECIPES[recipe]:
        if op == "recycle":
            layers, info = recycle_dead(layers, i, dom, rng)
        elif op == "deepen":
            layers, info = deepen(layers, i, dom, arg, rng)
        else:
            layers, info = widen(layers, i, arg, rng)
        info["op"] = op
        log.append(info)
        print(f"  {op:8s} -> hidden {[W.shape[0] for W, _ in layers[:-1]]}")
    return layers, log


# ----------------------------------------------------------------------------- verification
@torch.no_grad()
def verify(small, big, batch=65536):
    """Compare the two models on every valid problem."""
    a, b, o = domain()
    small = small.to(DEVICE); big = big.to(DEVICE)
    max_diff, same, correct_s, correct_b = 0.0, 0, 0, 0
    for s in range(0, len(a), batch):
        x = torch.from_numpy(encode_inputs(a[s:s + batch], b[s:s + batch], o[s:s + batch])).to(DEVICE)
        ls, lb = small(x), big(x)
        max_diff = max(max_diff, (ls - lb).abs().max().item())
        ps, pb = small.predict(x), big.predict(x)
        same += (ps == pb).all(1).sum().item()
        t = compute(a[s:s + batch], b[s:s + batch], o[s:s + batch])
        correct_s += (decode_targets(ps.cpu().numpy()) == t).sum()
        correct_b += (decode_targets(pb.cpu().numpy()) == t).sum()
    n = len(a)
    return {"problems": n, "identical_answers": same, "identical_fraction": same / n,
            "max_abs_logit_diff": max_diff, "small_correct": int(correct_s), "big_correct": int(correct_b)}


def weight_stats(model):
    ws = [l.weight.detach().cpu().numpy() for l in [*model.layers, model.readout]]
    total = sum(w.size for w in ws)
    zeros = sum((np.abs(w) < 1e-12).sum() for w in ws)
    return {"hidden": list(model.hidden), "parameters": sum(p.numel() for p in model.parameters()),
            "weights": int(total), "zero_weights": int(zeros), "zero_fraction": zeros / total}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", choices=list(RECIPES), default="deep_wide")
    p.add_argument("--all", action="store_true", help="build every recipe")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    small, _ = load_checkpoint(os.path.join(ROOT, "checkpoints", "calculator.pth"))
    small_layers = to_layers(small)
    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    summary = {"small": weight_stats(small)}
    for recipe in (RECIPES if args.all else [args.recipe]):
        print(f"\n=== {recipe}")
        layers, log = build(small_layers, recipe, args.seed)
        big = to_model(layers)
        v = verify(small, big)
        ws = weight_stats(big)
        print(f"  hidden {ws['hidden']} | {ws['parameters']:,} params | zero weights {ws['zero_fraction']:.4%}")
        print(f"  identical answers on {v['identical_answers']:,}/{v['problems']:,} problems "
              f"({v['identical_fraction']:.6%}) | max |logit diff| {v['max_abs_logit_diff']:.2e} | "
              f"correct: small {v['small_correct']:,}, big {v['big_correct']:,}")
        save_checkpoint(big.cpu(), os.path.join(HERE, "checkpoints", f"{recipe}.pth"), recipe=recipe, steps=log)
        summary[recipe] = {"steps": log, "weights": ws, "verification": v}
    with open(os.path.join(HERE, "results", "expansion_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))


if __name__ == "__main__":
    main()
