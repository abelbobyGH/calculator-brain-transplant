"""
Step 3a: does the decimal calculator think of digits as a mod-10 clock?

Column addition is modular arithmetic: answer digit = (a_c + b_c + carry_in) mod 10.
The grokked modular transformer solved a + b mod 97 with "clocks" (cos/sin of
w*x). If the calculator did the same for mod 10, then for each answer column:

  1. the average hidden vector for each answer digit 0..9 (the 10 "centroids")
     would trace a circle: its Fourier spectrum over the digit axis would be
     concentrated on one or two frequencies k (k = 1..5 cycles per 10 digits),
     instead of flat (a one-hot-like "lookup" code: every digit its own direction)
     or dominated by k=1 with a 1/k^2 tail (a "ramp": digit as a number line);
  2. linear probes could read cos/sin(2*pi*k*digit/10) from the activations;
  3. the first-layer weights from an input digit's 10 one-hot units would look
     like cos/sin waves over the digit.

The same centroid-spectrum measurement is also run on the modular transformer
(mod 97) as a positive control.

Reads Calculator_v2/checkpoints/calculator.pth (read-only).
    python -u calculator_clock.py
Writes results/calculator_clock.json and figures/calc_*.png.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import CALC_DIR, FIG_DIR, P, RES_DIR, list_checkpoints, load_modular, make_dataset  # noqa: E402

sys.path.insert(0, CALC_DIR)
from dataset import compute, encode_inputs, to_digits  # noqa: E402
from model import load_checkpoint  # noqa: E402

COLS = ["thousands", "hundreds", "tens", "units"]
N = 200_000


def spectrum_shares(C, n):
    """C: (n classes, d) centroids (rows = class 0..n-1). Share of centroid variance
    at each frequency k = 1..n//2 of the class axis."""
    C = C - C.mean(0, keepdims=True)
    pw = (np.abs(np.fft.fft(C, axis=0)) ** 2).sum(1)      # (n,)
    shares = np.array([pw[k] + (pw[n - k] if n - k != k else 0) for k in range(1, n // 2 + 1)])
    return shares / shares.sum()


def reference_shares(n=10):
    onehot = spectrum_shares(np.eye(n), n)
    ramp = spectrum_shares(np.arange(n, dtype=float)[:, None], n)
    return onehot, ramp


def ridge_r2(X, Y, ntr):
    X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    W = np.linalg.solve(X1[:ntr].T @ X1[:ntr] + 1e-3 * np.eye(X1.shape[1]), X1[:ntr].T @ Y[:ntr])
    res = ((X1[ntr:] @ W - Y[ntr:]) ** 2).sum(0)
    tot = ((Y[ntr:] - Y[ntr:].mean(0)) ** 2).sum(0)
    return 1 - res / tot


def softmax_probe(X, y, ntr, n_cls, steps=400):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = torch.tensor(X, dtype=torch.float32, device=dev)
    y = torch.tensor(y, device=dev)
    mu, sd = X[:ntr].mean(0), X[:ntr].std(0) + 1e-6
    X = (X - mu) / sd
    lin = torch.nn.Linear(X.shape[1], n_cls).to(dev)
    opt = torch.optim.Adam(lin.parameters(), lr=0.02)
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(lin(X[:ntr]), y[:ntr])
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (lin(X[ntr:]).argmax(1) == y[ntr:]).float().mean().item()


def wave_targets(d, n=10):
    cols = []
    for k in range(1, n // 2 + 1):
        cols.append(np.cos(2 * np.pi * k * d / n))
        if 2 * k != n:
            cols.append(np.sin(2 * np.pi * k * d / n))
    return np.stack(cols, 1)


def wave_r2_by_k(X, d, ntr, n=10):
    r2 = ridge_r2(X, wave_targets(d, n), ntr)
    out, i = [], 0
    for k in range(1, n // 2 + 1):
        m = 1 if 2 * k == n else 2
        out.append(float(r2[i:i + m].mean())); i += m
    return out


def main():
    rng = np.random.default_rng(0)
    model, _ = load_checkpoint(os.path.join(CALC_DIR, "checkpoints", "calculator.pth"))
    onehot_ref, ramp_ref = reference_shares()
    res = {"reference": {"onehot": onehot_ref.tolist(), "ramp": ramp_ref.tolist()}, "ops": {}}

    for op_idx, op in [(0, "+"), (1, "-")]:
        a = rng.integers(0, 1000, N); b = rng.integers(0, 1000, N)
        x = torch.from_numpy(encode_inputs(a, b, np.full(N, op_idx)))
        with torch.no_grad():
            _, acts = model(x, return_acts=True)
        layers = {"input": x.numpy(), "h1": acts["h1"].numpy(), "h2": acts["h2"].numpy()}
        r = compute(a, b, np.full(N, op_idx))
        ans = to_digits(np.abs(r), 4)                        # (N, 4) thousands..units
        ad, bd = to_digits(a, 3), to_digits(b, 3)            # hundreds..units
        # raw column value before the mod: a_c +/- b_c +/- carry/borrow  (units, tens, hundreds)
        raw = {}
        carry = np.zeros(N, dtype=int)
        for j, c in zip([2, 1, 0], ["units", "tens", "hundreds"]):
            if op == "+":
                v = ad[:, j] + bd[:, j] + carry; carry = (v >= 10).astype(int); raw[c] = v          # 0..19
            else:
                v = ad[:, j] - bd[:, j] - carry; carry = (v < 0).astype(int); raw[c] = v + 10       # 0..19
        ntr = N // 2
        out = {}
        for ln, X in layers.items():
            Xl = X.astype(np.float64)
            per = {}
            for ci, c in enumerate(COLS):
                d = ans[:, ci]
                if len(np.unique(d)) < 10:          # thousands digit is only 0/1 for + and 0 for -
                    continue
                if op == "-" and c != "units":
                    # for a - b with a < b the model outputs |a - b|; digit is not a column-mod here
                    keep = r >= 0
                else:
                    keep = np.ones(N, bool)
                Xk, dk = Xl[keep], d[keep]
                C = np.stack([Xk[dk == v].mean(0) for v in range(10)])
                shares = spectrum_shares(C, 10)
                nt = len(dk) // 2
                entry = {"centroid_shares": shares.tolist(),
                         "wave_r2": wave_r2_by_k(Xk, dk, nt),
                         "digit_probe_acc": softmax_probe(Xk, dk, nt, 10)}
                if c in raw:
                    entry["raw_sum_probe_acc"] = softmax_probe(Xk, raw[c][keep], nt, 20)
                    # does the code separate digits that share the answer but differ in the raw sum
                    # (e.g. 3+4=7 vs 8+9=17 -> both answer 7)? centroid spectrum of the 20 raw values
                    C20 = np.stack([Xk[raw[c][keep] == v].mean(0) if (raw[c][keep] == v).any() else Xk.mean(0)
                                    for v in range(20)])
                    entry["raw20_shares"] = spectrum_shares(C20, 20).tolist()
                per[c] = entry
            out[ln] = per
        res["ops"][op] = out

        if op == "+":
            # PCA picture of the units-digit centroids
            fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
            for ax, ln in zip(axes, ["input", "h1", "h2"]):
                X = layers[ln].astype(np.float64)
                C = np.stack([X[ans[:, 3] == v].mean(0) for v in range(10)])
                Cc = C - C.mean(0)
                U, S, Vt = np.linalg.svd(Cc, full_matrices=False)
                Z = Cc @ Vt[:2].T
                ax.plot(*np.vstack([Z, Z[:1]]).T, "-", color="#bbb", zorder=1)
                ax.scatter(*Z.T, c=np.arange(10), cmap="twilight", s=120, zorder=2, edgecolor="k")
                for v in range(10):
                    ax.annotate(str(v), Z[v], ha="center", va="center", fontsize=8, color="w", weight="bold")
                ve = (S[:2] ** 2).sum() / (S ** 2).sum()
                ax.set_title(f"{ln}: units answer digit\n(top-2 PCs hold {ve:.0%} of centroid variance)")
                ax.set_xticks([]); ax.set_yticks([])
            fig.suptitle("Calculator, addition: average activation for each units answer digit 0-9 (grey line joins 0-1-...-9-0)")
            fig.tight_layout()
            fig.savefig(os.path.join(FIG_DIR, "calc_units_centroids_pca.png"), dpi=130)
            plt.close(fig)

    # first-layer weights as a function of the input digit (does each neuron see a wave?)
    W1 = model.layers[0].weight.detach().numpy()            # (512, 63)
    def best_share(V):                                       # V: (neurons, 10)
        V = V - V.mean(1, keepdims=True)
        pw = np.abs(np.fft.fft(V, axis=1)) ** 2
        sh = np.stack([pw[:, k] + (pw[:, 10 - k] if k != 5 else 0) for k in range(1, 6)], 1)
        sh = sh / (sh.sum(1, keepdims=True) + 1e-12)
        return sh.max(1), sh.argmax(1) + 1, sh
    blocks = {"a units": W1[:, 20:30], "b units": W1[:, 50:60], "a tens": W1[:, 10:20], "b tens": W1[:, 40:50]}
    rand = best_share(rng.standard_normal((100_000, 10)))[0]
    ramp_like = []
    wres = {"random_baseline_mean_best_share": float(rand.mean())}
    for name, V in blocks.items():
        bs, bk, sh = best_share(V)
        norm = np.linalg.norm(V - V.mean(1, keepdims=True), axis=1)
        big = norm > np.percentile(norm, 50)                # the half of neurons that care most
        # how ramp-like (monotone in the digit) is each neuron? R^2 of a straight line in d
        d = np.arange(10) - 4.5
        Vc = V - V.mean(1, keepdims=True)
        ramp_r2 = (Vc @ d) ** 2 / ((d @ d) * (Vc ** 2).sum(1) + 1e-12)
        wres[name] = {"mean_best_share": float(bs[big].mean()),
                      "best_k_counts": np.bincount(bk[big], minlength=6)[1:].tolist(),
                      "mean_share_by_k": sh[big].mean(0).tolist(),
                      "mean_ramp_r2": float(ramp_r2[big].mean())}
    res["first_layer_weights"] = wres

    # positive control: the grokked modular transformer, centroids of (a+b) mod 97
    ck = list_checkpoints()
    if ck:
        x, y, _, _ = make_dataset()
        ctrl = {}
        picks = dict([ck[0], *[c for c in ck if c[0] in (500, 900, 1000)], ck[-1]])
        for ep, path in picks.items():
            m, _ = load_modular(path)
            with torch.no_grad():
                _, acts = m(x, return_acts=True)
            X = acts["final"].numpy().astype(np.float64)
            C = np.stack([X[y.numpy() == v].mean(0) for v in range(P)])
            ctrl[ep] = spectrum_shares(C, P).tolist()
        res["modular_control_centroid_shares"] = ctrl

    with open(os.path.join(RES_DIR, "calculator_clock.json"), "w") as f:
        json.dump(res, f, indent=1)

    # summary figure: centroid spectra for each column / layer (addition)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    ks = np.arange(1, 6)
    for ax, ln in zip(axes, ["input", "h1", "h2"]):
        per = res["ops"]["+"][ln]
        w = 0.8 / (len(per) + 2)
        for i, (c, e) in enumerate(per.items()):
            ax.bar(ks + (i - 1) * w, e["centroid_shares"], w, label=f"{c} digit")
        ax.bar(ks + len(per) * w - w, onehot_ref, w, color="#999", label="one-hot reference")
        ax.bar(ks + (len(per) + 1) * w - w, ramp_ref, w, color="#333", label="ramp reference")
        ax.set_xticks(ks); ax.set_xlabel("frequency k (cycles per 10 digits)"); ax.set_title(ln)
    axes[0].set_ylabel("share of centroid variance"); axes[-1].legend(fontsize=7)
    fig.suptitle("Calculator, addition: Fourier spectrum of the 10 answer-digit centroids (a clock = one tall bar)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "calc_centroid_spectra.png"), dpi=130); plt.close(fig)
    print(json.dumps({op: {ln: {c: {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 4))
                                     for k, v in e.items() if k != "raw20_shares"}
                                for c, e in per.items()} for ln, per in o.items()} for op, o in res["ops"].items()},
                     indent=1))
    print(json.dumps(wres, indent=1))


if __name__ == "__main__":
    main()
