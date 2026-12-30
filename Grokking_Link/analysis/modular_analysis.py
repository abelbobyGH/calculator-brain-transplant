"""
Step 2: look inside the modular transformer at every saved checkpoint.

For each checkpoint we measure
  A. Fourier sparsity of the number embeddings: how much of the embedding is
     made of a few "clock" frequencies w_k = 2*pi*k/97 (Nanda et al. 2023).
  B. Embedding ablation: accuracy when the embedding is replaced by ONLY its
     key-frequency part (if the clock is what the model uses, accuracy stays).
  C. Linear probes on the activation the answer is read from ("final", the
     post-LayerNorm vector at position 2): R^2 for cos/sin(w a), cos/sin(w b),
     cos/sin(w (a+b)) at the key frequencies, plus control frequencies, and a
     linear (softmax) probe for (a+b) mod 97. Probes are fit on half of all
     9,409 pairs and scored on the other half.
  D. Clock purity of the activations: 2-D Fourier transform of each activation
     dimension over the 97x97 (a, b) grid; purity = share of its variance that
     sits on ONE frequency k. Random functions have purity ~0.1%.
  E. Sparse autoencoder (SAE) on the "final" activations (128 -> 512 features,
     L1 penalty 0.1, ~17 features active per input) at a subset of checkpoints.
     For every live feature: how much of it is a function of the answer
     (a+b) mod 97 (vs. of a or b alone), and the clock purity of the direction
     it reads (activations projected on its decoder vector) and which k.

    python -u modular_analysis.py
Writes results/modular_metrics.json (plotted by plot_modular.py).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import (P, RES_DIR, Progress, fmt_time, fourier_basis, list_checkpoints,  # noqa: E402
                    load_modular, make_dataset)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SAE_EPOCHS = {0, 50, 100, 200, 300, 400, 500, 600, 700, 800, 850, 900, 950, 1000, 1050, 1100,
              1200, 1500, 2000, 2500, 3000}
N_FREQ = P // 2   # 48 non-constant frequencies


# ---------------------------------------------------------------- Fourier helpers
B_FOURIER, _ = fourier_basis(P)              # (97, 97)


def embed_freq_norms(W_E):
    """W_E: (97, d) number embeddings -> (48,) norm of the cos+sin part at each frequency."""
    C = B_FOURIER @ W_E                      # (97, d) coefficients
    pw = (C ** 2).sum(1)
    return np.sqrt(pw[1::2] + pw[2::2])      # pairs (cos k, sin k), k = 1..48


def grid_purity(acts):
    """acts: (97*97, n) activations over the (a, b) grid (a major).
    Returns (purity (n,), best k (n,), freq-share (n, 48))."""
    A = acts.reshape(P, P, -1)
    A = A - A.mean((0, 1), keepdims=True)
    pw = np.abs(np.fft.fft2(A, axes=(0, 1))) ** 2          # (97, 97, n)
    total = pw.sum((0, 1)) + 1e-12
    share = np.zeros((N_FREQ, A.shape[2]))
    for k in range(1, N_FREQ + 1):
        idx = [0, k, P - k]
        share[k - 1] = pw[np.ix_(idx, idx)].sum((0, 1)) / total   # (0,0) is 0 after centring
    return share.max(0), share.argmax(0) + 1, share.T


# ---------------------------------------------------------------- probes
def ridge_r2(Xtr, Ytr, Xte, Yte, lam=1e-3):
    Xtr1 = torch.cat([Xtr, torch.ones(len(Xtr), 1, device=DEV)], 1)
    Xte1 = torch.cat([Xte, torch.ones(len(Xte), 1, device=DEV)], 1)
    W = torch.linalg.solve(Xtr1.T @ Xtr1 + lam * torch.eye(Xtr1.shape[1], device=DEV), Xtr1.T @ Ytr)
    res = ((Xte1 @ W - Yte) ** 2).sum(0)
    tot = ((Yte - Yte.mean(0)) ** 2).sum(0)
    return (1 - res / tot).clamp(min=-1).cpu().numpy()


def softmax_probe(Xtr, ytr, Xte, yte, steps=600):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], P).to(DEV)
    opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.cross_entropy(lin(Xtr), ytr)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (lin(Xte).argmax(1) == yte).float().mean().item()


def wave_targets(a, b, freqs):
    """(N, 6*len(freqs)) cos/sin of w*a, w*b, w*(a+b) for each frequency."""
    cols = []
    for k in freqs:
        w = 2 * np.pi * k / P
        for v in (a, b, a + b):
            cols += [np.cos(w * v), np.sin(w * v)]
    return torch.tensor(np.stack(cols, 1), dtype=torch.float32, device=DEV)


# ---------------------------------------------------------------- SAE
def train_sae(X, n_feat=512, l1=0.1, steps=4000, seed=0):
    """Standard ReLU SAE: f = relu(W_e (x - b_d) + b_e), x_hat = W_d f + b_d, decoder columns unit norm.
    X is scaled so the mean squared norm is 1 (scale-free L1)."""
    torch.manual_seed(seed)
    X = X / X.pow(2).sum(1).mean().sqrt()
    d = X.shape[1]
    W_d = torch.nn.Parameter(F.normalize(torch.randn(d, n_feat, device=DEV), dim=0))
    W_e = torch.nn.Parameter(W_d.detach().T.clone())
    b_e = torch.nn.Parameter(torch.zeros(n_feat, device=DEV))
    b_d = torch.nn.Parameter(X.mean(0).clone())
    opt = torch.optim.Adam([W_e, b_e, W_d, b_d], lr=1e-3)
    for _ in range(steps):
        idx = torch.randint(0, len(X), (1024,), device=DEV)
        x = X[idx]
        f = F.relu((x - b_d) @ W_e.T + b_e)
        xh = f @ W_d.T + b_d
        loss = (xh - x).pow(2).sum(1).mean() + l1 * (f * W_d.norm(dim=0)).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            W_d.data = F.normalize(W_d.data, dim=0)
    with torch.no_grad():
        f = F.relu((X - b_d) @ W_e.T + b_e)
        xh = f @ W_d.T + b_d
        fvu = ((xh - X).pow(2).sum() / (X - X.mean(0)).pow(2).sum()).item()
        l0 = (f > 0).float().sum(1).mean().item()
    return f.cpu().numpy(), fvu, l0, W_d.detach().cpu().numpy()


# ---------------------------------------------------------------- main
@torch.no_grad()
def get_acts(model, x):
    logits, acts = model(x, return_acts=True)
    return logits, acts


def main():
    t0 = time.time()
    x, y, tr, va = make_dataset()
    x, y = x.to(DEV), y.to(DEV)
    a, b = x[:, 0].cpu().numpy(), x[:, 1].cpu().numpy()
    ckpts = list_checkpoints()

    # key frequencies: from the final (grokked) checkpoint's embedding
    final_model, _ = load_modular(ckpts[-1][1], DEV)
    norms = embed_freq_norms(final_model.tok.weight[:P].detach().cpu().numpy())
    key = [int(k) + 1 for k in np.argsort(-norms) if norms[k] > 0.5 * norms.max()]
    key = sorted(key)
    control = [k for k in range(1, N_FREQ + 1) if k not in key][:: max(1, (N_FREQ - len(key)) // 6)][:6]
    print(f"key frequencies k (w = 2*pi*k/97): {key}; control frequencies: {control}")

    rng = np.random.default_rng(0)
    perm = rng.permutation(P * P)
    ptr, pte = torch.tensor(perm[: P * P // 2], device=DEV), torch.tensor(perm[P * P // 2:], device=DEV)
    T_key = wave_targets(a, b, key)
    T_ctl = wave_targets(a, b, control)

    out = {"key_freqs": key, "control_freqs": control, "checkpoints": []}
    bar = Progress(len(ckpts))
    for i, (ep, path) in enumerate(ckpts):
        m, _ = load_modular(path, DEV)
        logits, acts = get_acts(m, x)
        acc_tr = (logits[tr].argmax(1) == y[tr]).float().mean().item()
        acc_va = (logits[va].argmax(1) == y[va]).float().mean().item()
        W_E = m.tok.weight[:P].detach().cpu().numpy()
        fn = embed_freq_norms(W_E)
        frac_key = float((fn[[k - 1 for k in key]] ** 2).sum() / (fn ** 2).sum())
        # Gini-style sparsity of the embedding spectrum: share in the top-len(key) frequencies
        top_share = float(np.sort(fn ** 2)[::-1][: len(key)].sum() / (fn ** 2).sum())

        # B. keep only the key-frequency (and constant) part of the embedding
        rows = [0] + [r for k in key for r in (2 * k - 1, 2 * k)]
        Bk = torch.tensor(B_FOURIER[rows], dtype=torch.float32, device=DEV)
        W = m.tok.weight.data.clone()
        m.tok.weight.data[:P] = Bk.T @ (Bk @ W[:P])
        acc_keyonly = (m(x).argmax(1) == y).float().mean().item()
        Bc = torch.tensor(B_FOURIER[[r for r in range(P) if r not in rows]], dtype=torch.float32, device=DEV)
        m.tok.weight.data[:P] = Bc.T @ (Bc @ W[:P]) + Bk[:1].T @ (Bk[:1] @ W[:P])  # key freqs REMOVED, rest kept
        acc_keyremoved = (m(x).argmax(1) == y).float().mean().item()
        m.tok.weight.data.copy_(W)

        # C. probes on the final activation
        X = acts["final"]
        r2k = ridge_r2(X[ptr], T_key[ptr], X[pte], T_key[pte]).reshape(len(key), 3, 2).mean(2)  # (key, [a,b,a+b])
        r2c = ridge_r2(X[ptr], T_ctl[ptr], X[pte], T_ctl[pte]).reshape(len(control), 3, 2).mean(2)
        sum_acc = softmax_probe(X[ptr], y[ptr], X[pte], y[pte])
        # same probes one step earlier: the residual before the final LayerNorm
        r2k_res = ridge_r2(acts["resid"][ptr], T_key[ptr], acts["resid"][pte], T_key[pte]).reshape(len(key), 3, 2).mean(2)

        # D. clock purity of the raw activation dimensions
        Xn = X.cpu().numpy()
        pur, bestk, _ = grid_purity(Xn)
        var = Xn.var(0)
        rec = {"epoch": ep, "train_acc": acc_tr, "val_acc": acc_va,
               "embed_freq_norms": fn.tolist(), "embed_key_share": frac_key, "embed_top_share": top_share,
               "acc_key_only": acc_keyonly, "acc_key_removed": acc_keyremoved,
               "probe_r2_key": r2k.tolist(), "probe_r2_control": r2c.tolist(),
               "probe_r2_key_resid": r2k_res.tolist(), "probe_sum_acc": sum_acc,
               "neuron_purity_mean": float((pur * var).sum() / var.sum()),
               "neuron_on_key": float(var[np.isin(bestk, key)].sum() / var.sum())}

        # E. SAE
        if ep in SAE_EPOCHS:
            f, fvu, l0, W_dec = train_sae(X)
            live = f.max(0) > 1e-6
            fl = f[:, live]
            fvar = fl.var(0) + 1e-12
            # how much of each feature is explained by the answer s = (a+b) mod p, by a alone, by b alone
            def dep(lbl):
                M_ = np.zeros((P, fl.shape[1]))
                np.add.at(M_, lbl, fl)
                M_ /= np.bincount(lbl, minlength=P)[:, None]
                return M_[lbl].var(0) / fvar
            s_lbl = (a + b) % P
            dep_s, dep_a, dep_b = dep(s_lbl), dep(a), dep(b)
            # the direction each feature reads: project the activations on its decoder vector
            g = Xn @ W_dec[:, live]
            dp, dk, _ = grid_purity(g)
            w = fvar / fvar.sum()
            rec["sae"] = {"fvu": fvu, "l0": l0, "n_live": int(live.sum()),
                          "dep_sum": dep_s.tolist(), "dep_a": dep_a.tolist(), "dep_b": dep_b.tolist(),
                          "dir_purity": dp.tolist(), "dir_best_k": dk.tolist(), "var": fvar.tolist(),
                          "dep_sum_mean": float((dep_s * w).sum()), "dep_a_mean": float((dep_a * w).sum()),
                          "dep_b_mean": float((dep_b * w).sum()),
                          "frac_answer_features": float((dep_s > 0.9).mean()),
                          "dir_purity_mean": float((dp * w).sum()),
                          "frac_dir_pure": float((dp > 0.5).mean()),
                          "frac_dir_on_key": float(np.isin(dk[dp > 0.5], key).mean()) if (dp > 0.5).any() else 0.0}
        out["checkpoints"].append(rec)
        bar.draw(i + 1, "analysing checkpoints", f" | epoch {ep} val {acc_va:.1%}")
    bar.clear()
    with open(os.path.join(RES_DIR, "modular_metrics.json"), "w") as fh:
        json.dump(out, fh)
    print(f"analysed {len(ckpts)} checkpoints in {fmt_time(time.time() - t0)}")


if __name__ == "__main__":
    main()
