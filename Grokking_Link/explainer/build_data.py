"""
Exports what the grokking explainer page needs into explainer/data/:
  grok_facts.js   : training curve, per-checkpoint metrics, calculator clock and x-run results
  grok_preds.js   : the model's answer to all 9,409 pairs at every saved checkpoint (uint8, base64)
  grok_clock.js   : each number's embedding projected on the final model's k=1, 9, 37 clock planes,
                    at every checkpoint (int8, base64)
  grok_weights.js : full weights of 4 checkpoints, so the page can run the real model (float32, base64)

    python explainer/build_data.py
"""
import base64
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from common import CALC_DIR, CKPT_DIR, P, RES_DIR, fourier_basis, list_checkpoints, load_modular, make_dataset  # noqa: E402

OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
CLOCKS = [1, 9, 37]
LIVE_EPOCHS = [300, 800, 950, 3000]


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def write_js(name, var, obj):
    with open(os.path.join(OUT, name), "w", encoding="utf8") as f:
        f.write(f"window.{var}=" + json.dumps(obj, separators=(",", ":")) + ";\n")
    print(f"wrote {name}: {os.path.getsize(os.path.join(OUT, name)) / 1e3:.0f} kB")


def r(x, n=4):
    return [round(float(v), n) for v in x] if hasattr(x, "__len__") else round(float(x), n)


def main():
    x, y, tr, va = make_dataset()
    ck = list_checkpoints()
    epochs = [e for e, _ in ck]
    is_train = np.zeros(P * P, np.uint8); is_train[tr.numpy()] = 1

    # ---- predictions + clock projections at every checkpoint
    B, _ = fourier_basis(P)
    final, _ = load_modular(ck[-1][1])
    Wf = final.tok.weight[:P].detach().numpy()
    planes = []
    for k in CLOCKS:
        c, s = B[2 * k - 1] @ Wf, B[2 * k] @ Wf
        u1 = c / np.linalg.norm(c); u2 = s - (s @ u1) * u1; u2 /= np.linalg.norm(u2)
        planes.append(np.stack([u1, u2], 1))
    preds = np.zeros((len(ck), P * P), np.uint8)
    clock = np.zeros((len(ck), len(CLOCKS), P, 2), np.int8)
    clock_scale, clock_fit = [], []
    xs = np.arange(P)
    for i, (e, path) in enumerate(ck):
        m, _ = load_modular(path)
        with torch.no_grad():
            preds[i] = m(x).argmax(1).numpy()
        W = m.tok.weight[:P].detach().numpy()
        W = W - W.mean(0)
        sc, fit = [], []
        for j, (k, pl) in enumerate(zip(CLOCKS, planes)):
            Z = W @ pl
            mx = np.abs(Z).max() + 1e-9
            clock[i, j] = np.round(Z / mx * 127).astype(np.int8)
            sc.append(float(np.sqrt((Z ** 2).sum(1).mean())))
            # how well do the points sit on the ideal clock: R^2 of Z from [cos(wx), sin(wx)]
            F = np.stack([np.cos(2 * np.pi * k * xs / P), np.sin(2 * np.pi * k * xs / P), np.ones(P)], 1)
            coef, *_ = np.linalg.lstsq(F, Z, rcond=None)
            fit.append(float(1 - ((F @ coef - Z) ** 2).sum() / ((Z - Z.mean(0)) ** 2).sum()))
        clock_scale.append(r(sc, 3)); clock_fit.append(r(fit, 3))
    write_js("grok_preds.js", "GROK_PREDS", {"epochs": epochs, "is_train": b64(is_train), "preds": b64(preds)})
    write_js("grok_clock.js", "GROK_CLOCK", {"clocks": CLOCKS, "xy": b64(clock), "scale": clock_scale, "fit": clock_fit})

    # ---- weights of a few checkpoints for the live model
    live = {}
    for e in LIVE_EPOCHS:
        m, _ = load_modular(dict(ck)[e])
        sd = m.state_dict()
        parts = ["tok.weight", "pos", "ln_attn.weight", "ln_attn.bias", "attn.in_proj_weight", "attn.in_proj_bias",
                 "attn.out_proj.weight", "attn.out_proj.bias", "ln_out.weight", "ln_out.bias", "unembed.weight", "unembed.bias"]
        flat = np.concatenate([sd[p].numpy().astype("<f4").ravel() for p in parts])
        test = [[3, 5], [50, 60], [96, 96], [12, 85]]
        with torch.no_grad():
            tl = m(torch.tensor([[a, b, P] for a, b in test])).numpy()
        live[e] = {"w": b64(flat), "shapes": [list(sd[p].shape) for p in parts], "names": parts,
                   "test": [{"a": a, "b": b, "logits": r(tl[i, :5], 4)} for i, (a, b) in enumerate(test)]}
    write_js("grok_weights.js", "GROK_WEIGHTS", {"basis": b64(B.astype("<f4")), "epochs": LIVE_EPOCHS, "models": live})

    # ---- facts: curves and metrics
    H = json.load(open(os.path.join(CKPT_DIR, "history.json")))
    M = json.load(open(os.path.join(RES_DIR, "modular_metrics.json")))
    PH = json.load(open(os.path.join(RES_DIR, "modular_phases.json")))
    key = M["key_freqs"]
    ckpts = []
    for c in M["checkpoints"]:
        fn = np.array(c["embed_freq_norms"]) ** 2
        rec = {"e": c["epoch"], "tr": r(c["train_acc"]), "va": r(c["val_acc"]),
               "spec": r(fn / fn.sum(), 4), "keyShare": r(c["embed_key_share"]),
               "keyOnly": r(c["acc_key_only"]), "keyRemoved": r(c["acc_key_removed"]),
               "r2sum": r(np.clip(np.array(c["probe_r2_key"])[:, 2], 0, 1), 3),
               "r2ctl": r(max(0, np.mean(np.array(c["probe_r2_control"])[:, 2])), 3),
               "sumProbe": r(c["probe_sum_acc"])}
        if "sae" in c:
            s = c["sae"]
            pu, bk = np.array(s["dir_purity"]), np.array(s["dir_best_k"])
            rec["sae"] = {"live": s["n_live"], "l0": r(s["l0"], 1), "fvu": r(s["fvu"]),
                          "pure": r(s["frac_dir_pure"]), "depSum": r(s["dep_sum_mean"]),
                          "depAB": r((s["dep_a_mean"] + s["dep_b_mean"]) / 2),
                          "kCounts": {str(k): int(((bk == k) & (pu > .5)).sum()) for k in range(1, 49) if ((bk == k) & (pu > .5)).any()}}
        ckpts.append(rec)
    hist = {"tr": r(H["train_acc"], 3), "va": r(H["val_acc"], 3), "wn": r(H["weight_norm"], 1)}

    # ---- calculator clock: centroid PCA pictures (addition), spectra, probes
    sys.path.insert(0, CALC_DIR)
    from dataset import compute, encode_inputs, to_digits
    from model import load_checkpoint
    calc, _ = load_checkpoint(os.path.join(CALC_DIR, "checkpoints", "calculator.pth"))
    rng = np.random.default_rng(0)
    n = 60_000
    a, b = rng.integers(0, 1000, n), rng.integers(0, 1000, n)
    with torch.no_grad():
        _, acts = calc(torch.from_numpy(encode_inputs(a, b, np.zeros(n, int))), return_acts=True)
    ans = to_digits(compute(a, b, np.zeros(n, int)), 4)
    pca = {}
    for ln in ["h1", "h2"]:
        X = acts[ln].numpy().astype(np.float64)
        for ci, col in [(3, "units"), (2, "tens"), (1, "hundreds")]:
            C = np.stack([X[ans[:, ci] == v].mean(0) for v in range(10)])
            Cc = C - C.mean(0)
            _, S, Vt = np.linalg.svd(Cc, full_matrices=False)
            Z = Cc @ Vt[:2].T
            Z /= np.abs(Z).max()
            pca[f"{ln}_{col}"] = {"xy": [r(z, 3) for z in Z], "var2": r((S[:2] ** 2).sum() / (S ** 2).sum(), 3)}
    CC = json.load(open(os.path.join(RES_DIR, "calculator_clock.json")))
    calc_out = {"pca": pca, "ref": {k: r(v, 3) for k, v in CC["reference"].items()},
                "spectra": {ln: {c: r(e["centroid_shares"], 3) for c, e in CC["ops"]["+"][ln].items()} for ln in ["h1", "h2"]},
                "waveR2": {ln: {c: r(np.clip(e["wave_r2"], 0, 1), 3) for c, e in CC["ops"]["+"][ln].items()} for ln in ["h1", "h2"]},
                "raw20k1": {ln: {c: r(e["raw20_shares"][0], 3) for c, e in CC["ops"]["+"][ln].items()} for ln in ["h1", "h2"]},
                "raw20k2": {ln: {c: r(e["raw20_shares"][1], 3) for c, e in CC["ops"]["+"][ln].items()} for ln in ["h1", "h2"]}}

    # ---- multiplication runs
    mul = {}
    for tag in ["wd0.1", "wd0.3", "wd1"]:
        Hm = json.load(open(os.path.join(ROOT, "checkpoints", "mul_grok", f"{tag}_history.json")))
        h = Hm["history"]
        idx = np.unique(np.geomspace(1, len(h), 160).astype(int) - 1)
        mul[tag] = {"wd": Hm["args"]["weight_decay"], "step": [h[i]["step"] for i in idx],
                    "seen": [r(h[i]["seen_exact"], 3) for i in idx], "unseen": [r(h[i]["unseen_exact"], 3) for i in idx],
                    "digits": r(h[-1]["unseen_digit_acc"], 3), "final": r(h[-1]["unseen_exact"]),
                    "finalSeen": r(h[-1]["seen_exact"])}

    write_js("grok_facts.js", "GROK", {"P": P, "key": key, "phases": PH, "hist": hist, "ckpts": ckpts,
                                       "calc": calc_out, "mul": mul})


if __name__ == "__main__":
    main()
