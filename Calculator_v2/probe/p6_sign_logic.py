"""
Probe 6 - How does the signed calculator handle negative numbers?

With signs, every problem reduces to an operation on the MAGNITUDES |a|, |b|:
    a + b : add magnitudes if the signs agree, otherwise subtract them
    a - b : subtract magnitudes if the signs agree, otherwise add them
    a * b : multiply magnitudes; result negative if exactly one is negative
So the model must compute "do the signs differ?", an XOR of its two sign
inputs, which a single linear layer cannot compute.

1. Linear probes (input -> each hidden layer) for the sign variables.
2. Best single neuron for each variable, and the sign-input weights of the
   strongest layer-1 XOR neuron (why it fires).
3. Circuit survival: do the Step 2 carry neurons of the original model still
   track carries after warm-start fine-tuning? (only for warm-started models)

    python p6_sign_logic.py --ckpt ../runs/signed/small_warm.pth
Outputs figures/p6_sign_logic_<name>.png and results/p6_sign_logic_<name>.json
"""
import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import (DEVICE, FIG_DIR, OPS, ROOT, all_problems, correlations, digits3,
                    encode_inputs, load_checkpoint, probe_set, record, save_json, variables)

warnings.filterwarnings("ignore")


def signed_probe_set(n_per_op=40_000, seed=7):
    rng = np.random.default_rng(seed)
    A, B, O = [], [], []
    for k, op in enumerate(OPS):
        a, b = all_problems(op, signed=True)
        idx = rng.choice(len(a), min(n_per_op, len(a)), replace=False)
        A.append(a[idx]); B.append(b[idx]); O.append(np.full(len(idx), k))
    return np.concatenate(A), np.concatenate(B), np.concatenate(O)


def sign_variables(a, b, o):
    na, nb = a < 0, b < 0
    differ = na != nb
    nan = np.full(len(a), np.nan)
    res = np.where(o == 0, a + b, np.where(o == 1, a - b, a * b))
    V = {
        "a is negative": na,
        "b is negative": nb,
        "signs differ (XOR)": differ,
        "+: magnitudes are subtracted": np.where(o == 0, differ, nan),
        "-: magnitudes are subtracted": np.where(o == 1, ~differ, nan),
        "|a| < |b|": np.abs(a) < np.abs(b),
        "result negative (+/-)": np.where(o < 2, res < 0, nan),
        "*: result negative": np.where(o == 2, res < 0, nan),
    }
    return {k: np.asarray(v, dtype=np.float32) for k, v in V.items()}


def lin_probe(X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0, stratify=y)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(Xte)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=os.path.join(ROOT, "runs", "signed", "small_warm.pth"))
    p.add_argument("--original", default=os.path.join(ROOT, "checkpoints", "calculator.pth"),
                   help="unsigned model it was warm-started from (for the circuit-survival test)")
    args = p.parse_args()
    name = os.path.splitext(os.path.basename(args.ckpt))[0]
    model, ck = load_checkpoint(args.ckpt)
    model = model.to(DEVICE)
    assert model.signed, "needs a model with sign inputs"

    a, b, o = signed_probe_set()
    R = record(model, a, b, o)
    layers = sorted(k for k in R if k.startswith("h"))
    V = sign_variables(a, b, o)
    feats = {"input": encode_inputs(a, b, o, signed=True), **{f"layer {L[1:]}": R[L] for L in layers}}
    out = {"checkpoint": args.ckpt, "linear_probes": {}, "best_neurons": {}}

    # 1. linear probes
    print(f"{'variable':32s} " + " ".join(f"{s:>9s}" for s in feats))
    for vn, var in V.items():
        m = ~np.isnan(var); y = var[m].astype(int)
        sub = np.random.default_rng(0).permutation(np.flatnonzero(m))[:30_000]
        msk = np.zeros(len(var), bool); msk[sub] = True
        y = var[msk].astype(int)
        out["linear_probes"][vn] = {s: float(lin_probe(X[msk], y)) for s, X in feats.items()}
        print(f"{vn:32s} " + " ".join(f"{v:9.1%}" for v in out["linear_probes"][vn].values()))

    # 2. best single neuron per variable per layer
    for vn, var in V.items():
        out["best_neurons"][vn] = {}
        for L in layers:
            r = np.nan_to_num(correlations(R[L], var))
            j = int(np.argmax(np.abs(r)))
            out["best_neurons"][vn][L] = {"neuron": j, "corr": float(r[j])}
    print("\nbest single neuron |r|:")
    for vn in V:
        print(f"  {vn:32s} " + "  ".join(f"{L}: N{d['neuron']} {d['corr']:+.2f}" for L, d in out["best_neurons"][vn].items()))

    # 3. circuit survival (warm-started from the unsigned model with the same hidden sizes)
    surv = None
    orig, _ = load_checkpoint(args.original)
    if tuple(orig.hidden) == tuple(model.hidden):
        orig = orig.to(DEVICE)
        pa, pb, po = probe_set()                       # non-negative problems (the original domain)
        Rn, Ro = record(model, pa, pb, po), record(orig, pa, pb, po)
        Vn = variables(pa, pb, po)
        surv = {}
        for vn in ["add: carry out of units", "add: carry out of tens", "add: carry out of hundreds",
                   "sub: result negative (a < b)"]:
            for L in ["h1", "h2"]:
                ro = np.nan_to_num(correlations(Ro[L], Vn[vn])); j = int(np.argmax(np.abs(ro)))
                rn = float(np.nan_to_num(correlations(Rn[L][:, [j]], Vn[vn]))[0])
                same_neuron_act = float(np.corrcoef(Ro[L][:, j], Rn[L][:, j])[0, 1])
                surv[f"{vn} | {L} N{j}"] = {"corr_before": float(ro[j]), "corr_after": rn,
                                            "activation_corr_before_vs_after": same_neuron_act}
        print("\ncircuit survival (same neuron, before -> after signed fine-tuning):")
        for k_, d in surv.items():
            print(f"  {k_:45s} r {d['corr_before']:+.2f} -> {d['corr_after']:+.2f} | "
                  f"activation pattern kept: {d['activation_corr_before_vs_after']:.2f}")
        out["circuit_survival"] = surv

    # figure: linear probes + XOR neuron
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    names = list(V); stages = list(feats); y = np.arange(len(names))
    colors = plt.cm.Blues(np.linspace(0.25, 0.95, len(stages)))
    w = 0.8 / len(stages)
    for i, s in enumerate(stages):
        ax.barh(y + (i - (len(stages) - 1) / 2) * w, [out["linear_probes"][n][s] for n in names], w,
                label=s, color=colors[i])
    ax.axvline(0.5, color="k", ls="--", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis(); ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("held-out balanced accuracy of a linear probe"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Where the sign logic becomes readable")

    ax = axes[1]
    j = out["best_neurons"]["signs differ (XOR)"]["h1"]["neuron"]
    act = R["h1"][:, j]
    cases = [("a>=0, b>=0", (a >= 0) & (b >= 0)), ("a<0, b>=0", (a < 0) & (b >= 0)),
             ("a>=0, b<0", (a >= 0) & (b < 0)), ("a<0, b<0", (a < 0) & (b < 0))]
    ax.bar([c for c, _ in cases], [(act[m] > 0).mean() for _, m in cases],
           color=["#7f7f7f", "#e6550d", "#e6550d", "#7f7f7f"])
    Wsign = model.layers[0].weight[j, 63:].detach().cpu().numpy()
    ax.set_ylabel("fraction of problems where it fires")
    ax.set_title(f"Layer-1 N{j}, the strongest XOR neuron (r = {out['best_neurons']['signs differ (XOR)']['h1']['corr']:+.2f})\n"
                 f"sign-input weights: a<0 {Wsign[0]:+.2f}, b<0 {Wsign[1]:+.2f}, bias {model.layers[0].bias[j].item():+.2f}",
                 fontsize=9)
    fig.suptitle(f"Probe 6: sign logic in {name}")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG_DIR, f"p6_sign_logic_{name}.png"), dpi=130)
    out["xor_neuron_h1"] = {"neuron": j, "sign_weights": Wsign.tolist(),
                            "firing_by_case": {c: float((act[m] > 0).mean()) for c, m in cases}}
    save_json(f"p6_sign_logic_{name}.json", out)
    print(f"\nSaved figures/p6_sign_logic_{name}.png and results/p6_sign_logic_{name}.json")


if __name__ == "__main__":
    main()
