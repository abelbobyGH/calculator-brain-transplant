"""
Probe 4 - Causal tests: do the carry/borrow neurons actually CAUSE the answer?

Correlation is not causation, so for each carry/borrow variable we take the k
neurons most correlated with it (per layer) and intervene:

  Ablation : replace those k neurons by their mean activation (information removed).
             Compare the accuracy drop with ablating k RANDOM neurons.
  Injection: on problems where the variable is 0, overwrite the k neurons with their
             mean value on problems where it is 1. If they really encode "carry",
             the model should now answer  true + shift  (e.g. +100 for a tens carry).
  Removal  : the reverse; on problems where it is 1, write the "0" mean.
             Expect  true - shift.

Subtraction tests use only problems with a >= b, where a borrow from the tens
column lowers the answer by 10 (and from the hundreds column by 100).
Outputs figures/p4_*.png and results/p4_ablation_patching.json
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (FIG_DIR, VARIABLE_SHIFT, compute, correlations, decode_logits,
                    load_model, probe_set, record, run_patched, save_json, variables)

KS = [1, 3, 10, 30, 100]
N_RANDOM = 5


def main():
    model = load_model()
    a, b, o = probe_set()
    R = record(model, a, b, o)
    V = variables(a, b, o)
    true = compute(a, b, o)
    rng = np.random.default_rng(0)
    out = {}

    fig, axes = plt.subplots(2, len(VARIABLE_SHIFT), figsize=(4.2 * len(VARIABLE_SHIFT), 8), sharey="row")
    for col, (name, shift) in enumerate(VARIABLE_SHIFT.items()):
        var = V[name]
        rows = ~np.isnan(var)
        if name.startswith("sub"):
            rows &= a >= b
        A, B, O, T, v = a[rows], b[rows], o[rows], true[rows], var[rows].astype(bool)
        out[name] = {}
        for layer_i, layer in ((1, "h1"), (2, "h2")):
            H = R[layer][rows]
            r = np.nan_to_num(correlations(R[layer], var))
            order = np.argsort(-np.abs(r))
            mean_all, mean1, mean0 = H.mean(0), H[v].mean(0), H[~v].mean(0)
            res = {"k": KS, "ablate_acc": [], "random_ablate_acc": [], "inject": [], "remove": []}
            for k in KS:
                idx = order[:k]
                pred = decode_logits(run_patched(model, A, B, O, layer_i, idx, mean_all[idx]))
                res["ablate_acc"].append(float((pred == T).mean()))
                rand = []
                for _ in range(N_RANDOM):
                    ridx = rng.choice(H.shape[1], k, replace=False)
                    rp = decode_logits(run_patched(model, A, B, O, layer_i, ridx, mean_all[ridx]))
                    rand.append((rp == T).mean())
                res["random_ablate_acc"].append(float(np.mean(rand)))
                pi = decode_logits(run_patched(model, A[~v], B[~v], O[~v], layer_i, idx, mean1[idx]))
                res["inject"].append(float((pi == T[~v] + shift).mean()))
                pr = decode_logits(run_patched(model, A[v], B[v], O[v], layer_i, idx, mean0[idx]))
                res["remove"].append(float((pr == T[v] - shift).mean()))
            out[name][layer] = res
            print(f"{name:28s} L{layer_i} | k={KS} | ablate acc {np.round(res['ablate_acc'], 3).tolist()} "
                  f"(random {np.round(res['random_ablate_acc'], 3).tolist()}) | inject {np.round(res['inject'], 3).tolist()} "
                  f"| remove {np.round(res['remove'], 3).tolist()}")

            ls = "-" if layer_i == 2 else "--"
            ax = axes[0, col]
            ax.plot(KS, res["ablate_acc"], ls, marker="o", color="#d62728", label=f"top-k L{layer_i}")
            ax.plot(KS, res["random_ablate_acc"], ls, marker="x", color="#7f7f7f", label=f"random-k L{layer_i}")
            ax = axes[1, col]
            ax.plot(KS, res["inject"], ls, marker="o", color="#e6550d", label=f"inject L{layer_i}")
            ax.plot(KS, res["remove"], ls, marker="s", color="#3182bd", label=f"remove L{layer_i}")
        axes[0, col].set_title(f"{name}\n(shift {shift:+d})", fontsize=9)
        for row in range(2):
            axes[row, col].set_xscale("log"); axes[row, col].set_xlabel("k neurons")
            axes[row, col].set_ylim(-0.02, 1.02)
    axes[0, 0].set_ylabel("exact accuracy after mean-ablation")
    axes[1, 0].set_ylabel("fraction of answers shifted exactly")
    axes[0, 0].legend(fontsize=7); axes[1, 0].legend(fontsize=7)
    fig.suptitle("Probe 4: ablation (top) and carry/borrow injection & removal (bottom)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(f"{FIG_DIR}/p4_ablation_patching.png", dpi=130)
    save_json("p4_ablation_patching.json", out)
    print("\nSaved figures/p4_ablation_patching.png and results/p4_ablation_patching.json")


if __name__ == "__main__":
    main()
