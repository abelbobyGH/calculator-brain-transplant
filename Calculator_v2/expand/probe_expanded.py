"""
Probe the expanded models.

1. Firing statistics of every hidden layer of each model (small, deeper, wider,
   deep_wide): dead neurons and mean neurons firing per problem. Zero padding
   would show up here as dead neurons.
2. Meaning of the inserted layers. Their neurons are the +/- halves of the
   principal directions of the small model's layers, so we correlate the top
   principal components with the interpretable variables from Step 2.
Outputs figures/expanded_firing.png, figures/principal_directions.png, results/probe_expanded.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "probe"))
from common import (DEVICE, OPS, correlations, load_checkpoint, probe_set, record,  # noqa: E402
                    variables)

MODELS = {
    "small (512x2)": os.path.join(os.path.dirname(HERE), "checkpoints", "calculator.pth"),
    "deeper": os.path.join(HERE, "checkpoints", "deeper.pth"),
    "wider": os.path.join(HERE, "checkpoints", "wider.pth"),
    "deep_wide": os.path.join(HERE, "checkpoints", "deep_wide.pth"),
}


def main():
    os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    a, b, o = probe_set()
    V = variables(a, b, o)
    for k, op in enumerate(OPS):
        V[f"operator is '{op}'"] = (o == k).astype(np.float32)
    out = {"firing": {}, "principal_directions": {}}

    fig, axes = plt.subplots(1, len(MODELS), figsize=(5 * len(MODELS), 4.2), sharey=True)
    for ax, (name, path) in zip(axes, MODELS.items()):
        model, _ = load_checkpoint(path)
        R = record(model.to(DEVICE), a, b, o)
        layers = [k for k in R if k.startswith("h")]
        stats = []
        for L in layers:
            fires = R[L] > 0
            stats.append({"layer": L, "width": int(fires.shape[1]), "dead": int((~fires.any(0)).sum()),
                          "mean_firing_per_problem": float(fires.sum(1).mean()),
                          "mean_firing_fraction": float(fires.mean())})
        out["firing"][name] = stats
        print(f"{name:14s} " + " | ".join(f"{s['layer']} w{s['width']} dead {s['dead']} fire {s['mean_firing_fraction']:.0%}"
                                        for s in stats))
        x = np.arange(len(stats))
        ax.bar(x, [s["mean_firing_fraction"] for s in stats], color="#6baed6", label="mean fraction firing")
        ax.bar(x, [s["dead"] / s["width"] for s in stats], color="#d62728", label="fraction dead")
        ax.set_xticks(x); ax.set_xticklabels([f"L{i + 1}\n{s['width']}" for i, s in enumerate(stats)])
        ax.set_title(name); ax.set_ylim(0, 1)
        if name.startswith("small"):
            small_R = R
    axes[0].legend(fontsize=8)
    fig.suptitle("Neuron activity in the small and expanded models (dead = never fires on the probe set)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(HERE, "figures", "expanded_firing.png"), dpi=130)

    # principal directions of the small model's layers = what the inserted neurons encode
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, L in zip(axes, ["h1", "h2"]):
        H = small_R[L].astype(np.float64)
        Hc = H - H.mean(0)
        _, s, Vt = np.linalg.svd(Hc, full_matrices=False)
        var = s ** 2 / (s ** 2).sum()
        scores = Hc @ Vt[:8].T
        names = list(V)
        C = np.array([[np.nan_to_num(correlations(scores[:, [p]], V[n]))[0] for n in names] for p in range(8)])
        out["principal_directions"][L] = [
            {"pc": p + 1, "variance": float(var[p]),
             "best_variables": [(names[j], float(C[p, j])) for j in np.argsort(-np.abs(C[p]))[:3]]}
            for p in range(8)]
        for d in out["principal_directions"][L]:
            print(f"  small {L} PC{d['pc']} ({d['variance']:.1%} var): "
                  + ", ".join(f"{n} {c:+.2f}" for n, c in d["best_variables"]))
        im = ax.imshow(np.abs(C).T, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
        ax.set_xticks(range(8)); ax.set_xticklabels([f"PC{p + 1}\n{var[p]:.0%}" for p in range(8)], fontsize=8)
        ax.set_title(f"Layer {L[-1]}: |correlation| of principal directions with variables\n"
                     f"(each becomes 2 neurons of the inserted layer)", fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "figures", "principal_directions.png"), dpi=130)
    with open(os.path.join(HERE, "results", "probe_expanded.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
