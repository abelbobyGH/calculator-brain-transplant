"""
Probe 1 - Which neurons fire, and for which operator?

For every hidden neuron we measure its firing rate (fraction of problems where
its post-ReLU activation is > 0) separately for +, - and *.

  * dead neurons      : never fire on any probe problem
  * always-on neurons : fire on > 99% of problems of every operator
  * specialists       : fire on >= 20% of one operator's problems and < 1% of the others
Outputs figures/p1_*.png and results/p1_firing.json
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import FIG_DIR, OPS, OP_COLORS, load_model, probe_set, record, save_json

SPEC_ON, SPEC_OFF = 0.20, 0.01


def classify(rates):
    """rates: (3, n_neurons) firing rate per operator."""
    n = rates.shape[1]
    labels = np.array(["mixed"] * n, dtype=object)
    labels[(rates == 0).all(0)] = "dead"
    labels[(rates > 0.99).all(0)] = "always on"
    for k, op in enumerate(OPS):
        others = np.delete(rates, k, axis=0)
        labels[(rates[k] >= SPEC_ON) & (others < SPEC_OFF).all(0)] = f"{op} only"
    # neurons silent for exactly one operator but active for the other two
    for k, op in enumerate(OPS):
        others = np.delete(rates, k, axis=0)
        labels[(labels == "mixed") & (rates[k] < SPEC_OFF) & (others >= SPEC_ON).all(0)] = f"all but {op}"
    return labels


def main():
    model = load_model()
    a, b, o = probe_set()
    R = record(model, a, b, o)
    out = {"n_problems": {op: int((o == k).sum()) for k, op in enumerate(OPS)}, "layers": {}}

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for li, layer in enumerate(["h1", "h2"]):
        H = R[layer]
        fires = H > 0
        rates = np.stack([fires[o == k].mean(0) for k in range(3)])
        labels = classify(rates)
        cats, counts = np.unique(labels, return_counts=True)
        active_per_problem = {op: float(fires[o == k].sum(1).mean()) for k, op in enumerate(OPS)}
        out["layers"][layer] = {
            "categories": dict(zip(cats.tolist(), counts.tolist())),
            "mean_neurons_firing_per_problem": active_per_problem,
            "neurons": {cat: np.flatnonzero(labels == cat).tolist() for cat in cats if cat != "mixed"},
        }
        print(f"\nLayer {li + 1}: " + ", ".join(f"{c}={n}" for c, n in zip(cats, counts)))
        print("  mean neurons firing per problem: " + ", ".join(f"{op} {v:.0f}" for op, v in active_per_problem.items()))

        # (a) firing-rate heatmap, neurons sorted by preferred operator then rate
        ax = axes[li, 0]
        pref = rates.argmax(0)
        order = np.lexsort((-rates.max(0), pref))
        im = ax.imshow(rates[:, order], aspect="auto", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax.set_yticks(range(3)); ax.set_yticklabels([f"'{op}'" for op in OPS])
        ax.set_xlabel("neuron (sorted by preferred operator)")
        ax.set_title(f"Layer {li + 1}: firing rate per operator")
        plt.colorbar(im, ax=ax, fraction=0.03)

        # (b) category counts
        ax = axes[li, 1]
        order_c = ["dead", "always on", "+ only", "- only", "* only", "all but +", "all but -", "all but *", "mixed"]
        vals = [int((labels == c).sum()) for c in order_c]
        colors = ["#7f7f7f", "#000000", OP_COLORS["+"], OP_COLORS["-"], OP_COLORS["*"], "#9ecae1", "#fcae91", "#a1d99b", "#bcbd22"]
        ax.barh(order_c, vals, color=colors)
        for y, v in enumerate(vals):
            ax.text(v + 2, y, str(v), va="center")
        ax.invert_yaxis()
        ax.set_title(f"Layer {li + 1}: neuron categories (of {H.shape[1]})")

        # (c) how many neurons fire per problem, by operator
        ax = axes[li, 2]
        for k, op in enumerate(OPS):
            ax.hist(fires[o == k].sum(1), bins=40, alpha=0.6, color=OP_COLORS[op], label=f"'{op}'", density=True)
        ax.set_xlabel("number of neurons firing on one problem")
        ax.set_title(f"Layer {li + 1}: active neurons per problem")
        ax.legend()

    fig.suptitle("Probe 1: which neurons fire, and for which operator", fontsize=14)
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/p1_firing_overview.png", dpi=130)
    save_json("p1_firing.json", out)
    print(f"\nSaved figures/p1_firing_overview.png and results/p1_firing.json")


if __name__ == "__main__":
    main()
