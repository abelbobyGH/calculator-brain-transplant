"""
Probe 2 - Which neurons encode carries / borrows / sign, and WHY do they fire?

1. For every interpretable variable (see common.variables) we correlate it with
   every neuron in both hidden layers (within that operator's problems).
2. For the strongest neuron of key variables we draw a "neuron card":
     * activation histogram split by the variable (0 vs 1)
     * mean activation over a 2-D grid of the digits that should matter
       (e.g. units-column sum vs tens-column sum for addition carries)
     * for layer-1 neurons, the full input-weight table. Because the input is
       one-hot, a layer-1 pre-activation is EXACTLY
           bias + W[a_hundreds digit] + W[a_tens digit] + W[a_units digit]
                + W[b_hundreds] + W[b_tens] + W[b_units] + W[operator]
       so this table is a complete explanation of why the neuron fires.
Outputs figures/p2_*.png and results/p2_variable_neurons.json
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (FIG_DIR, OPS, correlations, digits3, load_model, probe_set,
                    record, save_json, variables)

KEY = [
    ("add: carry out of units", "h1"),
    ("add: carry out of tens", "h1"),
    ("add: carry out of tens", "h2"),
    ("sub: borrow from tens", "h1"),
    ("sub: result negative (a < b)", "h1"),
    ("mul: units x units >= 10", "h2"),
]
SLOTS = ["a hundreds", "a tens", "a units", "b hundreds", "b tens", "b units"]


def grid_for(var_name, a, b):
    """Two digit-derived axes on which the variable's decision boundary is visible."""
    a2, a1, a0 = digits3(a); b2, b1, b0 = digits3(b)
    if var_name.startswith("add"):
        return a0 + b0, a1 + b1, "units column sum (a_u + b_u)", "tens column sum (a_t + b_t)", 19, 19, 0
    if "negative" in var_name:
        return a // 50, b // 50, "a // 50", "b // 50", 20, 20, 0
    if var_name.startswith("sub"):
        return a0 - b0 + 9, a1 - b1 + 9, "a_u - b_u (+9)", "a_t - b_t (+9)", 19, 19, 0
    return a0, b0, "a units digit", "b units digit", 10, 10, 0


def neuron_card(ax_row, var_name, layer, j, H, V, a, b, o, model, corr, H1):
    op_k = {"add": 0, "sub": 1, "mul": 2}[var_name[:3]]
    m = o == op_k
    act = H[m, j]; v = V[var_name][m]
    op = OPS[op_k]

    # 1) histogram
    ax = ax_row[0]
    bins = np.linspace(0, max(act.max(), 1e-3), 40)
    ax.hist(act[v == 0], bins=bins, alpha=0.6, label=f"{var_name.split(': ')[1]} = 0", color="#888888")
    ax.hist(act[v == 1], bins=bins, alpha=0.6, label="= 1", color="#e6550d")
    ax.set_yscale("log")
    ax.set_title(f"L{layer[-1]} N{j}  (r = {corr:+.2f})\nactivation on '{op}' problems", fontsize=9)
    ax.legend(fontsize=7)

    # 2) mean activation on a 2-D digit grid
    ax = ax_row[1]
    gx, gy, xl, yl, nx, ny, _ = grid_for(var_name, a[m], b[m])
    s = np.zeros((ny, nx)); c = np.zeros((ny, nx))
    np.add.at(s, (gy, gx), act); np.add.at(c, (gy, gx), 1)
    im = ax.imshow(np.where(c > 0, s / np.maximum(c, 1), np.nan), origin="lower", cmap="viridis", aspect="auto")
    ax.set_xlabel(xl, fontsize=8); ax.set_ylabel(yl, fontsize=8)
    ax.set_title("mean activation", fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.04)

    # 3) input-weight table (layer 1 only) or top layer-1 inputs (layer 2)
    ax = ax_row[2]
    if layer == "h1":
        W = model.layers[0].weight[j].detach().cpu().numpy()
        bias = model.layers[0].bias[j].item()
        table = W[:60].reshape(6, 10)
        lim = np.abs(table).max()
        ax.imshow(table, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_yticks(range(6)); ax.set_yticklabels(SLOTS, fontsize=7)
        ax.set_xticks(range(10)); ax.set_xlabel("digit value", fontsize=8)
        ops_w = ", ".join(f"{o_}:{w:+.2f}" for o_, w in zip(OPS, W[60:]))
        ax.set_title(f"input weights (bias {bias:+.2f}; op {ops_w})", fontsize=8)
        for r in range(6):
            for cdx in range(10):
                ax.text(cdx, r, f"{table[r, cdx]:.1f}", ha="center", va="center", fontsize=5.5)
    else:
        # Which layer-1 neurons drive it: weight x (mean L1 activation when var=1 minus when var=0)
        W2 = model.layers[1].weight[j].detach().cpu().numpy()
        contrib = W2 * (H1[m][v == 1].mean(0) - H1[m][v == 0].mean(0))
        top = np.argsort(-np.abs(contrib))[:10]
        ax.barh([f"L1 N{i}" for i in top], contrib[top],
                color=["#e6550d" if c > 0 else "#3182bd" for c in contrib[top]])
        ax.invert_yaxis()
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("contribution to this neuron's response to the variable", fontsize=8)
        ax.set_title("top layer-1 inputs (orange pushes it on, blue off)", fontsize=9)


def main():
    model = load_model()
    a, b, o = probe_set()
    R = record(model, a, b, o)
    V = variables(a, b, o)

    summary = {}
    corr_table = np.zeros((len(V), 2))
    for vi, (name, var) in enumerate(V.items()):
        summary[name] = {}
        for li, layer in enumerate(["h1", "h2"]):
            r = correlations(R[layer], var)
            r = np.nan_to_num(r)
            top = np.argsort(-np.abs(r))[:5]
            m = ~np.isnan(var)
            fire = R[layer][m][:, top] > 0
            vv = var[m].astype(bool)
            summary[name][layer] = [
                {"neuron": int(j), "corr": float(r[j]),
                 "fires_when_1": float(fire[vv, t].mean()), "fires_when_0": float(fire[~vv, t].mean())}
                for t, j in enumerate(top)]
            corr_table[vi, li] = np.abs(r).max()
        best = summary[name]
        print(f"{name:38s} L1 best N{best['h1'][0]['neuron']:<3d} r={best['h1'][0]['corr']:+.2f} | "
              f"L2 best N{best['h2'][0]['neuron']:<3d} r={best['h2'][0]['corr']:+.2f} "
              f"(fires {best['h2'][0]['fires_when_1']:.0%} when 1, {best['h2'][0]['fires_when_0']:.0%} when 0)")

    # Figure A: strongest single-neuron correlation per variable per layer
    fig, ax = plt.subplots(figsize=(9, 6))
    names = list(V)
    y = np.arange(len(names))
    ax.barh(y - 0.2, corr_table[:, 0], 0.4, label="layer 1", color="#6baed6")
    ax.barh(y + 0.2, corr_table[:, 1], 0.4, label="layer 2", color="#08519c")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlabel("|correlation| of the single best neuron"); ax.set_xlim(0, 1)
    ax.set_title("Probe 2: how strongly one neuron tracks each variable")
    ax.legend(); fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/p2_best_neuron_per_variable.png", dpi=130)

    # Figure B: neuron cards
    fig, axes = plt.subplots(len(KEY), 3, figsize=(17, 4.2 * len(KEY)),
                             gridspec_kw={"width_ratios": [1, 1, 1.6]})
    for row, (name, layer) in enumerate(KEY):
        best = summary[name][layer][0]
        neuron_card(axes[row], name, layer, best["neuron"], R[layer], V, a, b, o, model, best["corr"], R["h1"])
        axes[row, 0].set_ylabel(name, fontsize=9, fontweight="bold")
    fig.suptitle("Probe 2: neuron cards - what each neuron responds to and why", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(f"{FIG_DIR}/p2_neuron_cards.png", dpi=110)

    # layer-2 neurons: which layer-1 neurons feed them most (weight x mean activation difference)
    W2 = model.layers[1].weight.detach().cpu().numpy()
    for name, layer in KEY:
        if layer != "h2":
            continue
        j = summary[name][layer][0]["neuron"]
        var = V[name]; m = ~np.isnan(var); vv = var[m].astype(bool)
        dh1 = R["h1"][m][vv].mean(0) - R["h1"][m][~vv].mean(0)
        contrib = W2[j] * dh1
        top = np.argsort(-np.abs(contrib))[:8]
        summary[name]["h2_top_inputs"] = [{"l1_neuron": int(i), "contribution": float(contrib[i])} for i in top]

    save_json("p2_variable_neurons.json", summary)
    print("\nSaved figures/p2_best_neuron_per_variable.png, figures/p2_neuron_cards.png, results/p2_variable_neurons.json")


if __name__ == "__main__":
    main()
