"""
Probe 3 - Where in the network does each variable become linearly readable?

For every variable we train a logistic-regression probe on
    input (63 one-hot dims)  ->  layer 1 (512)  ->  layer 2 (512)
using only that operator's problems (80% train / 20% held-out), and report
BALANCED accuracy (mean of per-class accuracy, so 50% = chance even for rare
variables such as chained carries).

If a variable is not linearly readable from the input but is from layer 1 or 2,
the network has COMPUTED it.
Outputs figures/p3_linear_probes.png and results/p3_linear_probes.json
"""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import FIG_DIR, encode_inputs, load_model, probe_set, record, save_json, variables

warnings.filterwarnings("ignore")
STAGES = ["input", "layer 1", "layer 2"]


def probe(X, y, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    return balanced_accuracy_score(yte, clf.predict(sc.transform(Xte)))


def main():
    model = load_model()
    a, b, o = probe_set(n_per_op=30_000)
    R = record(model, a, b, o)
    feats = {"input": encode_inputs(a, b, o), "layer 1": R["h1"], "layer 2": R["h2"]}
    V = variables(a, b, o)

    res = {}
    for name, var in V.items():
        m = ~np.isnan(var)
        y = var[m].astype(int)
        res[name] = {s: float(probe(feats[s][m], y)) for s in STAGES}
        print(f"{name:38s} " + "  ".join(f"{s} {res[name][s]:.1%}" for s in STAGES))

    fig, ax = plt.subplots(figsize=(11, 6.5))
    names = list(res)
    y = np.arange(len(names))
    colors = ["#c6dbef", "#6baed6", "#08519c"]
    for i, s in enumerate(STAGES):
        ax.barh(y + (i - 1) * 0.27, [res[n][s] for n in names], 0.27, label=s, color=colors[i])
    ax.axvline(0.5, color="k", ls="--", lw=0.8)
    ax.text(0.505, len(names) - 0.4, "chance", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=9); ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("held-out balanced accuracy of a linear probe")
    ax.set_title("Probe 3: where each variable becomes linearly readable")
    ax.legend(loc="lower right"); fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/p3_linear_probes.png", dpi=130)
    save_json("p3_linear_probes.json", res)
    print("\nSaved figures/p3_linear_probes.png and results/p3_linear_probes.json")


if __name__ == "__main__":
    main()
