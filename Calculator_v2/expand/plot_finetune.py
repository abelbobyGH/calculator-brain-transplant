"""Plot the fine-tuning experiment: python plot_finetune.py [history json]"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "finetune_history_all_seed0.json")
H = json.load(open(path))
STYLE = {"small_continued": ("#7f7f7f", "-"), "wider_warm": ("#6baed6", "-"),
         "deep_wide_warm": ("#08519c", "-"), "deep_wide_scratch": ("#d62728", "--")}

fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))
panels = [("new_heldout", "NEW task, held-out problems"), ("new_train", "NEW task, training problems"),
          ("old_val_+", "OLD task: addition (val)"), ("old_val_*", "OLD task: times table")]
for ax, (key, title) in zip(axes, panels):
    for name, rows in H.items():
        c, ls = STYLE.get(name, ("k", "-"))
        ax.plot([r["epoch"] for r in rows], [r[key] for r in rows], ls, color=c, lw=2, label=name)
    ax.set_title(title); ax.set_xlabel("fine-tuning epoch"); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.3)
axes[0].set_ylabel("exact accuracy"); axes[0].legend(fontsize=8)
fig.suptitle("Learning 3-digit x 1-digit multiplication: small model vs expanded (warm start) vs from scratch")
fig.tight_layout(rect=[0, 0, 1, 0.92])
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
fig.savefig(os.path.join(HERE, "figures", "finetune_curves.png"), dpi=130)
print("saved figures/finetune_curves.png")
