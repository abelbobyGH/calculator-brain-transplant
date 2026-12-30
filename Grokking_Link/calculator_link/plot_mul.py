"""Figure for Step 3b: seen vs unseen multiplication accuracy over long training, per weight decay."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import FIG_DIR, RES_DIR  # noqa: E402

runs = {}
for f in sorted(glob.glob(os.path.join(os.path.dirname(HERE), "checkpoints", "mul_grok", "*_history.json"))):
    tag = os.path.basename(f)[:-len("_history.json")]
    if tag != "smoke":
        runs[tag] = json.load(open(f))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
summary = {}
for i, (tag, r) in enumerate(runs.items()):
    h = r["history"]
    s = [e["step"] for e in h]
    c = f"C{i}"
    wd = r["args"]["weight_decay"]
    ax[0].plot(s, [e["seen_exact"] for e in h], "--", color=c, label=f"wd {wd}: seen (trained) pairs")
    ax[0].plot(s, [e["unseen_exact"] for e in h], "-", color=c, label=f"wd {wd}: unseen pairs")
    for j, (nm, ls) in enumerate(zip(["thousands", "hundreds", "tens", "units"], ["-", "--", "-.", ":"])):
        ax[1].plot(s, [e["unseen_digit_acc"][j] for e in h], ls, color=c, label=f"wd {wd}: {nm}" if True else None)
    ax[2].plot(s, [e["weight_norm"] for e in h], color=c, label=f"wd {wd}")
    summary[tag] = {"weight_decay": wd, "steps": s[-1], "final_seen": h[-1]["seen_exact"],
                    "final_unseen": h[-1]["unseen_exact"], "best_unseen": max(e["unseen_exact"] for e in h),
                    "final_unseen_digit_acc": h[-1]["unseen_digit_acc"]}
ax[0].axhline(0.47, color="gray", ls=":", label="earlier calculator run, unseen (~47%)")
for a in ax:
    a.set_xscale("log"); a.set_xlabel("training step (full batch)")
ax[0].set_ylabel("exact accuracy"); ax[0].set_ylim(0, 1.02); ax[0].legend(fontsize=7)
ax[0].set_title("× hold-out: does the unseen curve jump (grok)?")
ax[1].set_ylabel("digit accuracy on unseen pairs"); ax[1].set_ylim(0, 1.02); ax[1].legend(fontsize=6, ncol=2)
ax[1].set_title("which answer digits generalise")
ax[2].set_ylabel("total weight norm"); ax[2].legend(fontsize=7); ax[2].set_title("weight norm")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "calc_mul_grokking.png"), dpi=130)
json.dump(summary, open(os.path.join(RES_DIR, "mul_grok_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
