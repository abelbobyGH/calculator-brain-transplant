"""Combine fine-tuning results over seeds: python aggregate_seeds.py"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
finals = sorted(glob.glob(os.path.join(HERE, "results", "finetune_final_all_seed*.json")))
hists = sorted(glob.glob(os.path.join(HERE, "results", "finetune_history_all_seed*.json")))
F = [json.load(open(f)) for f in finals]
H = [json.load(open(f)) for f in hists]


def first(rows, t):
    return next((r["epoch"] for r in rows if r["new_heldout"] >= t), np.nan)


summary = {}
print(f"{len(F)} seeds\n")
print("| Condition | New task, held-out | Epochs to 90% held-out | Lowest old × accuracy during fine-tuning | Original task, all 2,010,000 | 99 + 1 | Train time |")
print("|---|---|---|---|---|---|---|")
for name in F[0]:
    held = np.array([f[name]["new_heldout"] for f in F])
    orig = np.array([f[name]["original_task_all_problems_exact"] for f in F])
    t90 = np.array([first(h[name], 0.9) for h in H], dtype=float)
    minmul = np.array([min(r["old_val_*"] for r in h[name][1:]) for h in H])
    secs = np.array([f[name]["train_seconds"] for f in F])
    fixed = sum(f[name]["99+1"] == 100 for f in F)
    summary[name] = {"seeds": len(F), "new_heldout": held.tolist(), "original_all": orig.tolist(),
                     "epochs_to_90": t90.tolist(), "min_old_mul": minmul.tolist(), "seconds": secs.tolist(),
                     "99plus1_fixed": int(fixed)}
    t90s = ", ".join("never" if np.isnan(x) else str(int(x)) for x in t90)
    print(f"| {name} | {held.mean():.1%} ± {held.std():.1%} | {t90s} | {minmul.mean():.0%} | "
          f"{orig.mean():.5%} | {fixed}/{len(F)} fixed | {secs.mean():.0f} s |")
with open(os.path.join(HERE, "results", "finetune_seeds_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
