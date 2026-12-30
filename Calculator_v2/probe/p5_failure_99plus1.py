"""
Probe 5 - Why does the model answer 99 + 1 = 0?

1. Confidence margins on ALL 2,000,000 +/- problems. For each answer digit,
   margin = logit(correct digit) - max logit(other digits). A problem's margin
   is its weakest digit. Low margin = nearly wrong. Are the near-failures
   dominated by carry/borrow chains?
2. The 20 errors of the under-trained epoch-67 checkpoint: same pattern?
3. 99 + 1 itself: compare it with structurally identical problems that the
   model gets right (units carry rippling through a tens column that sums
   to 9, hundreds column sum 0, true hundreds digit 1).
4. Which layer-2 neurons are missing? Direct contribution of each layer-2
   neuron to the hundreds-digit decision (logit '1' - logit '0'), 99+1 vs the
   correct look-alikes. Then patch the k most-deficient neurons with their
   look-alike mean: does 99 + 1 become 100?
Outputs figures/p5_*.png and results/p5_failure.json
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (FIG_DIR, ROOT, all_problems, compute, decode_logits, digits3,
                    load_model, record, run_patched, save_json)
from dataset import encode_targets

HUNDREDS = 1   # answer digits are [thousands, hundreds, tens, units]


def margins(logits, targets):
    sign = logits[:, :2]; dig = logits[:, 2:].reshape(len(logits), 4, 10)
    def m(lg, t):
        corr = np.take_along_axis(lg, t[:, None], 1)[:, 0]
        other = lg.copy(); np.put_along_axis(other, t[:, None], -np.inf, 1)
        return corr - other.max(1)
    cols = [m(sign, targets[:, 0])] + [m(dig[:, i], targets[:, 1 + i]) for i in range(4)]
    return np.stack(cols, 1)


def chain_length(a, b, op):
    """How many 9-columns (add) / equal-columns (sub) a carry/borrow ripples through."""
    a2, a1, a0 = digits3(a); b2, b1, b0 = digits3(b)
    if op == "+":
        c1 = a0 + b0 >= 10
        return (c1 & (a1 + b1 == 9)).astype(int) + (c1 & (a1 + b1 == 9) & (a2 + b2 == 9)).astype(int)
    big, small = np.maximum(a, b), np.minimum(a, b)
    g2, g1, g0 = digits3(big); s2, s1, s0 = digits3(small)
    br1 = g0 < s0
    return (br1 & (g1 == s1)).astype(int) + (br1 & (g1 == s1) & (g2 == s2)).astype(int)


def propagate_cols(a, b, op):
    """Columns (units, tens) where the output depends delicately on an incoming carry/borrow:
    column sum == 9 for '+', equal digits for '-' (on |a - b|). Counted whether or not a carry arrives."""
    a2, a1, a0 = digits3(a); b2, b1, b0 = digits3(b)
    if op == "+":
        return (a0 + b0 == 9).astype(int) + (a1 + b1 == 9).astype(int)
    big, small = np.maximum(a, b), np.minimum(a, b)
    g2, g1, g0 = digits3(big); s2, s1, s0 = digits3(small)
    return (g0 == s0).astype(int) + (g1 == s1).astype(int)


def logits_of(model, a, b, o):
    """Logits only (no stored activations) - keeps 1M-problem passes small in memory."""
    return run_patched(model, a, b, o, 1, [], [])


def main():
    model = load_model()
    out = {}

    # ---------- 1. margins on every +/- problem
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for k, op in enumerate("+-"):
        a, b = all_problems(op); o = np.full(len(a), k)
        M = margins(logits_of(model, a, b, o), encode_targets(compute(a, b, o)))
        worst = M.min(1)
        ch = chain_length(a, b, op)
        pc = propagate_cols(a, b, op)
        order = np.argsort(worst)
        bottom = order[:200]
        out[f"margins_{op}"] = {
            "base_rate_chain": float((ch > 0).mean()),
            "bottom200_chain": float((ch[bottom] > 0).mean()),
            "bottom200_weakest_digit": np.bincount(M[bottom].argmin(1), minlength=5).tolist(),
            "median_margin_by_chain_length": {int(c): float(np.median(worst[ch == c])) for c in np.unique(ch)},
            "base_rate_propagate": float((pc > 0).mean()),
            "bottom200_propagate": float((pc[bottom] > 0).mean()),
            "median_margin_by_propagate_cols": {int(c): float(np.median(worst[pc == c])) for c in np.unique(pc)},
            "lowest10": [(int(a[i]), op, int(b[i]), float(worst[i])) for i in order[:10]],
        }
        print(f"'{op}': chains are {(ch > 0).mean():.1%} of all problems but "
              f"{(ch[bottom] > 0).mean():.0%} of the 200 least-confident; "
              f"median margin by chain length {out[f'margins_{op}']['median_margin_by_chain_length']}")
        print(f"     columns summing to 9 / equal digits: {(pc > 0).mean():.1%} of all problems but "
              f"{(pc[bottom] > 0).mean():.0%} of the 200 least-confident; median margin by count "
              f"{ {k_: round(v, 2) for k_, v in out[f'margins_{op}']['median_margin_by_propagate_cols'].items()} }")
        print(f"     least confident: {out[f'margins_{op}']['lowest10'][:5]}")
        ax = axes[k]
        for c, col in zip(np.unique(pc), ["#7f7f7f", "#e6550d", "#a50f15"]):
            ax.hist(worst[pc == c], bins=100, alpha=0.6, density=True, color=col,
                    label=f"{c} column(s) {'summing to 9' if op == '+' else 'with equal digits'}")
        ax.axvline(0, color="k", lw=1)
        ax.set_xlabel("confidence margin of weakest digit (< 0 = wrong)")
        ax.set_title(f"'{op}': all 1,000,000 problems"); ax.legend()

    # ---------- 2. the 20 epoch-67 errors
    path = os.path.join(ROOT, "results", "v2_epoch67_errors.csv")
    if os.path.exists(path):
        rows = list(csv.DictReader(open(path)))
        ea = np.array([int(r["a"]) for r in rows]); eb = np.array([int(r["b"]) for r in rows])
        eo = [r["op"] for r in rows]
        chains = [int(chain_length(ea[i:i + 1], eb[i:i + 1], eo[i])[0]) for i in range(len(rows))]
        props = [int(propagate_cols(ea[i:i + 1], eb[i:i + 1], eo[i])[0]) for i in range(len(rows))]
        out["epoch67_errors"] = {"n": len(rows), "n_with_chain": int(sum(c > 0 for c in chains)),
                                 "n_with_propagate_column": int(sum(c > 0 for c in props)),
                                 "wrong_digit": [r["wrong_positions(sign,th,h,t,u)"] for r in rows]}
        print(f"epoch-67 errors: {sum(c > 0 for c in chains)}/{len(rows)} contain a rippling carry/borrow; "
              f"{sum(c > 0 for c in props)}/{len(rows)} contain a column summing to 9 / with equal digits")

    # ---------- 3. 99 + 1 versus its correct look-alikes
    a, b = all_problems("+")
    a2, a1, a0 = digits3(a); b2, b1, b0 = digits3(b)
    look = (a0 + b0 >= 10) & (a1 + b1 == 9) & (a2 + b2 == 0)       # true hundreds digit = 1 only via the chain
    o = np.zeros(look.sum(), dtype=int)
    LA, LB = a[look], b[look]
    R = record(model, LA, LB, o)
    hund = R["logits"][:, 2:].reshape(-1, 4, 10)[:, HUNDREDS]
    gap = hund[:, 1] - hund[:, 0]            # > 0 means the model chooses '1' over '0'
    target = (LA == 99) & (LB == 1)
    ok = (decode_logits(R["logits"]) == LA + LB) & ~target
    print(f"\n{look.sum()} look-alike problems (carry must ripple through a 9 to make the hundreds digit 1); "
          f"{(~ok & ~target).sum()} other wrong")
    print(f"99+1 hundreds logit gap (1 vs 0): {gap[target][0]:+.2f}; look-alikes median {np.median(gap[ok]):+.2f}, "
          f"min {gap[ok].min():+.2f}")
    us = (LA % 10) + (LB % 10)
    out["lookalikes"] = {
        "n": int(look.sum()), "gap_99plus1": float(gap[target][0]),
        "gap_median_correct": float(np.median(gap[ok])),
        "median_gap_by_units_sum": {int(s): float(np.median(gap[us == s])) for s in np.unique(us)},
        "weakest5": [(int(LA[i]), int(LB[i]), float(gap[i])) for i in np.argsort(gap)[:5]],
    }
    print("median gap by units-column sum:", {k: round(v, 2) for k, v in out["lookalikes"]["median_gap_by_units_sum"].items()})
    print("weakest look-alikes:", out["lookalikes"]["weakest5"])

    ax = axes[2]
    sc = ax.scatter(us + np.random.default_rng(0).uniform(-0.25, 0.25, len(us)), gap, s=6, c=LA // 10 % 10, cmap="tab10")
    ax.scatter(us[target], gap[target], s=120, marker="*", color="red", label="99 + 1")
    ax.axhline(0, color="k", lw=1)
    ax.set_xlabel("units column sum (10 = weakest possible carry)")
    ax.set_ylabel("hundreds digit: logit '1' - logit '0'")
    ax.set_title("look-alikes of 99 + 1 (colour = tens digit of a)"); ax.legend()
    plt.colorbar(sc, ax=ax, fraction=0.04)
    fig.suptitle("Probe 5: the least confident answers have columns summing to 9 (+) or equal digits (-)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(f"{FIG_DIR}/p5_margins_and_lookalikes.png", dpi=130)

    # ---------- 4. neuron-level deficit and repair
    W = model.readout.weight.detach().cpu().numpy()
    rows_1 = 2 + HUNDREDS * 10 + 1; rows_0 = 2 + HUNDREDS * 10 + 0
    wdiff = W[rows_1] - W[rows_0]                      # how each L2 neuron votes for '1' over '0'
    contrib = R["h2"] * wdiff                            # (n_lookalikes, 512)
    deficit = contrib[ok].mean(0) - contrib[target][0]  # > 0: neuron votes less for '1' in 99+1 than usual
    order = np.argsort(-deficit)
    h_mean_ok = R["h2"][ok].mean(0)
    repair = []
    for k in [1, 2, 3, 5, 10, 20]:
        idx = order[:k]
        lg = run_patched(model, np.array([99]), np.array([1]), np.array([0]), 2, idx, h_mean_ok[idx])
        repair.append({"k": k, "answer": int(decode_logits(lg)[0])})
    out["deficit_neurons"] = [{"neuron": int(j), "deficit": float(deficit[j]),
                               "act_99plus1": float(R["h2"][target][0, j]), "act_lookalike_mean": float(h_mean_ok[j])}
                              for j in order[:10]]
    out["repair"] = repair
    print("\nlayer-2 neurons voting least for the carry in 99+1:")
    for d in out["deficit_neurons"][:6]:
        print(f"  N{d['neuron']:<3d} deficit {d['deficit']:+.2f}  activation {d['act_99plus1']:.2f} (look-alikes {d['act_lookalike_mean']:.2f})")
    print("repair by patching k neurons to look-alike mean:", [(r["k"], r["answer"]) for r in repair])

    # What do the most-deficient neurons normally do? Firing rate per operator on the probe set.
    from common import probe_set
    pa, pb, po = probe_set()
    PH = record(model, pa, pb, po)["h2"]
    for d in out["deficit_neurons"][:3]:
        j = d["neuron"]
        d["firing_rate_per_op"] = {op: float((PH[po == k, j] > 0).mean()) for k, op in enumerate("+-*")}
        d["readout_hundreds_0_vs_1"] = [float(W[rows_0, j]), float(W[rows_1, j])]
        print(f"  N{j}: fires on {d['firing_rate_per_op']} of problems; readout weight hundreds '0' "
              f"{W[rows_0, j]:+.2f}, '1' {W[rows_1, j]:+.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    top = order[:15]
    axes[0].bar(range(15), contrib[ok].mean(0)[top], color="#9ecae1", label="correct look-alikes (mean)")
    axes[0].bar(range(15), contrib[target][0][top], width=0.5, color="#d62728", label="99 + 1")
    axes[0].set_xticks(range(15)); axes[0].set_xticklabels([f"N{j}" for j in top], rotation=60)
    axes[0].set_ylabel("vote for hundreds digit '1' over '0'")
    axes[0].set_title("Layer-2 neurons that vote differently in 99 + 1 than in its look-alikes"); axes[0].legend()
    total_ok = contrib[ok].sum(1); total_t = contrib[target][0].sum()
    axes[1].hist(total_ok, bins=60, color="#9ecae1", label="correct look-alikes")
    axes[1].axvline(total_t, color="#d62728", lw=2, label="99 + 1")
    axes[1].set_xlabel("total layer-2 vote for '1' over '0' (excluding bias)")
    axes[1].set_title("99 + 1 has the weakest carry vote of all its look-alikes"); axes[1].legend()
    fig.tight_layout()
    fig.savefig(f"{FIG_DIR}/p5_99plus1_neurons.png", dpi=130)
    save_json("p5_failure.json", out)
    print("\nSaved figures/p5_margins_and_lookalikes.png, figures/p5_99plus1_neurons.png, results/p5_failure.json")


if __name__ == "__main__":
    main()
