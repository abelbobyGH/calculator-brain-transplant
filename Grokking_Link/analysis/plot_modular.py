"""Figures for Step 1-2 (reads checkpoints/modular/history.json and results/modular_metrics.json)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CKPT_DIR, FIG_DIR, P, RES_DIR, list_checkpoints, load_modular, make_dataset  # noqa: E402

H = json.load(open(os.path.join(CKPT_DIR, "history.json")))
M = json.load(open(os.path.join(RES_DIR, "modular_metrics.json")))
R = M["checkpoints"]
ep = np.array([r["epoch"] for r in R])
key = M["key_freqs"]
hep, hva = np.array(H["epoch"]), np.array(H["val_acc"])
g0 = int(hep[np.argmax(hva > 0.35)])     # grokking starts: validation leaves its plateau
g1 = int(hep[np.argmax(hva > 0.95)])     # grokking done
PH = dict(g0=g0, g1=g1)


def phases(ax):
    ax.axvspan(0, g0, color="#f4d6d6", alpha=.5, lw=0)
    ax.axvspan(g0, g1, color="#fff0c0", alpha=.7, lw=0)
    ax.axvspan(g1, hep[-1], color="#d8eedc", alpha=.5, lw=0)


def label_phases(ax, y=0.965):
    for x, t in [(g0 / 2, "memorising"), ((g0 + g1) / 2, "grokking"), ((g1 + hep[-1]) / 2, "clean-up")]:
        ax.text(x, y, t, transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="#555")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=130)
    plt.close(fig)
    print("wrote", name)


# 1. grokking curve
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
phases(ax[0]); label_phases(ax[0])
ax[0].plot(hep, H["train_acc"], label="train (40% of pairs)")
ax[0].plot(hep, H["val_acc"], label="validation (60% never seen)")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("accuracy"); ax[0].legend(loc="center right")
ax[0].set_title("a + b mod 97: the model groks")
phases(ax[1]); label_phases(ax[1])
ax[1].semilogy(hep, H["train_loss"], label="train loss")
ax[1].semilogy(hep, H["val_loss"], label="validation loss")
ax2 = ax[1].twinx(); ax2.plot(hep, H["weight_norm"], "k--", lw=1, label="weight norm"); ax2.set_ylabel("weight norm (dashed)")
ax[1].set_xlabel("epoch"); ax[1].legend(loc="upper right"); ax[1].set_title("loss and total weight size")
save(fig, "mod_1_grokking_curve.png")

# 2. embedding spectrum over training
fn = np.array([r["embed_freq_norms"] for r in R])          # (ckpt, 48)
fn2 = fn ** 2 / (fn ** 2).sum(1, keepdims=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.6, 1]})
im = ax[0].imshow(fn2.T, aspect="auto", origin="lower", cmap="magma",
                  extent=[0, len(ep), 0.5, 48.5])
ticks = np.linspace(0, len(ep) - 1, 8).astype(int)
ax[0].set_xticks(ticks + .5); ax[0].set_xticklabels(ep[ticks])
ax[0].set_xlabel("checkpoint (epoch)"); ax[0].set_ylabel("frequency k  (w = 2πk/97)")
ax[0].set_title(f"share of the number embedding at each frequency\nkey frequencies at the end: k = {key}")
fig.colorbar(im, ax=ax[0])
phases(ax[1]); label_phases(ax[1])
ax[1].plot(ep, [r["embed_key_share"] for r in R], "o-", ms=3, label=f"share in key freqs {key}")
ax[1].plot(ep, [r["embed_top_share"] for r in R], "s-", ms=3, label=f"share in top-{len(key)} freqs (any)")
ax[1].axhline(len(key) / 48, color="gray", ls=":", label="no structure (uniform)")
ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1.05); ax[1].legend(fontsize=8); ax[1].set_title("embedding becomes a few clocks")
save(fig, "mod_2_embedding_fourier.png")

# 3. probes
r2k = np.array([r["probe_r2_key"] for r in R]).clip(0)     # (ckpt, key, 3)
r2c = np.array([r["probe_r2_control"] for r in R]).clip(0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
phases(ax[0]); label_phases(ax[0])
for i, k in enumerate(key):
    ax[0].plot(ep, r2k[:, i, 2], "o-", ms=3, label=f"cos/sin(w·(a+b)), k={k}")
ax[0].plot(ep, r2c[:, :, 2].mean(1), "k:", label="cos/sin(w·(a+b)), control k (mean)")
ax[0].plot(ep, r2k[:, :, 0:2].mean((1, 2)), "--", color="C7", label="cos/sin(w·a), w·b, key k (mean)")
ax[0].plot(ep, r2c[:, :, 0:2].mean((1, 2)), ":", color="C7", label="cos/sin(w·a), w·b, control k (mean)")
ax[0].set_ylim(0, 1.02); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("probe R² on held-out pairs")
ax[0].legend(fontsize=7); ax[0].set_title("linear probes on the answer-position activation")
phases(ax[1]); label_phases(ax[1])
ax[1].plot(ep, [r["probe_sum_acc"] for r in R], "o-", ms=3, label="linear probe for (a+b) mod 97")
ax[1].plot(ep, [r["val_acc"] for r in R], "k--", lw=1, label="model's own validation accuracy")
ax[1].plot(ep, [r["acc_key_only"] for r in R], "s-", ms=3, label="model, embedding = key freqs ONLY")
ax[1].plot(ep, [r["acc_key_removed"] for r in R], "^-", ms=3, label="model, key freqs REMOVED")
ax[1].set_ylim(0, 1.02); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy (all 9,409 pairs)")
ax[1].legend(fontsize=7); ax[1].set_title("decoding the answer, and ablating the clock")
save(fig, "mod_3_probes_ablation.png")

# 4. SAE
S = [(r["epoch"], r["sae"]) for r in R if "sae" in r]
se = np.array([e for e, _ in S])
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
phases(ax[0]); label_phases(ax[0])
ax[0].plot(se, [s["dep_sum_mean"] for _, s in S], "o-", label="feature explained by the answer (a+b) mod 97")
ax[0].plot(se, [(s["dep_a_mean"] + s["dep_b_mean"]) / 2 for _, s in S], "s-", label="feature explained by a (or b) alone")
ax[0].plot(se, [s["frac_answer_features"] for _, s in S], "^-", label="features >90% explained by the answer")
ax[0].plot(se, [s["dir_purity_mean"] for _, s in S], "d-", label="clock purity of the direction it reads")
ax[0].set_ylim(0, 1.02); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
ax[0].set_title("what the sparse-autoencoder features encode")
ax[1].plot(se, [s["n_live"] for _, s in S], "o-", label="live features (of 512)")
ax[1].plot(se, [s["l0"] for _, s in S], "s-", label="features active per input (L0)")
ax1b = ax[1].twinx(); ax1b.plot(se, [s["fvu"] for _, s in S], "k--"); ax1b.set_ylabel("variance unexplained (dashed)")
ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=7); ax[1].set_title("SAE size and fit")
last = S[-1][1]
bk, pu = np.array(last["dir_best_k"]), np.array(last["dir_purity"])
ax[2].hist(bk[pu > .5], bins=np.arange(.5, 49.5), color="C2")
for k in key:
    ax[2].axvline(k, color="r", ls=":", lw=1)
ax[2].set_xlabel("frequency k"); ax[2].set_ylabel("SAE features (direction purity > 50%)")
ax[2].set_title(f"final SAE (epoch {S[-1][0]}): clock read by each feature\n(red lines = key frequencies)", fontsize=10)
save(fig, "mod_4_sae.png")

# 5. 2-D Fourier picture of the answer-position activation: memorising vs grokked
x, y, _, _ = make_dataset()
ck = dict(list_checkpoints())
pick = [min(ck, key=lambda c: abs(c - e)) for e in (200, g0, g1, int(hep[-1]))]
fig, ax = plt.subplots(1, len(pick), figsize=(4 * len(pick), 4))
for a_, e in zip(ax, pick):
    m, _ = load_modular(ck[e])
    with torch.no_grad():
        _, acts = m(x, return_acts=True)
    A = acts["final"].numpy().reshape(P, P, -1)
    A = A - A.mean((0, 1))
    pw = (np.abs(np.fft.fft2(A, axes=(0, 1))) ** 2).sum(2)
    pw = np.fft.fftshift(pw)
    a_.imshow(np.log10(pw + 1e-9), cmap="viridis", extent=[-48.5, 48.5, -48.5, 48.5], origin="lower")
    a_.set_title(f"epoch {e}"); a_.set_xlabel("frequency in b"); a_.set_ylabel("frequency in a")
fig.suptitle("Power of the answer-position activation over the (a, b) grid, log scale "
             "(bright spots on the diagonals = functions of a+b at a few frequencies)")
save(fig, "mod_5_activation_fourier2d.png")

json.dump(PH, open(os.path.join(RES_DIR, "modular_phases.json"), "w"))
print("phases:", PH)
