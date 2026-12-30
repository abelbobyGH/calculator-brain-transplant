"""
Shared pieces for the Grokking_Link sub-project.

ModularTransformer is a PyTorch copy of the earlier TensorFlow model in
Models/PREVIOUS/Modular_Transformer/train_modular.py:

    tokens [a, b, '+']  (vocabulary 0..96 = numbers, 97 = the '+' token)
      -> token embedding + learned position embedding     (d_model = 128)
      -> LayerNorm -> 4-head self-attention -> add back (residual)
      -> LayerNorm -> read position 2 (the token after '+') -> Linear -> 97 logits

There is no MLP block: the only non-linear parts are the attention softmax and
the LayerNorms.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.dirname(HERE)
CALC_DIR = os.path.join(MODELS, "Calculator_v2")          # read-only: imported, never written
sys.path.insert(0, os.path.join(CALC_DIR, "bignum"))
from progress import Progress, fmt_time  # noqa: E402  (the existing progress-bar style)

P = 97
CKPT_DIR = os.path.join(HERE, "checkpoints", "modular")
FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
for d in (CKPT_DIR, FIG_DIR, RES_DIR):
    os.makedirs(d, exist_ok=True)


def make_dataset(p=P, train_frac=0.4, seed=42):
    """All p*p pairs, split 40% train / 60% validation with a fixed seed."""
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    a, b = a.ravel(), b.ravel()
    x = np.stack([a, b, np.full_like(a, p)], axis=1)
    y = (a + b) % p
    idx = np.random.default_rng(seed).permutation(len(x))
    n_tr = int(len(x) * train_frac)
    return (torch.tensor(x), torch.tensor(y), torch.tensor(idx[:n_tr]), torch.tensor(idx[n_tr:]))


class ModularTransformer(nn.Module):
    def __init__(self, p=P, d_model=128, n_heads=4):
        super().__init__()
        self.p = p
        self.tok = nn.Embedding(p + 1, d_model)
        self.pos = nn.Parameter(torch.randn(3, d_model) * 0.05)   # Keras 'random_normal' (std 0.05)
        self.ln_attn = nn.LayerNorm(d_model, eps=1e-3)               # Keras default eps
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_out = nn.LayerNorm(d_model, eps=1e-3)
        self.unembed = nn.Linear(d_model, p)

    def forward(self, x, return_acts=False):
        emb = self.tok(x) + self.pos                     # (N, 3, d)
        h = self.ln_attn(emb)
        attn_out, attn_w = self.attn(h, h, h, need_weights=return_acts, average_attn_weights=False)
        resid = emb + attn_out
        final = self.ln_out(resid)[:, 2]                 # (N, d) what the unembedding reads
        logits = self.unembed(final)
        if not return_acts:
            return logits
        return logits, {"embed": emb[:, 2], "attn_out": attn_out[:, 2], "resid": resid[:, 2],
                        "final": final, "attn_pattern": attn_w[:, :, 2]}  # pattern: (N, heads, 3)


def load_modular(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = ModularTransformer().to(device)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


def list_checkpoints():
    files = [f for f in os.listdir(CKPT_DIR) if f.startswith("epoch_") and f.endswith(".pth")]
    return sorted((int(f[6:-4]), os.path.join(CKPT_DIR, f)) for f in files)


def fourier_basis(p):
    """Rows: constant, then cos(2*pi*k*x/p), sin(2*pi*k*x/p) for k = 1..(p-1)/2, each unit-norm."""
    x = np.arange(p)
    rows, names = [np.ones(p)], ["const"]
    for k in range(1, p // 2 + 1):
        rows += [np.cos(2 * np.pi * k * x / p), np.sin(2 * np.pi * k * x / p)]
        names += [f"cos{k}", f"sin{k}"]
    B = np.stack(rows)
    B /= np.linalg.norm(B, axis=1, keepdims=True)
    return B, names
