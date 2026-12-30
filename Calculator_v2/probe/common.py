"""
Shared probing utilities for Calculator_v2.

* load_model()            - trained DigitCalculator on GPU if available
* probe_set()             - fixed sample of problems: 50k +, 50k -, all 10k *
* variables(a, b, op)     - human-interpretable ground-truth variables (carries, borrows, ...)
* record(model, a, b, op) - every hidden activation (pre-ReLU and post-ReLU) as numpy
* run_patched(...)        - forward pass with chosen hidden neurons overwritten (ablation / patching)
* decode_logits(logits)   - logits -> integer answers
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from dataset import OPS, all_problems, compute, encode_inputs, decode_targets  # noqa: E402
from model import DigitCalculator, load_checkpoint  # noqa: E402

FIG_DIR = os.path.join(HERE, "figures")
RES_DIR = os.path.join(HERE, "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT = os.path.join(ROOT, "checkpoints", "calculator.pth")
OP_COLORS = {"+": "#1f77b4", "-": "#d62728", "*": "#2ca02c"}


def load_model():
    model, _ = load_checkpoint(CKPT)
    return model.to(DEVICE).eval()


def probe_set(n_per_op=50_000, seed=123):
    """Fixed random sample of problems (independent of the training split)."""
    rng = np.random.default_rng(seed)
    A, B, O = [], [], []
    for k, op in enumerate(OPS):
        a, b = all_problems(op)
        idx = np.arange(len(a)) if len(a) <= n_per_op else rng.choice(len(a), n_per_op, replace=False)
        A.append(a[idx]); B.append(b[idx]); O.append(np.full(len(idx), k))
    return np.concatenate(A), np.concatenate(B), np.concatenate(O)


def digits3(x):
    x = np.asarray(x)
    return x // 100, (x // 10) % 10, x % 10   # hundreds, tens, units


def variables(a, b, o):
    """
    Ground-truth intermediate variables a correct algorithm would need.
    Each value is a float array over all rows; NaN where the variable does not
    apply to that row's operator.
    """
    a = np.asarray(a); b = np.asarray(b); o = np.asarray(o)
    nan = np.full(len(a), np.nan)
    V = {}

    # ---- addition: column carries
    a2, a1, a0 = digits3(a); b2, b1, b0 = digits3(b)
    c1 = (a0 + b0) >= 10
    c2 = (a1 + b1 + c1) >= 10
    c3 = (a2 + b2 + c2) >= 10
    add = o == 0
    V["add: carry out of units"] = np.where(add, c1, nan)
    V["add: carry out of tens"] = np.where(add, c2, nan)
    V["add: carry out of hundreds"] = np.where(add, c3, nan)
    V["add: chained carry (tens = 9)"] = np.where(add, c1 & ((a1 + b1) == 9), nan)
    V["add: chained carry (hundreds = 9)"] = np.where(add, c2 & ((a2 + b2) == 9), nan)

    # ---- subtraction: result sign and column borrows of |a - b| = big - small
    sub = o == 1
    big, small = np.maximum(a, b), np.minimum(a, b)
    g2, g1, g0 = digits3(big); s2, s1, s0 = digits3(small)
    br1 = g0 < s0
    br2 = (g1 - br1) < s1
    V["sub: result negative (a < b)"] = np.where(sub, a < b, nan)
    V["sub: borrow from tens"] = np.where(sub, br1, nan)
    V["sub: borrow from hundreds"] = np.where(sub, br2, nan)
    V["sub: chained borrow (tens equal)"] = np.where(sub, br1 & (g1 == s1), nan)

    # ---- multiplication
    mul = o == 2
    V["mul: units x units >= 10"] = np.where(mul, (a0 * b0) >= 10, nan)
    V["mul: product >= 1000"] = np.where(mul, (a * b) >= 1000, nan)
    V["mul: an operand is 0"] = np.where(mul, (a == 0) | (b == 0), nan)
    return {k: v.astype(np.float32) for k, v in V.items()}


# Shift in the answer that a given carry/borrow is worth (used by patching tests).
VARIABLE_SHIFT = {
    "add: carry out of units": 10,
    "add: carry out of tens": 100,
    "add: carry out of hundreds": 1000,
    "sub: borrow from tens": -10,
    "sub: borrow from hundreds": -100,
}


@torch.no_grad()
def record(model, a, b, o, batch=32768):
    """Returns dict of numpy float32 arrays: pre1, h1, pre2, h2, ... and logits."""
    out = {}
    for i in range(0, len(a), batch):
        x = torch.from_numpy(encode_inputs(a[i:i + batch], b[i:i + batch], o[i:i + batch], model.signed)).to(DEVICE)
        logits, acts = model(x, return_acts=True)
        acts["logits"] = logits
        for k, v in acts.items():
            out.setdefault(k, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


@torch.no_grad()
def run_patched(model, a, b, o, layer, idx, values, batch=32768):
    """
    Forward pass where post-ReLU neurons `idx` of hidden layer `layer` (1-based)
    are overwritten with `values` (scalar, (len(idx),) or (N, len(idx))).
    Returns logits (numpy).
    """
    idx = torch.as_tensor(np.asarray(idx), dtype=torch.long, device=DEVICE)
    vals = torch.as_tensor(np.asarray(values, dtype=np.float32), device=DEVICE)
    outs = []
    for i in range(0, len(a), batch):
        x = torch.from_numpy(encode_inputs(a[i:i + batch], b[i:i + batch], o[i:i + batch], model.signed)).to(DEVICE)
        h = x
        for li, lin in enumerate(model.layers, start=1):
            h = torch.relu(lin(h))
            if li == layer:
                h = h.clone()
                v = vals[i:i + batch] if vals.dim() == 2 else vals
                h[:, idx] = v
        outs.append(model.readout(h).float().cpu().numpy())
    return np.concatenate(outs)


def decode_logits(logits):
    logits = np.asarray(logits)
    sign = logits[:, :2].argmax(1)
    digits = logits[:, 2:].reshape(len(logits), -1, 10).argmax(2)
    return decode_targets(np.concatenate([sign[:, None], digits], axis=1))


def correlations(acts, var):
    """Pearson correlation of every neuron (columns of acts) with a variable, over rows where var is defined."""
    m = ~np.isnan(var)
    X = acts[m].astype(np.float64); y = var[m].astype(np.float64)
    Xc = X - X.mean(0); yc = y - y.mean()
    denom = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12
    return (Xc * yc[:, None]).sum(0) / denom


def save_json(name, obj):
    with open(os.path.join(RES_DIR, name), "w") as f:
        json.dump(obj, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
