"""
Digit-level dataset for the Calculator_v2 model.

Encoding
--------
Input  (63 dims): a as 3 one-hot digits (hundreds, tens, units) = 30
                  b as 3 one-hot digits                          = 30
                  operator one-hot [+, -, *]                     =  3
       (+2 dims when signed=True): [a is negative, b is negative]  -> 65 dims
       The digits always encode |a| and |b|; the two sign inputs are appended
       at the END so an unsigned model can be extended without changing its
       existing input weights (zero is never negative, so its sign input is 0).
Output (5 heads): sign of the result (0 = non-negative, 1 = negative)
                  4 digits of |result|, most significant first
                  (thousands, hundreds, tens, units), each a 10-way class.

Ranges
------
                unsigned (default)            signed=True
  +  : a, b in 0..999   -> 0..1998          -999..999 -> -1998..1998
  -  : a, b in 0..999   -> -999..999        -999..999 -> -1998..1998
  *  : a, b in 0..99    -> 0..9801          -99..99   -> -9801..9801

Every possible problem is enumerable (unsigned: 2,010,000; signed: 8,031,603),
so each operator's full problem set is split into disjoint train / val / test
parts. "Exact accuracy" = sign and all 4 digits correct.
"""
import os
import re

import numpy as np

OPS = ["+", "-", "*"]
OP_RANGES = {"+": 999, "-": 999, "*": 99}        # max |operand|
N_IN_DIGITS = 3
N_OUT_DIGITS = 4
INPUT_DIM = 2 * N_IN_DIGITS * 10 + len(OPS)      # 63 (unsigned)
SIGNED_INPUT_DIM = INPUT_DIM + 2                 # 65
OUTPUT_DIM = 2 + N_OUT_DIGITS * 10               # 42 (sign logits + digit logits)

# Split sizes per operator (train, val, test). Remaining +/- problems are unused
# in training and only appear in the exhaustive evaluation, so +/- accuracy
# measures generalisation to unseen problems.
#
# Multiplication uses the FULL times table for training ("all"). An earlier
# experiment that held out 20% of the table showed the model memorises
# multiplication (100% on seen pairs, ~47% on unseen pairs), so for * the
# val/test rows are a sample of the (seen) table: they check that every entry
# is learned, not generalisation.
SPLITS = {
    "+": (300_000, 20_000, 50_000),
    "-": (300_000, 20_000, 50_000),
    "*": ("all", 500, 1_500),
}
SPLITS_FILE = "splits_v2.npz"   # v1 (20% of * held out) is kept as splits_v1_mul_holdout.npz

# Signed version: 4x as many problems per operator, so 4x the training rows (same 30% coverage).
SPLITS_SIGNED = {
    "+": (1_200_000, 40_000, 100_000),
    "-": (1_200_000, 40_000, 100_000),
    "*": ("all", 1_000, 3_000),
}
SPLITS_FILE_SIGNED = "splits_v3_signed.npz"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def input_dim(signed=False):
    return SIGNED_INPUT_DIM if signed else INPUT_DIM


def to_digits(x, n):
    """Non-negative integer array -> (len, n) array of digits, most significant first."""
    x = np.asarray(x, dtype=np.int64)
    return np.stack([(x // 10 ** (n - 1 - i)) % 10 for i in range(n)], axis=1)


def compute(a, b, op_idx):
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    op_idx = np.asarray(op_idx)
    return np.where(op_idx == 0, a + b, np.where(op_idx == 1, a - b, a * b))


def encode_inputs(a, b, op_idx, signed=False):
    """Vectorised one-hot encoding -> float32 array (N, 63), or (N, 65) if signed."""
    a = np.atleast_1d(a).astype(np.int64); b = np.atleast_1d(b).astype(np.int64)
    op_idx = np.atleast_1d(op_idx)
    if not signed and ((a < 0).any() or (b < 0).any()):
        raise ValueError("negative operands need signed=True")
    n = len(a)
    x = np.zeros((n, input_dim(signed)), dtype=np.float32)
    rows = np.arange(n)
    for i, d in enumerate(to_digits(np.abs(a), N_IN_DIGITS).T):
        x[rows, i * 10 + d] = 1.0
    for i, d in enumerate(to_digits(np.abs(b), N_IN_DIGITS).T):
        x[rows, 30 + i * 10 + d] = 1.0
    x[rows, 60 + op_idx] = 1.0
    if signed:
        x[:, 63] = a < 0
        x[:, 64] = b < 0
    return x


def encode_targets(result):
    """Result integers -> (N, 5) int64 array: [sign, d_thousands, d_hundreds, d_tens, d_units]."""
    result = np.atleast_1d(result).astype(np.int64)
    sign = (result < 0).astype(np.int64)[:, None]
    return np.concatenate([sign, to_digits(np.abs(result), N_OUT_DIGITS)], axis=1)


def decode_targets(t):
    """(N, 5) [sign, digits...] -> integers."""
    t = np.asarray(t)
    mag = sum(t[:, 1 + i] * 10 ** (N_OUT_DIGITS - 1 - i) for i in range(N_OUT_DIGITS))
    return np.where(t[:, 0] == 1, -mag, mag)


def operand_range(op, signed=False):
    m = OP_RANGES[op]
    return (-m if signed else 0), m


def all_problems(op, signed=False):
    """Every (a, b) pair for an operator."""
    lo, hi = operand_range(op, signed)
    a, b = np.meshgrid(np.arange(lo, hi + 1), np.arange(lo, hi + 1), indexing="ij")
    return a.ravel(), b.ravel()


def problem_key(a, b, op, signed=False):
    """Unique integer per (a, b) within an operator's range (for set membership tests)."""
    lo, hi = operand_range(op, signed)
    span = hi - lo + 1
    return (np.asarray(a) - lo) * span + (np.asarray(b) - lo)


def build_splits(seed=0, signed=False):
    """Create disjoint train/val/test splits and cache them in data/."""
    rng = np.random.default_rng(seed)
    sizes = SPLITS_SIGNED if signed else SPLITS
    out = {}
    for op_idx, op in enumerate(OPS):
        a, b = all_problems(op, signed)
        perm = rng.permutation(len(a))
        n_tr, n_va, n_te = sizes[op]
        if n_tr == "all":   # whole table is trained on; val/test are samples of it
            parts = {"train": perm, "val": perm[:n_va], "test": perm[n_va:n_va + n_te]}
        else:
            parts = {"train": perm[:n_tr],
                     "val": perm[n_tr:n_tr + n_va],
                     "test": perm[n_tr + n_va:n_tr + n_va + n_te]}
        for name, idx in parts.items():
            out[f"{name}_{op_idx}_a"] = a[idx]
            out[f"{name}_{op_idx}_b"] = b[idx]
    os.makedirs(DATA_DIR, exist_ok=True)
    np.savez_compressed(os.path.join(DATA_DIR, SPLITS_FILE_SIGNED if signed else SPLITS_FILE), **out)
    return out


def load_split(name, seed=0, signed=False):
    """Returns (a, b, op_idx) arrays for a split ('train', 'val', 'test'), all ops concatenated."""
    path = os.path.join(DATA_DIR, SPLITS_FILE_SIGNED if signed else SPLITS_FILE)
    data = dict(np.load(path)) if os.path.exists(path) else build_splits(seed, signed)
    A, B, O = [], [], []
    for op_idx in range(len(OPS)):
        a = data[f"{name}_{op_idx}_a"]; b = data[f"{name}_{op_idx}_b"]
        A.append(a); B.append(b); O.append(np.full(len(a), op_idx))
    return np.concatenate(A), np.concatenate(B), np.concatenate(O)


def make_tensors(a, b, op_idx, signed=False):
    import torch
    x = torch.from_numpy(encode_inputs(a, b, op_idx, signed))
    y = torch.from_numpy(encode_targets(compute(a, b, op_idx)))
    return x, y


_EXPR = re.compile(r"^\s*([+-]?\d+)\s*([+\-*x×])\s*([+-]?\d+)\s*$")


def parse_expression(expr, signed=False):
    """'123 + 45', '-12 - -7', '5 * -9' -> (a, b, op_idx). Raises ValueError on bad or out-of-range input."""
    m = _EXPR.match(expr.replace("(", "").replace(")", ""))
    if not m:
        raise ValueError("expected an expression like '123 + 45' or '-12 * 7'")
    a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
    op = "*" if op in "x×" else op
    lo, hi = operand_range(op, signed)
    if not (lo <= a <= hi and lo <= b <= hi):
        raise ValueError(f"operands for '{op}' must be in {lo}..{hi}")
    return a, b, OPS.index(op)
