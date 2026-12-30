"""
Calculator with a configurable number of digits.

Format (Fmt):
    digits      D : operands of + and - are in -(10^D - 1) .. 10^D - 1
    mul_digits  M : operands of *       are in -(10^M - 1) .. 10^M - 1
    output digits = max(D + 1, 2M)  (enough for every result), plus a sign head

Input layout (same order as the 3-digit model, so that one converts exactly):
    a: D one-hot digits (most significant first)   D*10
    b: D one-hot digits                            D*10
    operator one-hot [+, -, *]                     3
    [a is negative, b is negative]                 2
The digits encode |a|, |b|. Multiplication operands use the last M digit slots
(the leading slots are 0).

Fmt(3, 2) with sign inputs is exactly the layout of Calculator_v2's signed model
(65 inputs, 42 outputs), so `from_digit_calculator` is a plain copy, and `grow`
turns a D-digit model into a D'-digit model that gives the SAME answer on every
old problem.

Encoding is done with torch on the GPU, batch by batch: the 4-digit problem
space has 800 million problems, far too many to pre-encode.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

OPS = ["+", "-", "*"]


class Fmt:
    def __init__(self, digits=4, mul_digits=2):
        self.D, self.M = int(digits), int(mul_digits)
        assert self.M <= self.D
        self.n_out = max(self.D + 1, 2 * self.M)
        self.in_dim = 20 * self.D + 5
        self.out_dim = 2 + 10 * self.n_out

    def max_operand(self, op_idx):
        return 10 ** (self.M if op_idx == 2 else self.D) - 1

    def to_dict(self):
        return {"digits": self.D, "mul_digits": self.M}

    def __repr__(self):
        return (f"Fmt(+,- on +-{10 ** self.D - 1}, * on +-{10 ** self.M - 1}, "
                f"{self.in_dim} inputs, {self.n_out} output digits)")


def compute(a, b, o):
    return torch.where(o == 0, a + b, torch.where(o == 1, a - b, a * b))


def encode(a, b, o, fmt):
    """int64 tensors (N,) -> float32 (N, in_dim) on the same device."""
    n, D = len(a), fmt.D
    x = torch.zeros(n, fmt.in_dim, device=a.device)
    rows = torch.arange(n, device=a.device)
    A, B = a.abs(), b.abs()
    for i in range(D):
        p = 10 ** (D - 1 - i)
        x[rows, i * 10 + (A // p) % 10] = 1.0
        x[rows, 10 * D + i * 10 + (B // p) % 10] = 1.0
    x[rows, 20 * D + o] = 1.0
    x[:, 20 * D + 3] = (a < 0).float()
    x[:, 20 * D + 4] = (b < 0).float()
    return x


def targets(r, fmt):
    """Result tensor -> (N, 1 + n_out) int64: [sign, digits most significant first]."""
    R = r.abs()
    cols = [(r < 0).long()] + [(R // 10 ** (fmt.n_out - 1 - i)) % 10 for i in range(fmt.n_out)]
    return torch.stack(cols, 1)


def decode(t, fmt):
    mag = sum(t[:, 1 + i] * 10 ** (fmt.n_out - 1 - i) for i in range(fmt.n_out))
    return torch.where(t[:, 0] == 1, -mag, mag)


class BigCalculator(nn.Module):
    """Same ReLU MLP as DigitCalculator, sized by a Fmt."""

    def __init__(self, hidden, fmt):
        super().__init__()
        self.hidden, self.fmt = tuple(hidden), fmt
        dims = [fmt.in_dim, *self.hidden]
        self.layers = nn.ModuleList(nn.Linear(i, o) for i, o in zip(dims[:-1], dims[1:]))
        self.readout = nn.Linear(dims[-1], fmt.out_dim)

    def forward(self, x, return_acts=False):
        acts, h = {}, x
        for i, layer in enumerate(self.layers, start=1):
            z = layer(h); h = torch.relu(z)
            if return_acts:
                acts[f"pre{i}"], acts[f"h{i}"] = z, h
        logits = self.readout(h)
        return (logits, acts) if return_acts else logits

    def split_logits(self, logits):
        return logits[:, :2], logits[:, 2:].reshape(-1, self.fmt.n_out, 10)

    @torch.no_grad()
    def predict(self, x):
        s, d = self.split_logits(self(x))
        return torch.cat([s.argmax(-1, keepdim=True), d.argmax(-1)], 1)

    def loss(self, logits, y):
        s, d = self.split_logits(logits)
        return (nn.functional.cross_entropy(s, y[:, 0])
                + nn.functional.cross_entropy(d.reshape(-1, 10), y[:, 1:].reshape(-1)) * self.fmt.n_out)


def save(model, path, **meta):
    torch.save({"hidden": model.hidden, "fmt": model.fmt.to_dict(), "state_dict": model.state_dict(), **meta}, path)


def load(path):
    """Loads a BigCalculator, or converts a signed Calculator_v2 checkpoint (65 inputs)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if "fmt" not in ck:
        from model import load_checkpoint
        old, ck = load_checkpoint(path)
        return from_digit_calculator(old), ck
    m = BigCalculator(ck["hidden"], Fmt(**ck["fmt"]))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def from_digit_calculator(old):
    assert old.signed, "convert the signed (65-input) model"
    new = BigCalculator(old.hidden, Fmt(3, 2))
    new.load_state_dict(old.state_dict())
    return new.eval()


@torch.no_grad()
def grow(model, new_fmt, old_domain, scale=0.05, seed=0, margin=4.0):
    """
    Return a copy of `model` for a format with more digits that gives the same
    answer on every problem of the old format.

    Inputs: old digit columns keep their weights, shifted right. Each new
    (more significant) digit gets 10 new columns with small RANDOM weights. On
    old problems that digit is always 0, so only its "0" column is on: its
    weight is subtracted from the bias, which cancels it exactly.
    Outputs: old heads keep their rows; each new leading digit head gets small
    random weights, and its "0" logit gets a bias that is calibrated on the
    whole old domain (`old_domain` = (a, b, o) tensors) so 0 always wins there.
    Hidden layers are untouched, so all hidden activations on old problems are
    identical (up to float rounding).
    """
    old_fmt = model.fmt
    g = torch.Generator().manual_seed(seed)
    new = BigCalculator(model.hidden, new_fmt)
    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # first layer
    W, bias = sd["layers.0.weight"], sd["layers.0.bias"]
    H, D, D2 = W.shape[0], old_fmt.D, new_fmt.D
    sigma = scale * W.std().item()
    W2 = torch.empty(H, new_fmt.in_dim)
    for operand in range(2):                     # a, b
        o0, n0 = operand * 10 * D, operand * 10 * D2
        extra = torch.randn(H, 10 * (D2 - D), generator=g) * sigma
        W2[:, n0:n0 + 10 * (D2 - D)] = extra
        W2[:, n0 + 10 * (D2 - D):n0 + 10 * D2] = W[:, o0:o0 + 10 * D]
        for k in range(D2 - D):                  # cancel the always-on "0" columns
            bias = bias - extra[:, k * 10]
    W2[:, 20 * D2:] = W[:, 20 * D:]              # operator + sign inputs
    sd["layers.0.weight"], sd["layers.0.bias"] = W2, bias

    # readout
    R, rb = sd["readout.weight"], sd["readout.bias"]
    extra_heads = new_fmt.n_out - old_fmt.n_out
    R2 = torch.cat([R[:2], torch.randn(10 * extra_heads, R.shape[1], generator=g) * scale * R.std().item(), R[2:]])
    rb2 = torch.cat([rb[:2], torch.zeros(10 * extra_heads), rb[2:]])
    sd["readout.weight"], sd["readout.bias"] = R2, rb2
    new.load_state_dict(sd)

    if extra_heads:                              # calibrate: new leading digits must say 0 on old problems
        dev = next(model.parameters()).device
        new.to(dev)
        worst = torch.full((extra_heads,), -1e9, device=dev)
        a, b, o = old_domain
        for i in range(0, len(a), 200_000):
            x = encode(a[i:i + 200_000], b[i:i + 200_000], o[i:i + 200_000], new_fmt)
            _, d = new.split_logits(new(x))
            lead = d[:, :extra_heads]                       # (N, extra, 10)
            gap = (lead[:, :, 1:].max(-1).values - lead[:, :, 0]).max(0).values
            worst = torch.maximum(worst, gap)
        for k in range(extra_heads):
            new.readout.bias[2 + 10 * k] += worst[k].item() + margin
        new.cpu()
    return new.eval()


def domain(fmt, op_idx, device="cpu"):
    """Every (a, b) for one operator (only for small formats)."""
    m = fmt.max_operand(op_idx)
    r = torch.arange(-m, m + 1, device=device)
    a, b = torch.meshgrid(r, r, indexing="ij")
    return a.reshape(-1), b.reshape(-1), torch.full((a.numel(),), op_idx, device=device)


def full_domain(fmt, device="cpu"):
    parts = [domain(fmt, k, device) for k in range(3)]
    return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


def sample_operands(n, max_digits, rng):
    """Half uniform over the range, half with a uniformly chosen digit LENGTH
    (so short numbers like 7 or 42 are not drowned out by 4-digit ones)."""
    m = 10 ** max_digits - 1
    u = rng.integers(-m, m + 1, n)
    L = rng.integers(1, max_digits + 1, n)
    lo = np.where(L == 1, 0, 10 ** (L - 1))
    mag = lo + (rng.random(n) * (10 ** L - lo)).astype(np.int64)
    s = np.where(rng.random(n) < 0.5, -1, 1)
    bal = mag * s
    return np.where(rng.random(n) < 0.5, u, bal)
