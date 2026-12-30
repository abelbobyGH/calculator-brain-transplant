"""
Long multiplication of big numbers, where EVERY arithmetic step is done by the
trained neural calculator (checkpoints/calculator_signed.pth).

The network alone memorises its times table (-99..99) and cannot multiply larger
numbers. Here a fixed, hand-written procedure (the paper method, column by
column) breaks a big product into steps the network can do:

    for each result column k (units, tens, hundreds, ...):
        s = carry
        for each digit pair with i + j = k:
            p = NET(a_i * b_j)          # one-digit products (times table)
            s = NET(s + p)              # running column sum (stays <= 999)
        result digit k = units digit of s     (read from the network's output digits)
        carry          = the other digits of s
    sign = NET(sign_a * sign_b)         # (+-1) * (+-1)

What the procedure does itself: looping over columns, choosing which digits to
send to the network, and reading digits off the network's answers (place value).
It never adds or multiplies numbers itself.

Why it is always right: every call is a problem from the domain on which the
signed calculator was checked exhaustively (all 8,031,603 problems correct), so
each step is correct, and so is the product. The column sum stays within the
verified range (<= 999) as long as the SHORTER number has at most 11 digits;
the longer one can be any length. Every call is range-checked.

    python long_multiply.py "-12345 * 6789"          # shows every step
    python long_multiply.py "98765432101234 * -999999999"
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dataset import OPS, decode_targets, encode_inputs   # noqa: E402
from model import load_checkpoint                         # noqa: E402

MAX_SHORT_DIGITS = 11


class NeuralALU:
    """Sends batches of (a op b) problems to the network; refuses anything outside
    the range the network was verified on."""

    def __init__(self, ckpt=os.path.join(ROOT, "checkpoints", "calculator_signed.pth"), device=None,
                 chunk=500_000):
        self.model, _ = load_checkpoint(ckpt)
        assert self.model.signed, "needs the signed calculator"
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device)
        self.chunk = chunk
        self.calls = 0           # network forward passes (one per batched step)
        self.problems = 0        # individual problems sent to the network
        self.trace = None        # list of (expression, answer) when tracing one problem

    @torch.no_grad()
    def __call__(self, a, b, op):
        """Returns (values, digits): digits is (N, 4) most significant first (sign dropped)."""
        a = np.asarray(a, dtype=np.int64); b = np.asarray(b, dtype=np.int64)
        k = OPS.index(op)
        lim = 99 if op == "*" else 999
        if np.abs(a).max(initial=0) > lim or np.abs(b).max(initial=0) > lim:
            raise ValueError(f"step outside the network's verified range: |operand| > {lim} for '{op}'")
        preds = []
        for i in range(0, len(a), self.chunk):
            x = torch.from_numpy(encode_inputs(a[i:i + self.chunk], b[i:i + self.chunk],
                                               np.full(len(a[i:i + self.chunk]), k), True)).to(self.device)
            preds.append(self.model.predict(x).cpu().numpy())
        pred = np.concatenate(preds)
        self.calls += 1; self.problems += len(a)
        vals = decode_targets(pred)
        if self.trace is not None:
            self.trace.append(f"{int(a[0])} {op} {int(b[0])} = {int(vals[0])}")
        return vals, pred[:, 1:]


def from_digits(d):
    """Digits (N, k), most significant first -> numbers. Reading a written number,
    not arithmetic: no network answer is changed."""
    v = np.zeros(len(d), dtype=np.int64)
    for j in range(d.shape[1]):
        v = v * 10 + d[:, j]
    return v


def to_digits_lsd(mags, n):
    """Python ints -> (N, n) int64 digits, least significant first."""
    return np.array([[int(d) for d in str(m).zfill(n)[::-1]] for m in mags], dtype=np.int64).reshape(len(mags), n)


def long_multiply(alu, a_list, b_list, log=None):
    """Multiply lists of Python ints (any size within the limits) using only network steps."""
    a_list = [int(x) for x in a_list]; b_list = [int(x) for x in b_list]
    A_mag = [abs(x) for x in a_list]; B_mag = [abs(x) for x in b_list]
    n = max(len(str(m)) for m in A_mag); m_ = max(len(str(m)) for m in B_mag)
    if min(n, m_) > MAX_SHORT_DIGITS:
        raise ValueError(f"the shorter number may have at most {MAX_SHORT_DIGITS} digits")
    A, B = to_digits_lsd(A_mag, n), to_digits_lsd(B_mag, m_)
    if n < m_:                                   # loop over the shorter number's digits inside each column
        A, B, n, m_ = B, A, m_, n
    N = len(a_list)
    carry = np.zeros(N, dtype=np.int64)
    out = []                                     # result digits, least significant first
    max_sum = 0
    for k in range(n + m_ - 1):
        s = carry
        if log is not None:
            log.append(f"column 10^{k}: start with carry {int(carry[0])}")
        for i in range(max(0, k - m_ + 1), min(n, k + 1)):
            p, _ = alu(A[:, i], B[:, k - i], "*")
            s, d = alu(s, p, "+")                         # d = the network's output digits of s
        max_sum = max(max_sum, int(s.max()))
        out.append(d[:, -1])                              # result digit = units digit of the column sum
        carry = from_digits(d[:, :-1])                    # carry = the remaining digits (place value)
        carry_digits = d[:, :-1]
        if log is not None:
            log.append(f"   -> digit {int(out[-1][0])}, carry {int(carry[0])}")
    for j in range(carry_digits.shape[1] - 1, -1, -1):    # leftover carry: copy its digits across
        out.append(carry_digits[:, j])
    sa = np.where(np.array([x < 0 for x in a_list]), -1, 1)
    sb = np.where(np.array([x < 0 for x in b_list]), -1, 1)
    sign, _ = alu(sa, sb, "*")
    D = np.stack(out, 1)[:, ::-1]                         # most significant first
    results = []
    for r in range(N):
        mag = int("".join(map(str, D[r]))) if D.shape[1] else 0
        results.append(-mag if (sign[r] < 0 and mag != 0) else mag)
    return results, max_sum


def main():
    p = argparse.ArgumentParser()
    p.add_argument("expr", nargs="?", default="-12345 * 6789")
    p.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "calculator_signed.pth"))
    p.add_argument("--quiet", action="store_true", help="do not print every network step")
    args = p.parse_args()
    a_s, b_s = [t.strip() for t in args.expr.replace("x", "*").replace("×", "*").split("*")]
    a, b = int(a_s), int(b_s)
    alu = NeuralALU(args.ckpt, device="cpu")
    alu.trace = []
    log = []
    (res,), max_sum = long_multiply(alu, [a], [b], log=log)
    if not args.quiet:
        print("Network steps:")
        for line in alu.trace:
            print("   NET:", line)
    print(f"\n{a} * {b} = {res}")
    print(f"true answer      {a * b}  -> {'OK' if res == a * b else 'WRONG'}")
    print(f"{alu.problems} network calls; largest column sum {max_sum} (verified range: <= 999)")


if __name__ == "__main__":
    main()
