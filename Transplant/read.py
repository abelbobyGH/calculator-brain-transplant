"""
READ: is this message a sum the calculator should answer, and if so, which one?

Small readers on Qwen's activations. The gate and the operation reader are each a few learned
attention queries plus a linear map:
  * Gate decides whether the message asks for the result of ONE sum of two numbers.
  * NumberReader knows what the 10 digits look like in the activations of layer 1. A token is a
    digit if it is close enough to one of them, so words it never met are not mistaken for one.
    Fixed rules turn digits into numbers; the message must hold exactly two, of at most 4 digits.
  * OperationReader picks one of 4 meanings: first + second, first - second, second - first,
    first x second.

Fitted on training sentences, with and without "Reply with only the number."; layers and the
gate's threshold are chosen on other sentences (validation).
"""
import json
import os
import random
import re

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (EXAM_1, EXAM_2, HERE, SLOTS, SUFFIX, TEST_PHRASES, TRAIN_PHRASES, VAL_PHRASES, Progress, fill, load_lm, prompt, questions,
                    sample)
from sentences import EXAM_3_NEAR, EXAM_3_SUMS, EXAM_4_NEAR, EXAM_4_SUMS, GATE_NEAR, GATE_SUMS, NEAR_TRAIN, NEAR_VAL, STORIES_TRAIN, STORIES_VAL

LAYERS = [1, 14, 18]    # digits are read at the first one, the rest is chosen among the others
WINDOW = 56             # tokens kept, counted back from the end of the prompt (checked to cover every training message)
BLANK = 10


class Head(nn.Module):
    """Standardised activations and `n` learned queries: where to look."""

    def __init__(self, n, dim=896):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(dim, n))
        self.register_buffer("mean", torch.zeros(dim)); self.register_buffer("std", torch.ones(dim))

    def look(self, h, mask):
        z = (h.float() - self.mean) / self.std
        return z, (z @ self.query).masked_fill(~mask[..., None], -1e4).softmax(1)


class NumberReader(nn.Module):
    def __init__(self, dim=896):
        super().__init__()
        self.register_buffer("whiten", torch.eye(dim)); self.register_buffer("digits", torch.zeros(10, dim)); self.register_buffer("limit", torch.zeros(()))

    def distance(self, h):
        """Mahalanobis distance of every activation to the 10 digits."""
        return torch.cdist(h.float() @ self.whiten, self.digits) ** 2 / h.shape[-1]

    def fit(self, h, digit, shrink=0.3):
        """h: single tokens, digit: which digit each one is (or BLANK)."""
        h = h.float()
        centre = torch.stack([h[digit == k].mean(0) for k in range(10)])
        own = digit != BLANK
        r = h[own] - centre[digit[own]]
        C = r.T @ r / len(r)
        C += shrink * C.diag().mean() * torch.eye(len(C), device=C.device)
        self.whiten = torch.linalg.cholesky(torch.linalg.inv(C))
        self.digits = centre @ self.whiten
        near = torch.cat([self.distance(x).min(1)[0] for x in h.split(4000)])
        self.gap = near[own].max().item(), near[~own].min().item()       # furthest digit, closest other token
        self.limit = torch.tensor((self.gap[0] * self.gap[1]) ** 0.5, device=h.device)
        return self

    @torch.no_grad()
    def symbols(self, h):
        near, which = self.distance(h).min(-1)
        return torch.where(near < self.limit, which, BLANK)

    @torch.no_grad()
    def read(self, h, mask):
        """-> first number, second number, and whether the message holds exactly two numbers of at most SLOTS digits"""
        symbol = torch.where(mask, self.symbols(h), BLANK)
        is_digit = symbol != BLANK
        count = (is_digit & ~F.pad(is_digit, (0, 1))[:, 1:]).long().cumsum(1)       # numbers finished so far
        back = torch.arange(SLOTS + 1, device=h.device)
        out, short = [], count[:, -1] == 2
        for k in (1, 2):
            at = (count == k).long().argmax(1)[:, None] - back                      # its last digit and the tokens before it
            d = torch.where(at >= 0, symbol.gather(1, at.clamp(min=0)), BLANK)
            own = (d != BLANK).long().cumprod(1)
            out.append(((d * own)[:, :SLOTS] * 10 ** back[:SLOTS]).sum(1))
            short = short & (own[:, SLOTS] == 0)
        return out[0], out[1], short


class OperationReader(Head):
    def __init__(self, queries=4, dim=896):
        super().__init__(queries, dim)
        self.meaning = nn.Linear(queries * dim, 4)

    def forward(self, h, mask):
        z, w = self.look(h, mask)
        return self.meaning(torch.einsum("ntk,ntd->nkd", w, z).flatten(1))

    @torch.no_grad()
    def read(self, h, mask):
        return self(h, mask).argmax(-1)


class Gate(Head):
    """> 0: a sum for the calculator. `threshold` is set on validation messages."""

    def __init__(self, queries=4, dim=896):
        super().__init__(queries, dim)
        self.sum = nn.Linear(queries * dim, 1)
        self.register_buffer("threshold", torch.zeros(()))

    def forward(self, h, mask):
        z, w = self.look(h, mask)
        return self.sum(torch.einsum("ntk,ntd->nkd", w, z).flatten(1))[:, 0]

    @torch.no_grad()
    def read(self, h, mask):
        return self(h, mask) - self.threshold


def to_problem(first, second, meaning):
    """Two numbers in spoken order + their meaning -> a, b, op of the calculator."""
    swap = meaning == 2
    return torch.where(swap, second, first), torch.where(swap, first, second), torch.tensor([0, 1, 1, 2], device=meaning.device)[meaning]


def in_range(a, b, op, largest=9999):
    """Can the calculator do this one? + and - up to its largest number, x up to 99."""
    return torch.where(op == 2, (a <= 99) & (b <= 99), (a <= largest) & (b <= largest))


def spoken(a, b, o, texts):
    """The training labels: numbers in the order they are said, and the meaning."""
    said = torch.tensor([[int(x) for x in re.findall(r"\d+", t)] for t in texts])
    swap = (said[:, 0] != a) | (said[:, 1] != b)
    assert (torch.where(swap, b, a) == said[:, 0]).all() and (torch.where(swap, a, b) == said[:, 1]).all()
    return said[:, 0], said[:, 1], torch.where(o == 0, 0, torch.where(o == 2, 3, torch.where(swap, 2, 1)))


@torch.no_grad()
def activations(tok, lm, texts, layers, label="", bs=125):
    """Activations after each block in `layers`: {layer: (n, WINDOW, dim)}, the token mask, and the digit each token is (or BLANK)."""
    assert max(len(tok(x)["input_ids"]) for x in texts) + 7 <= WINDOW, "a message is longer than WINDOW"   # 7 = chat markers
    H = {l: torch.zeros(len(texts), WINDOW, lm.config.hidden_size, dtype=torch.float16) for l in layers}
    M = torch.zeros(len(texts), WINDOW, dtype=torch.bool)
    held, digit_ids = torch.full((len(texts), WINDOW), BLANK), torch.tensor([tok(str(d))["input_ids"][0] for d in range(10)])
    bar, order = Progress(len(texts)), sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        e = tok([prompt(tok, texts[j]) for j in idx], return_tensors="pt", padding=True).to("cuda")
        hs = lm.model(**e, use_cache=False, output_hidden_states=True).hidden_states
        t = min(WINDOW, e["input_ids"].shape[1])
        for l in layers:
            H[l][idx, -t:] = hs[l][:, -t:].cpu()
        M[idx, -t:] = e["attention_mask"][:, -t:].bool().cpu()
        same = e["input_ids"][:, -t:, None].cpu() == digit_ids
        held[idx, -t:] = torch.where(same.any(-1), same.long().argmax(-1), BLANK)
        bar.draw(min(len(texts), i + bs), label)
    bar.clear()
    return H, M, held


def word_soup(tok, n, seed):
    """Random dictionary words with numbers scattered in between: teaches the digit map what is NOT a digit."""
    rng = random.Random(seed)
    words = [t[1:] for t in tok.get_vocab() if re.fullmatch("Ġ[A-Za-z]{2,9}", t)]
    words.sort()
    soup = []
    for _ in range(n):
        w = rng.sample(words, 9)
        for _ in range(2):
            w.insert(rng.randrange(len(w) + 1), str(rng.randrange(10 ** rng.randint(1, 4))))
        soup.append(" ".join(w))
    return soup


def fit(net, H, M, Y, epochs=12, lr=5e-3, bs=200):
    some = H[:1500][M[:1500]].float()
    net = net.cuda(); net.mean.copy_(some.mean(0)); net.std.copy_(some.std(0) + 1e-6)
    H, M, Y = H.cuda(), M.cuda(), Y.cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(H) // bs))
    for _ in range(epochs):
        for i in torch.randperm(len(H), device="cuda")[:len(H) // bs * bs].split(bs):
            out = net(H[i], M[i])
            if Y.is_floating_point():
                loss = F.binary_cross_entropy_with_logits(out, Y[i])
            else:
                loss = F.cross_entropy(out, Y[i])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net.eval()


def batched(f, H, M, bs=500):
    out = [f(H[i:i + bs].cuda(), M[i:i + bs].cuda()) for i in range(0, len(H), bs)]
    return tuple(torch.cat(x).cpu() for x in zip(*out)) if isinstance(out[0], tuple) else torch.cat(out).cpu()


def sums(n, phrases, stories, seed, times_digits=2):
    """n sums, half with the suffix; 45% are story questions if `stories` is given."""
    a, b, o = sample(n, seed, times_digits=times_digits)
    q = questions(a, b, o, phrases, seed + 1, suffix=0.5)
    if stories:
        s, k = questions(a, b, o, stories, seed + 2, suffix=0.5), int(0.45 * n)
        q[:k] = s[:k]
    return {"q": q, "a": a, "b": b, "o": o}


def not_sums(n, near, chat, seed):
    """n near-misses with random numbers, then all of `chat`; half of everything with the suffix."""
    rng = random.Random(seed)
    num = lambda: rng.randrange(10 ** rng.randint(1, 4))
    q = [fill(near[i % len(near)], rng, num(), num(), num()) for i in range(n)] + list(chat)
    return {"q": [x + (SUFFIX if rng.random() < 0.5 else "") for x in q], "near": torch.arange(len(q)) < n}


def main():
    chat = json.load(open(os.path.join(HERE, "data", "chat.json")))
    # everything that has been looked at before serves as validation now
    val = {op: VAL_PHRASES[op] + STORIES_VAL[op] + TEST_PHRASES[op] + EXAM_1[op] + EXAM_2[op] + EXAM_3_SUMS[op] + EXAM_4_SUMS[op] for op in range(3)}
    # x is trained with long numbers too, although the calculator cannot do those (in_range blocks them). With short ones
    # only, the gate learned "short numbers = a sum" and stayed closed on plain sums with two 4-digit numbers.
    train = {op: TRAIN_PHRASES[op] + GATE_SUMS[op] for op in range(3)}
    D = {"train": sums(6000, train, STORIES_TRAIN, 100, times_digits=4), "val": sums(1500, val, None, 110),
         "train_off": not_sums(3200, NEAR_TRAIN + GATE_NEAR, chat["train"], 130), "val_off": not_sums(1240, NEAR_VAL + EXAM_3_NEAR + EXAM_4_NEAR, chat["val"], 140)}
    tok, lm = load_lm()
    D["soup"] = {"q": word_soup(tok, 1000, seed=9)}
    lm.model.layers = lm.model.layers[:max(LAYERS) + 1]                  # later blocks are not needed here
    for name, d in D.items():
        d["H"], d["M"], d["d"] = activations(tok, lm, d["q"], LAYERS, f"reading {name:9s}")
        if "a" in d:
            d["say"] = spoken(d["a"], d["b"], d["o"], d["q"])
    del lm; torch.cuda.empty_cache()

    tr, off, v, voff, nets, acc = D["train"], D["train_off"], D["val"], D["val_off"], {}, {"operation": {}, "gate": {}}
    ln = LAYERS[0]
    pool = [(d["H"][ln][d["M"]], d["d"][d["M"]]) for d in (tr, off, D["soup"])]
    nets["numbers"] = NumberReader().cuda().fit(torch.cat([x for x, _ in pool]).cuda(), torch.cat([y for _, y in pool]).cuda())
    print("furthest digit %.2f, closest other token %.2f, limit %.2f" % (*nets["numbers"].gap, nets["numbers"].limit))
    del pool; torch.cuda.empty_cache()
    read = lambda d: batched(nets["numbers"].read, d["H"][ln], d["M"])
    for l in LAYERS[1:]:
        for k in (1, 4):
            op = fit(OperationReader(k), tr["H"][l], tr["M"], tr["say"][2])
            acc["operation"][f"layer {l}, {k} queries"] = r = (batched(op.read, v["H"][l], v["M"]) == v["say"][2]).float().mean().item()
            if r == max(acc["operation"].values()):
                nets["operation"], lo = op, l
    # Only non-sums that pass the fixed rules can ever reach the calculator, so only they set the threshold. ("What is 345 * 27?"
    # is a sum, just out of range. It used to count here and pushed the threshold up to its own, rightly high, score.)
    x, y, two = read(voff)
    A, B, O = to_problem(x, y, batched(nets["operation"].read, voff["H"][lo], voff["M"]))
    risky = two & in_range(A, B, O)
    for l in LAYERS[1:]:
        for k in (1, 4):
            g = fit(Gate(k), torch.cat([tr["H"][l], off["H"][l]]), torch.cat([tr["M"], off["M"]]), torch.cat([torch.ones(len(tr["q"])), torch.zeros(len(off["q"]))]))
            torch.cuda.empty_cache()
            on, no = batched(g.read, v["H"][l], v["M"]), batched(g.read, voff["H"][l], voff["M"])
            # the lowest threshold that lets at most 0.5% of the validation non-sums through, never below "more likely than not"
            g.threshold.fill_(max(0.0, torch.where(risky, no, -99.0).quantile(0.995).item()))
            acc["gate"][f"layer {l}, {k} queries"] = r = {
                "sums_on": (on > g.threshold.item()).float().mean().item(), "threshold": g.threshold.item(),
                "near_misses_on": ((no > g.threshold.item()) & risky)[voff["near"]].float().mean().item(), "chat_on": ((no > g.threshold.item()) & risky)[~voff["near"]].float().mean().item(),
                "near_misses_on_without_the_fixed_rules": (no > g.threshold.item())[voff["near"]].float().mean().item()}
            print(f"gate, layer {l}, {k} queries, validation:", {a: round(b, 4) for a, b in r.items()}, flush=True)
            if r["sums_on"] == max(x["sums_on"] for x in acc["gate"].values()):
                nets["gate"], lg = g, l
    print("operation on validation:", acc["operation"], f"-> layer {lo}; gate -> layer {lg}, {nets['gate'].query.shape[1]} queries")

    final = {}
    for s in ("train", "val"):
        d = D[s]
        x, y, clean = read(d)
        m, open_ = batched(nets["operation"].read, d["H"][lo], d["M"]), batched(nets["gate"].read, d["H"][lg], d["M"]) > 0
        A, B, O = to_problem(x, y, m)
        ok = (O == d["o"]) & (((A == d["a"]) & (B == d["b"])) | ((A == d["b"]) & (B == d["a"]) & (O != 1)))
        bare = torch.tensor([not q.endswith(SUFFIX) for q in d["q"]])
        final[s] = {k: round(t.float().mean().item(), 4) for k, t in
                    {"read_right": ok, "with_suffix": ok[~bare], "without_suffix": ok[bare], "two_numbers_rule_ok": clean, "gate_open": open_, "all_of_it": ok & clean & open_}.items()}
        print(f"{s:5s}", final[s], flush=True)
        bad = (~(ok & clean & open_)).nonzero()[:, 0].tolist()
        final[s]["examples"] = [f"{d['q'][i]} -> {A[i]} {'+-*'[O[i]]} {B[i]}, two numbers: {bool(clean[i])}, gate: {bool(open_[i])}" for i in bad[:12]]
        if s != "train":
            print(*final[s]["examples"][:6], sep="\n   ")
    torch.save({k: (l, nets[k].cpu().state_dict()) for k, l in (("numbers", ln), ("operation", lo), ("gate", lg))}, os.path.join(HERE, "checkpoints", "reader.pt"))
    json.dump({"validation": acc, "layers": {"numbers": ln, "operation": lo, "gate": lg}, "final": final}, open(os.path.join(HERE, "results", "read.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
