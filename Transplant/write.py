"""
WRITE: make the language model say a chosen number by changing its activations.

For each symbol s it may have to say (0-9, "-", end of answer) there is one direction in the
activations of one layer. To write s, the model's own opinion is removed (the part of the
activation inside the space spanned by those 12 directions) and the direction for s is put in:

    h  ->  h - B B^T (h - mean) + strength * (centre_s - mean)

`centre_s` is simply the average activation when the model itself is about to say s, so
nothing is trained: the model is told the symbol in its own code. The blocks after that layer,
which are untouched, turn it into words.

A second version starts from the same directions and trains only them (12 x 896 numbers, the
language model stays frozen) to make the intended symbol come out.

Test: random target numbers that have NOTHING to do with the question. The layer and strength
are chosen on a validation set, the reported numbers use new questions and new targets.
"""
import json
import os

import torch

from common import HERE, TRAIN_PHRASES, VAL_PHRASES, Progress, load_lm, prompt, questions, sample
from sentences import EXAM_3_SUMS, EXAM_4_SUMS, STORIES_TRAIN

LAYERS = [20, 22, 23]
STRENGTHS = [2.0, 2.5]
TUNE_LAYERS = [20, 22]
SENTENCES = {op: TRAIN_PHRASES[op] + STORIES_TRAIN[op] * 8 for op in range(3)}      # half of them end with "Reply with only the number."
SYMBOLS = list("0123456789-") + ["<|im_end|>"]


def symbol_ids(tok):
    ids = [tok.convert_tokens_to_ids(s) for s in SYMBOLS]
    assert [tok(str(d))["input_ids"] for d in range(10)] == [[i] for i in ids[:10]] and tok("-7")["input_ids"] == [ids[10], ids[7]]
    return torch.tensor(ids)


def random_numbers(n, seed):
    """Unrelated target numbers of every length, a third of them negative."""
    g = torch.Generator().manual_seed(seed)
    length = torch.randint(1, 6, (n,), generator=g)
    x = (torch.rand(n, generator=g, dtype=torch.float64) * 10 ** length).long()
    return torch.where(torch.rand(n, generator=g) < 1 / 3, -x, x)


def answer_batch(tok, texts, numbers):
    """Prompts followed by the digits of `numbers`, padded so the answers start at the same place.
    -> ids, mask, symbols (n, T): index of the symbol that has to come out at each answer step, -1 after the end."""
    e = tok([prompt(tok, t) for t in texts], return_tensors="pt", padding=True)
    s = [[SYMBOLS.index(c) for c in str(x)] + [11] for x in numbers.tolist()]
    T = max(map(len, s))
    sym = torch.tensor([x + [-1] * (T - len(x)) for x in s])
    fed = symbol_ids(tok)[sym[:, :-1].clamp(min=0)]
    ids = torch.cat([e["input_ids"], fed], 1)
    mask = torch.cat([e["attention_mask"], (sym[:, :-1] >= 0).long()], 1)
    return ids.cuda(), mask.cuda(), sym.cuda()


class Writer:
    """The write edit for one layer."""

    def __init__(self, centres, strength):
        self.mean = centres.mean(0)
        self.shift = centres - self.mean                                     # one row per symbol
        self.basis = torch.linalg.qr(self.shift[:-1].T)[0]                   # 12 centred points span 11 directions
        self.strength = strength

    def cuda(self):
        self.mean, self.shift, self.basis = self.mean.cuda(), self.shift.cuda(), self.basis.cuda()
        return self

    @classmethod
    def load(cls, ck):
        w = cls.__new__(cls)
        w.mean, w.shift, w.basis, w.strength = ck["mean"].cuda(), ck["shift"].cuda(), ck["basis"].cuda(), 1.0
        return w

    def __call__(self, h, sym):
        """h (..., dim), sym (...): -1 leaves the activation alone."""
        x = h.float()
        new = x - (x - self.mean) @ self.basis @ self.basis.T + self.strength * self.shift[sym.clamp(min=0)]
        return torch.where((sym >= 0)[..., None], new, x).to(h.dtype)


@torch.no_grad()
def centres(tok, lm, layers, n=2400, bs=120):
    """Average activation, per layer and symbol, where the model itself is about to say that symbol."""
    a, b, o = sample(n, seed=300)
    q, x = questions(a, b, o, SENTENCES, 301, suffix=0.5), random_numbers(n, seed=302)
    ids_of = symbol_ids(tok).cuda()
    total, count = torch.zeros(len(layers), 12, lm.config.hidden_size, device="cuda"), torch.zeros(12, device="cuda")
    bar = Progress(n)
    for i in range(0, n, bs):
        ids, mask, sym = answer_batch(tok, q[i:i + bs], x[i:i + bs])
        out = lm(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True, logits_to_keep=sym.shape[1])
        said = out.logits.argmax(-1)
        for s in range(12):
            here = (said == ids_of[s]) & (sym >= 0)
            count[s] += here.sum()
            for k, l in enumerate(layers):
                total[k, s] += out.hidden_states[l][:, -sym.shape[1]:][here].float().sum(0)
        bar.draw(i + bs, "averaging activations")
    bar.clear()
    print("examples per symbol:", dict(zip(SYMBOLS, count.int().tolist())), flush=True)
    return total / count.clamp(min=1)[None, :, None]


@torch.no_grad()
def success(tok, lm, writer, layer, q, x, bs=100):
    """Share of answers said exactly as written, and share of single symbols. writer=None: no edit (chance level)."""
    ids_of, right, symbols = symbol_ids(tok).cuda(), [], []
    state = {}

    def edit(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        h[:, -state["sym"].shape[1]:] = writer(h[:, -state["sym"].shape[1]:], state["sym"])
    hook = lm.model.layers[layer - 1].register_forward_hook(edit) if writer else None
    for i in range(0, len(q), bs):
        ids, mask, state["sym"] = answer_batch(tok, q[i:i + bs], x[i:i + bs])
        sym = state["sym"]
        said = lm(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=sym.shape[1]).logits.argmax(-1)
        ok = (said == ids_of[sym.clamp(min=0)]) | (sym < 0)
        right.append(ok.all(1)); symbols.append(ok[sym >= 0])
    if hook:
        hook.remove()
    return torch.cat(right).float().mean().item(), torch.cat(symbols).float().mean().item()


def tune(tok, lm, writer, layer, steps=90, bs=64, lr=0.03, scale=1024.0):
    """Train the writer's 12 directions only. `scale` keeps the half-precision gradients from vanishing."""
    ids_of, writer.shift, writer.strength = symbol_ids(tok).cuda(), (writer.shift * writer.strength).requires_grad_(True), 1.0
    a, b, o = sample(steps * bs, seed=310)
    q, x = questions(a, b, o, SENTENCES, 311, suffix=0.5), random_numbers(steps * bs, seed=312)
    opt = torch.optim.Adam([writer.shift], lr=lr * writer.shift.std().item() * 3)
    sched, state, bar = torch.optim.lr_scheduler.OneCycleLR(opt, opt.param_groups[0]["lr"], total_steps=steps), {}, Progress(steps)

    def edit(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        n = state["sym"].shape[1]
        new = torch.cat([h[:, :-n], writer(h[:, -n:], state["sym"])], 1)
        return (new, *o[1:]) if isinstance(o, tuple) else new
    hook = lm.model.layers[layer - 1].register_forward_hook(edit)
    for k in range(steps):
        ids, mask, state["sym"] = answer_batch(tok, q[k * bs:(k + 1) * bs], x[k * bs:(k + 1) * bs])
        sym = state["sym"]
        logits = lm(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=sym.shape[1]).logits[sym >= 0].float()
        loss = torch.nn.functional.cross_entropy(logits, ids_of[sym[sym >= 0]])
        opt.zero_grad(); (loss * scale).backward()
        writer.shift.grad /= scale
        assert writer.shift.grad.isfinite().all(), "gradient overflow: lower `scale`"
        opt.step(); sched.step()
        bar.draw(k + 1, f"tuning layer {layer}", f" | loss {loss.item():.4f}")
    bar.clear(); hook.remove()
    writer.shift = writer.shift.detach()
    return writer


def main():
    tok, lm = load_lm()
    C = centres(tok, lm, LAYERS)

    def problems(n, phrases, seed):
        a, b, o = sample(n, seed)
        return questions(a, b, o, phrases, seed + 1, suffix=0.5), random_numbers(n, seed + 2)

    val, res = problems(300, {op: VAL_PHRASES[op] + EXAM_3_SUMS[op] for op in range(3)}, 400), {}
    for k, l in enumerate(LAYERS):
        for s in STRENGTHS:
            res[f"{l}/{s:g}"] = success(tok, lm, Writer(C[k], s), l, *val)
        print(f"layer {l}: whole number said as written, strength " + "  ".join(f"{s:g}: {res[f'{l}/{s:g}'][0]:.3f}" for s in STRENGTHS), flush=True)
    best = max(res, key=lambda k: res[k][0])
    l, st = int(best.split("/")[0]), float(best.split("/")[1])
    plain = (l, Writer(C[LAYERS.index(l)], st))
    tuned = {}
    for l in TUNE_LAYERS:
        st = max(STRENGTHS, key=lambda s: res[f"{l}/{s:g}"][0])
        tuned[l] = tune(tok, lm, Writer(C[LAYERS.index(l)], st), l)
        res[f"{l}/tuned"] = success(tok, lm, tuned[l], l, *val)
        print(f"layer {l} tuned: {res[f'{l}/tuned'][0]:.3f}", flush=True)
    l = max(TUNE_LAYERS, key=lambda l: res[f"{l}/tuned"][0])                  # a tie goes to the earlier layer
    test = problems(1000, EXAM_4_SUMS, 500)
    final = {"untrained": {"layer": plain[0], "strength": plain[1].strength, "result": success(tok, lm, plain[1], plain[0], *test)},
             "tuned": {"layer": l, "result": success(tok, lm, tuned[l], l, *test)}, "no_edit": success(tok, lm, None, l, *test)}
    print("other phrasings, unrelated targets (whole number, single symbol):", json.dumps(final, indent=1))
    w = tuned[l]
    torch.save({"layer": l, "mean": w.mean.cpu(), "shift": w.shift.cpu(), "basis": w.basis.cpu()}, os.path.join(HERE, "checkpoints", "writer.pt"))
    json.dump({"validation": res, "final": final, "n_test": 1000}, open(os.path.join(HERE, "results", "write.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
