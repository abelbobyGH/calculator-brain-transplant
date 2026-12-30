"""
Answers one message with the transplant (or without it) and records what really happened inside, for the demo page.

Everything the page draws comes from here: no number is made up for the show.
  * tokens      the pieces of the message, how close each one is to a digit, and where the gate looked
  * gate, op    their scores
  * calc        which cells of the calculator fired, and the strongest connections between them
  * frames      the 896 signals on each of Qwen's 24 floors (layers), at the place where the reply is formed
  * lens        what Qwen would say if it had to speak right after that floor, with and without the transplant
"""
import base64
import json
import os
import sys

import torch

DEMO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(DEMO))
from common import HERE, TRAIN_PHRASES, Calculator, bigcalc, compute, encode_inputs, load_lm, prompt, questions, sample    # noqa: E402
from read import WINDOW, in_range                                                                                         # noqa: E402
from transplant import Transplant, right_anywhere                                                                         # noqa: E402
from write import SYMBOLS, symbol_ids                                                                                     # noqa: E402

MAX_TOKENS = 48                 # the readers look at the last 56 tokens, 7 of them markers: longer messages would be cut off


class TooLong(ValueError):
    pass


def b64(t):
    return base64.b64encode(t.to(torch.uint8).cpu().numpy().tobytes()).decode()


class Brain:
    def __init__(self, stage=lambda s: None):
        stage("Waking up the big brain (Qwen, 494 million connections)")
        self.tok, self.lm = load_lm()
        stage("Attaching the small brain")
        self.calcs = {}
        self.t = Transplant(self.tok, self.lm, self.calculator("calculator_d4"))
        self.ids_of = symbol_ids(self.tok).cuda()
        self.floors = len(self.lm.model.layers)
        path = os.path.join(DEMO, "data", "stats.pt")
        if not os.path.exists(path):
            stage("Measuring what 'normal' looks like on every floor (only the first time)")
            torch.save(self.measure(), path)
        self.stats = {k: tuple(x.cuda() for x in v) for k, v in torch.load(path).items()}

    def calculator(self, name, off=()):
        key = (name, tuple(map(tuple, off)))
        if key not in self.calcs:
            self.calcs[key] = Calculator(name, off=key[1])
        return self.calcs[key]

    # ---- looking inside ----
    def states(self, ids, n, write=None):
        """Runs Qwen on `ids` -> signals after every floor at the last n places: (floors, rows, n, 896). `write(h)` edits the write floor."""
        got = [None] * self.floors

        def look(l):
            def hook(m, i, o):
                h = o[0] if isinstance(o, tuple) else o
                if write and l == self.t.l_write - 1:
                    write(h)
                got[l] = h[:, -n:].clone()
            return hook
        hooks = [b.register_forward_hook(look(l)) for l, b in enumerate(self.lm.model.layers)]
        try:
            self.lm.model(input_ids=ids, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return torch.stack(got)

    @torch.no_grad()
    def measure(self, n=240):
        """Mean and spread of every signal, where a reply starts and inside replies. The page shows how unusual a signal is."""
        keep = json.load(open(os.path.join(HERE, "data", "keep_replies.json"), encoding="utf-8"))
        pairs = list(keep.items())[:: max(1, len(keep) // n)][:n]
        a, b, o = sample(n, 77)
        start, word = [], []
        for q in questions(a, b, o, TRAIN_PHRASES, 78, 0.5) + [q for q, _ in pairs]:
            start.append(self.states(self.tok(prompt(self.tok, q), return_tensors="pt")["input_ids"].cuda(), 1)[:, 0].float())
        for q, r in pairs:
            tail = self.tok(r)["input_ids"][:24]
            if tail:
                word.append(self.states(torch.tensor([self.tok(prompt(self.tok, q))["input_ids"] + tail]).cuda(), len(tail))[:, 0].float())
        out = {}
        for k, v in (("start", torch.cat(start, 1)), ("word", torch.cat(word, 1))):
            out[k] = (v.mean(1).cpu(), v.std(1).cpu() + 1e-6)
        return out

    def glow(self, h, kind):
        """(floors, 896) signals -> 0..255: how far each one is from its usual value (255 = 4 spreads or more)."""
        mean, std = self.stats[kind]
        return ((h.float() - mean).abs() / std / 4).clamp(0, 1) * 255

    def word(self, i):
        s = self.tok.decode([i])
        return "(end)" if i in (self.tok.eos_token_id, self.tok.pad_token_id) else s

    def lens(self, h):
        """(floors, 896) -> [word, probability] if Qwen had to speak right after each floor."""
        p, i = self.lm.lm_head(self.lm.model.norm(h)).float().softmax(-1).max(-1)
        return [[self.word(a), round(b, 3)] for a, b in zip(i.tolist(), p.tolist())]

    # ---- the calculator ----
    def inside_calculator(self, calc, a, b, o):
        net = calc.net
        x = bigcalc.encode(*(torch.tensor([v]) for v in (a, b, o)), net.fmt) if calc.big else torch.from_numpy(encode_inputs([a], [b], [o]))
        D = net.fmt.D if calc.big else 3
        logits, acts = net(x, return_acts=True)
        x, h1, h2 = x[0], acts["h1"][0], acts["h2"][0]
        sign, digit = net.split_logits(logits)
        win = [int(sign.argmax())] + [2 + 10 * k + int(d) for k, d in enumerate(digit[0].argmax(-1))]

        def strongest(W, src, targets, k):
            """The k largest contributions weight x signal that push a firing cell up: [from, to, strength]"""
            c = (W * src)[targets].clamp(min=0)
            v, at = c.flatten().topk(min(k, int((c > 0).sum())))
            return [[int(i % W.shape[1]), int(targets[i // W.shape[1]]), round(float(s / v[0]), 2)] for i, s in zip(at, v)]
        top = lambda h, k: h.topk(k)[1]
        return {"digits": D, "input": x.nonzero()[:, 0].tolist(), "h": [b64(h / h.max().clamp(min=1e-6) * 255) for h in (h1, h2)],
                "firing": [int((h > 0).sum()) for h in (h1, h2)],
                "slots": [[round(v, 3) for v in d.softmax(-1).tolist()] for d in digit[0]], "minus": round(float(sign[0].softmax(-1)[1]), 3),
                "edges": [strongest(net.layers[0].weight, x, top(h1, 90), 150), strongest(net.layers[1].weight, h1, top(h2, 90), 200),
                          strongest(net.readout.weight, h2, torch.tensor(win), 130)]}

    # ---- one message ----
    @torch.no_grad()
    def ask(self, text, on=True, calculator="calculator_d4", off=(), max_new=160):
        """Yields events: first "trace" (everything inside), then "word" while Qwen alone is talking, then "done"."""
        t, text = self.t, " ".join(text.replace("<|", "< |").split())
        t.calculator = calc = self.calculator(calculator, off)
        full = prompt(self.tok, text)
        e = self.tok(full, return_tensors="pt", return_offsets_mapping=True)
        ids, start = e["input_ids"].cuda(), full.index("<|im_start|>user\n") + len("<|im_start|>user\n")
        mine = [i for i, (x, y) in enumerate(e["offset_mapping"][0].tolist()) if x >= start and y <= start + len(text) and y > x]
        if len(mine) > MAX_TOKENS:
            raise TooLong(f"That message has {len(mine)} pieces. This demo can follow at most {MAX_TOKENS}: about one or two sentences.")

        t.mask = torch.ones_like(ids)
        with t:
            self.lm.model(input_ids=ids, use_cache=False)
        mask, back = t.mask[:, -WINDOW:].bool(), ids.shape[1] - min(WINDOW, ids.shape[1])
        num, gate, op = (t.seen[l][:, -WINDOW:] for l in (t.l_num, t.l_gate, t.l_op))
        near, which = (x[0].tolist() for x in t.numbers.distance(num).min(-1))
        look = [net.look(h, mask)[1][0].mean(-1).tolist() for net, h in ((t.gate, gate), (t.operation, op))]
        score, two = t.gate.read(gate, mask).item(), bool(t.numbers.read(num, mask)[2])
        limit = t.numbers.limit.item()
        a, b, o = (x.item() for x in t.problem)
        fits, open_ = bool(in_range(*t.problem, calc.max_operand)), bool(t.on) and on
        pieces = [[text[e["offset_mapping"][0][i][0] - start:e["offset_mapping"][0][i][1] - start], round(near[i - back], 2),
                   which[i - back] if near[i - back] < limit else -1, round(look[0][i - back], 4), round(look[1][i - back], 4)] for i in mine]

        # the same places once more, side by side: row 0 with the answer written in, row 1 without
        sym = t.sym[0][t.sym[0] >= 0] if open_ else torch.zeros(0, dtype=torch.long)
        n = max(1, len(sym))
        seq = torch.cat([ids[0], self.ids_of[sym[:-1]]]) if open_ else ids[0]

        def write(h):
            if open_:
                h[0, -n:] = t.writer(h[0, -n:], sym)
        H = self.states(seq.expand(2, -1) if open_ else seq[None], n, write)
        said = self.lm.lm_head(self.lm.model.norm(H[-1, 0])).argmax(-1)
        if open_:
            assert (said == self.ids_of[sym]).all(), "the written answer did not come out"
        kind = ["start"] + ["word"] * (n - 1)
        W = t.l_write - 1
        frames = torch.stack([self.glow(H[:, 0, k], kind[k]) for k in range(n)])
        moved = torch.stack([((H[W:, 0, k] - H[W:, -1, k]).float().abs() / self.stats[kind[k]][1][W:] / 4).clamp(0, 1) * 255 for k in range(n)])
        reply = "".join(SYMBOLS[s] for s in sym[:-1].tolist())
        yield {"type": "trace", "text": text, "on": on, "open": open_, "pieces": pieces, "limit": round(limit, 2),
               "gate": {"score": round(score, 2), "two_numbers": two, "in_range": fits},
               "op": [round(v, 4) for v in t.operation(op, mask)[0].softmax(-1).tolist()],
               "problem": [a, b, o], "result": t.result.item(), "truth": compute(a, b, o),
               "calc": self.inside_calculator(calc, a, b, o) if open_ else None, "off": [list(x) for x in off], "calculator": calculator,
               "symbols": [SYMBOLS[s] for s in sym.tolist()][:-1], "reply": reply if open_ else None,
               "frames": b64(frames), "moved": b64(moved) if open_ else None,
               "lens": [{"with": self.lens(H[:, 0, k]) if open_ else None, "alone": self.lens(H[:, -1, k])} for k in range(n)]}

        # Qwen alone, one word at a time. With the gate closed this IS the reply: nothing was changed.
        said, cache, nxt = [], None, ids
        glow = {}
        hooks = [] if open_ else [block.register_forward_hook(lambda m, i, o, l=l: glow.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0, -1])) for l, block in enumerate(self.lm.model.layers)]
        try:
            for k in range(max_new):
                out = self.lm(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
                if nxt.item() in (self.tok.eos_token_id, self.tok.pad_token_id):
                    break
                said.append(nxt.item())
                ev = {"type": "word", "text": self.tok.decode(said)}
                if not open_ and k:
                    ev["frame"] = b64(self.glow(torch.stack([glow[l] for l in range(self.floors)]), "word"))
                yield ev
            else:
                k = -1
        finally:
            for h in hooks:
                h.remove()
        alone = self.tok.decode(said).strip()
        yield {"type": "done", "alone": alone, "cut": k == -1, "alone_right": right_anywhere(alone, compute(a, b, o)) if open_ else None}
