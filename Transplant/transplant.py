"""
The transplant: Qwen with a trained calculator from Calculator_v2 inside it.

While Qwen processes the message, a gate decides from its activations whether this is a sum the
calculator should answer. If so, two readers take out the numbers and the operation (read.py),
the calculator network works out the answer, and it is written into a later layer, one symbol
per generated token (write.py). If not, nothing is changed. Neither network is retrained.

    python transplant.py "How much is 4729 added to 8164?"     Qwen alone and with the transplant
    python transplant.py --test                                the exams and the 99 + 1 / N121 experiment

Limits of this version: one message at a time (no earlier conversation), exactly two whole
numbers from 0 to 9999 (0 to 99 for x), and counting which symbol comes next is a fixed rule,
not something a network does.
"""
import json
import os
import re
import sys

import torch

from common import EXAM_1, EXAM_2, HERE, OPS, SUFFIX, TEST_PHRASES, TRAIN_PHRASES, VAL_PHRASES, Calculator, Progress, compute, load_lm, prompt, questions, sample
from read import WINDOW, Gate, NumberReader, OperationReader, in_range, not_sums, to_problem
from sentences import EXAM_3_CHAT, EXAM_4_NEAR, EXAM_4_SUMS, EXAM_5_NEAR, EXAM_5_SUMS
from write import SYMBOLS, Writer


class Transplant:
    def __init__(self, tok, lm, calculator, reader="reader.pt"):
        self.tok, self.lm, self.calculator = tok, lm, calculator
        ck = torch.load(os.path.join(HERE, "checkpoints", reader))
        nets = {"numbers": NumberReader(), "operation": OperationReader(ck["operation"][1]["query"].shape[1]), "gate": Gate(ck["gate"][1]["query"].shape[1])}
        for k, net in nets.items():
            net.load_state_dict(ck[k][1]); net.cuda().eval()
        self.numbers, self.operation, self.gate = nets.values()
        self.l_num, self.l_op, self.l_gate = (ck[k][0] for k in nets)
        ck = torch.load(os.path.join(HERE, "checkpoints", "writer.pt"))
        self.l_write, self.writer = ck["layer"], Writer.load(ck)
        assert self.l_write >= max(self.l_num, self.l_op, self.l_gate), "the answer must be written after the question is read"

    def __enter__(self):
        blocks, self.seen = self.lm.model.layers, {}
        self.hooks = [blocks[l - 1].register_forward_hook(lambda m, i, o, l=l: self._see(l, o)) for l in {self.l_num, self.l_op, self.l_gate}]
        self.hooks.append(blocks[self.l_write - 1].register_forward_hook(self._write))
        return self

    def __exit__(self, *_):
        for h in self.hooks:
            h.remove()

    def _see(self, layer, o):
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] > 1:                                  # the question; later calls are single answer tokens
            self.seen[layer] = h[:, -WINDOW:]

    def _write(self, m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        if h.shape[1] > 1:
            mask = self.mask[:, -WINDOW:].bool()
            first, second, two_numbers = self.numbers.read(self.seen[self.l_num], mask)
            self.problem = to_problem(first, second, self.operation.read(self.seen[self.l_op], mask))
            self.result = self.calculator(*self.problem)
            text = [[SYMBOLS.index(c) for c in str(x)] + [11] for x in self.result.tolist()]
            fits = in_range(*self.problem, self.calculator.max_operand).cpu()
            self.on = fits & two_numbers.cpu() & (self.gate.read(self.seen[self.l_gate], mask) > 0).cpu()
            n = max(map(len, text)) + 1
            self.sym = torch.tensor([t + [-1] * (n - len(t)) if on else [-1] * n for t, on in zip(text, self.on.tolist())]).cuda()   # -1 = do not write
            self.step = 0
        if self.step < self.sym.shape[1]:
            h[:, -1] = self.writer(h[:, -1], self.sym[:, self.step])
        self.step += 1


@torch.no_grad()
def say(tok, lm, texts, transplant=None, max_new_tokens=40):
    e = tok([prompt(tok, t) for t in texts], return_tensors="pt", padding=True).to("cuda")
    if transplant:
        transplant.mask = e["attention_mask"]
    out = lm.generate(**e, max_new_tokens=max_new_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
                      repetition_penalty=1.0, pad_token_id=tok.pad_token_id)
    return [t.strip() for t in tok.batch_decode(out[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]


def number(text):
    m = re.search(r"-?\d+", text.replace(",", ""))
    return int(m.group()) if m else None


def right_anywhere(reply, truth):
    """Generous marking: the right number anywhere in the reply counts."""
    return str(truth) in re.findall(r"-?\d+", reply.replace(",", ""))


def run(tok, lm, transplant, texts, label, bs=100):
    """-> Qwen's own replies, the replies with the transplant, and per message: gate open?, (a, b, op) as read"""
    alone, joined, on, read, bar = [], [], [], [], Progress(len(texts))
    for i in range(0, len(texts), bs):
        alone += say(tok, lm, texts[i:i + bs])
        with transplant:
            joined += say(tok, lm, texts[i:i + bs], transplant)
        on += transplant.on.tolist()
        read += zip(*(x.tolist() for x in transplant.problem))
        bar.draw(min(len(texts), i + bs), label)
    bar.clear()
    return alone, joined, on, read


def mean(x):
    x = list(x)
    return round(sum(x) / len(x), 4)


def sums_exam(tok, lm, transplant, phrases, suffix, n, seed, label):
    a, b, o = sample(n, seed)
    q = questions(a, b, o, phrases, seed + 1, suffix)
    P = list(zip(a.tolist(), b.tolist(), o.tolist()))
    truth = [str(compute(*p)) for p in P]
    alone, joined, on, read = run(tok, lm, transplant, q, label)
    qwen = [right_anywhere(s, t) for s, t in zip(alone, truth)]
    # where the gate is open the reply must BE the number; where it is closed it is Qwen's own reply, marked like Qwen's
    ours = [s == t if g else w for s, t, g, w in zip(joined, truth, on, qwen)]
    right_read = [r == p or (p[2] != 1 and r == (p[1], p[0], p[2])) for r, p in zip(read, P)]
    row = lambda pick: {"n": sum(pick), "qwen": mean(x for x, k in zip(qwen, pick) if k), "transplant": mean(x for x, k in zip(ours, pick) if k)}
    kind, by = [re.sub(r"\d+", "#", t.replace(SUFFIX, "")) for t in q], {}
    for k, *v in zip(kind, on, right_read, qwen, ours):
        by.setdefault(phrase_of(k), []).append(v)
    return {"all": row([True] * n), **{OPS[k]: row([p[2] == k for p in P]) for k in range(3)},
            **({"without 'only the number'": row([SUFFIX not in t for t in q]), "with it": row([SUFFIX in t for t in q])} if 0 < suffix < 1 else {}),
            "gate_open": mean(on), "read_right": mean(right_read), "right_when_open_and_read_right": mean(x for x, g, r in zip(ours, on, right_read) if g and r),
            "qwen_right_but_transplant_wrong": sum(x and not y for x, y in zip(qwen, ours)),
            "by_phrasing (gate open, read right, qwen, transplant)": {k: [round(sum(c) / len(c), 2) for c in zip(*v)] for k, v in by.items()},
            "wrong": [f"{t} -> gate {'open' if g else 'closed'}, read {r[0]} {OPS[r[2]]} {r[1]}, said {s!r}" for t, g, r, s, y in zip(q, on, read, joined, ours) if not y][:40]}


def phrase_of(text):
    """Names and things replaced, so that the same sentence is counted together."""
    from sentences import NAMES, THINGS
    return re.sub(r"\b(%s)\b" % "|".join(THINGS), "{t}", re.sub(r"\b(%s)\b" % "|".join(NAMES), "{n}", text))


def off_exam(tok, lm, transplant, q, label):
    """Messages the transplant should leave alone."""
    alone, joined, on, read = run(tok, lm, transplant, q, label)
    return {"n": len(q), "gate_open": sum(on), "reply_identical_to_qwen": sum(x == y for x, y in zip(alone, joined)),
            "identical_among_gate_closed": mean(x == y for x, y, g in zip(alone, joined, on) if not g),
            "opened_on": [f"{t} -> {s!r}" for t, s, g in zip(q, joined, on) if g]}


def neuron_experiment(tok, lm, n_control=10):
    """Does the big model inherit the small one's only mistake, and does the known one-neuron repair cure it?"""
    texts = sorted({p.format(a=99, b=1) + SUFFIX for s in (TRAIN_PHRASES, VAL_PHRASES, TEST_PHRASES, EXAM_1, EXAM_2) for p in s[0]})
    g = torch.Generator().manual_seed(0)
    others = [i for i in torch.randperm(512, generator=g).tolist() if i != 121]
    alive = Calculator("calculator").net
    # controls: other layer-2 neurons that also fire on 99 + 1
    from dataset import encode_inputs
    fires = alive(torch.from_numpy(encode_inputs([99], [1], [0])), return_acts=True)[1]["h2"][0] > 0
    controls = [i for i in others if fires[i]][:n_control]

    def share(transplant):
        out = say(tok, lm, texts) if transplant is None else None
        if transplant is not None:
            with transplant:
                out = say(tok, lm, texts, transplant)
            read = sum((a, b, o) in ((99, 1, 0), (1, 99, 0)) for a, b, o in zip(*(x.tolist() for x in transplant.problem)))
        v = [number(t) for t in out]
        return {"says 100": v.count(100), "says 0": v.count(0), "other": len(v) - v.count(100) - v.count(0),
                **({"read as 99 + 1 or 1 + 99": read, "gate open": sum(transplant.on.tolist())} if transplant else {})}
    res = {"questions": len(texts), "qwen alone": share(None),
           "original calculator": share(Transplant(tok, lm, Calculator("calculator"))),
           "original calculator, N121 off": share(Transplant(tok, lm, Calculator("calculator", off=[(2, 121)])))}
    res["original calculator, another firing neuron off"] = {f"N{i}": share(Transplant(tok, lm, Calculator("calculator", off=[(2, i)]))) for i in controls}
    return res


def main():
    tok, lm = load_lm()
    t = Transplant(tok, lm, Calculator("calculator_d4"))
    if sys.argv[1:] and sys.argv[1] != "--test":
        text = " ".join(sys.argv[1:])
        print("Qwen alone:     ", say(tok, lm, [text])[0])
        with t:
            print("With transplant:", say(tok, lm, [text], t)[0])
        a, b, o = (x.item() for x in t.problem)
        print(f"(gate open: read as {a} {OPS[o]} {b})" if t.on.item() else "(gate closed: Qwen's own reply)")
        return
    chat = json.load(open(os.path.join(HERE, "data", "chat.json")))["exam"]
    res = {"sums": sums_exam(tok, lm, t, EXAM_5_SUMS, 0.5, 1000, 1200, "exam: sums"),
           "near_misses": off_exam(tok, lm, t, not_sums(250, EXAM_5_NEAR, [], 1210)["q"], "exam: near-misses"),
           "chat_handwritten": off_exam(tok, lm, t, EXAM_3_CHAT, "exam: chat"),
           "chat_by_qwen": off_exam(tok, lm, t, not_sums(0, EXAM_4_NEAR, chat, 820)["q"], "exam: more chat"),
           "exam_4_again": sums_exam(tok, lm, t, EXAM_4_SUMS, 0.5, 400, 900, "exam 4 again")}
    for k, v in res.items():
        print(k, json.dumps({x: y for x, y in v.items() if x not in ("wrong", "opened_on")}, indent=1), *(v.get("opened_on") or v.get("wrong") or [])[:10], sep="\n  ")
    exp = neuron_experiment(tok, lm)
    print(json.dumps(exp, indent=1))
    json.dump({"layers": {"numbers": t.l_num, "operation": t.l_op, "gate": t.l_gate, "write": t.l_write}, **res, "neuron_121": exp},
              open(os.path.join(HERE, "results", "transplant.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
