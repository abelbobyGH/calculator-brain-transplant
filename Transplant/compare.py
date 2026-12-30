"""
The comparison. Every contestant gets the same messages: exam 5 (1,000 sums, 250 near-misses) and
619 chat messages.

    qwen          Qwen alone
    transplant    Qwen + connections + the trained 4-digit calculator
    old_gate      the same, with the gate as it was before its repair
    untrained_*   the same connections, but a calculator of the same shape with random weights (3 seeds)
    finetuned     Qwen after ordinary fine-tuning (finetune.py), without any calculator

    python compare.py base         qwen, transplant, old gate and the untrained calculators
    python compare.py finetuned    the fine-tuned Qwen
    python compare.py plain        arithmetic only: "What is a + b?" with the longest numbers, for the three main contestants (or only those named after it)
    python compare.py long         Qwen alone on the sums again, with room for 300 tokens of working instead of 40
    python compare.py table        put the results next to each other

Marking is the generous one for everybody: the right number anywhere in the reply counts.
"""
import json
import math
import os
import re
import sys
import time

import torch
import torch.nn.functional as F

from common import HERE, OPS, SUFFIX, Calculator, bigcalc, compute, load_lm, questions, sample
from finetune import batch, load_lora
from read import not_sums
from sentences import EXAM_3_CHAT, EXAM_4_NEAR, EXAM_5_NEAR, EXAM_5_SUMS
from transplant import Transplant, phrase_of, right_anywhere, say


def messages():
    a, b, o = sample(1000, 1200)                                          # the same draw as transplant.py --test
    chat = json.load(open(os.path.join(HERE, "data", "chat.json")))["exam"]
    return {"sums": questions(a, b, o, EXAM_5_SUMS, 1201, 0.5), "near": not_sums(250, EXAM_5_NEAR, [], 1210)["q"],
            "chat": EXAM_3_CHAT + not_sums(0, EXAM_4_NEAR, chat, 820)["q"]}, list(zip(a.tolist(), b.tolist(), o.tolist()))


def ask(tok, lm, transplant=None):
    q, t0, out = messages()[0], time.time(), {}
    for k, texts in q.items():
        out[k] = []
        for i in range(0, len(texts), 125):
            if transplant:
                with transplant:
                    out[k] += say(tok, lm, texts[i:i + 125], transplant)
            else:
                out[k] += say(tok, lm, texts[i:i + 125])
        print(f"  {k}: {len(texts)} answered, {time.time() - t0:.0f}s", flush=True)
    return out


@torch.no_grad()
def surprise(tok, lm, texts, replies):
    """How unlikely a model finds Qwen's original chat replies: mean loss per token. Higher = it has drifted further."""
    total = n = 0
    for i in range(0, len(texts), 40):
        ids, mask, lab = batch(tok, list(zip(texts[i:i + 40], replies[i:i + 40])))
        here = lab[:, 1:] >= 0
        h = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1][here]
        total += F.cross_entropy(lm.lm_head(h).float(), lab[:, 1:][here], reduction="sum").item(); n += here.sum().item()
    return total / n


def untrained(seed):
    """The 4-digit calculator's shape with fresh random weights."""
    c = Calculator("calculator_d4")
    torch.manual_seed(seed)
    c.net = bigcalc.BigCalculator(c.net.hidden, c.net.fmt).eval()
    return c


def save(name, out, **extra):
    path = os.path.join(HERE, "results", "compare_replies.json")
    all_ = json.load(open(path)) if os.path.exists(path) else {}
    all_[name] = {**out, **extra}
    json.dump(all_, open(path, "w"), indent=0)


def interval(k, n, z=1.96):
    """95% Wilson interval for k right out of n."""
    p, c = k / n, z * z / n
    m, w = (p + c / 2) / (1 + c), z * math.sqrt(p * (1 - p) / n + c / 4 / n) / (1 + c)
    return round(m - w, 3), round(m + w, 3)


def table():
    R = json.load(open(os.path.join(HERE, "results", "compare_replies.json")))
    q, P = messages()
    truth, base, res = [compute(*p) for p in P], R["qwen"], {}
    kind = [phrase_of(re.sub(r"\d+", "#", t)).split(" Reply with")[0] for t in q["sums"]]
    for name, r in R.items():
        ok = [right_anywhere(s, t) for s, t in zip(r["sums"], truth)]
        part = lambda pick: round(sum(x for x, k in zip(ok, pick) if k) / sum(pick), 3)
        by = {}
        for k, x in zip(kind, ok):
            by.setdefault(k, []).append(x)
        big = [max(p[:2]) > 999 for p in P]
        res[name] = {
            "sums_right": sum(ok) / len(ok), "interval": interval(sum(ok), len(ok)), **{OPS[k]: part([p[2] == k for p in P]) for k in range(3)},
            "+ and - up to 3 digits": part([p[2] != 2 and not g for p, g in zip(P, big)]), "+ and - with 4 digits": part([p[2] != 2 and g for p, g in zip(P, big)]),
            "near_same": sum(x == y for x, y in zip(r["near"], base["near"])), "chat_same": sum(x == y for x, y in zip(r["chat"], base["chat"])),
            "chat_only_a_number": sum(x.replace(",", "").lstrip("-").isdigit() and not y.replace(",", "").lstrip("-").isdigit() for x, y in zip(r["chat"], base["chat"])),
            **{k: v for k, v in r.items() if k not in q}, "worst_sentences": sorted((round(sum(v) / len(v), 2), k) for k, v in by.items())[:6],
            "off_by": sorted_errors(r["sums"], truth, ok)}
    json.dump(res, open(os.path.join(HERE, "results", "compare.json"), "w"), indent=1)
    for k, v in res.items():
        print(k, json.dumps(v))


def sorted_errors(replies, truth, ok):
    """Among wrong replies that are just a number: how many have the right length and only one or two wrong digits?"""
    wrong = [(s.replace(",", ""), str(t)) for s, t, k in zip(replies, truth, ok) if not k]
    num = [(s, t) for s, t in wrong if s.lstrip("-").isdigit()]
    near = sum(len(s) == len(t) and sum(x != y for x, y in zip(s, t)) <= 2 for s, t in num)
    return {"wrong": len(wrong), "just_a_number": len(num), "at most 2 digits wrong": near}


def long():
    q, P = messages()
    tok, lm = load_lm()
    order, said = sorted(range(1000), key=lambda i: len(q["sums"][i])), [""] * 1000
    for i in range(0, 1000, 125):
        idx = order[i:i + 125]
        for j, r in zip(idx, say(tok, lm, [q["sums"][j] for j in idx], max_new_tokens=300)):
            said[j] = r
    res = {}
    for label, pick in (("all", lambda t: True), ("with 'only the number'", lambda t: SUFFIX in t), ("without", lambda t: SUFFIX not in t)):
        k = [i for i in range(1000) if pick(q["sums"][i])]
        truth = [str(compute(*P[i])) for i in k]
        numbers = [re.findall(r"-?\d+", said[i].replace(",", "")) for i in k]
        res[label] = {"n": len(k), "right_anywhere": sum(t in n for t, n in zip(truth, numbers)) / len(k),
                      "right_as_last_number": sum(n[-1:] == [t] for t, n in zip(truth, numbers)) / len(k)}
    print(json.dumps(res, indent=1))
    json.dump({"scores": res, "replies": said}, open(os.path.join(HERE, "results", "compare_qwen_long.json"), "w"), indent=0)


def plain(n=300):
    """A sentence everybody knows, 4-digit numbers for + and - and 2-digit numbers for x: only the arithmetic is tested."""
    g, path = torch.Generator().manual_seed(950), os.path.join(HERE, "results", "compare_plain.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    draw = lambda lo, hi: torch.randint(lo, hi + 1, (n,), generator=g).tolist()
    P = {o: list(zip(*((draw(1000, 9999), draw(1000, 9999)) if o < 2 else (draw(10, 99), draw(10, 99))))) for o in range(3)}
    for name in sys.argv[2:] or ("qwen", "transplant", "finetuned"):
        tok, lm = load_lora(os.path.join(HERE, "checkpoints", "lora.pt")) if name == "finetuned" else load_lm()
        t = Transplant(tok, lm, Calculator("calculator_d4")) if name == "transplant" else None
        res[name] = {"examples": []}
        for o, pairs in P.items():
            texts = [f"What is {a} {OPS[o]} {b}?" for a, b in pairs]
            if t:
                said, on = [], []
                for part in (texts[:150], texts[150:]):
                    with t:
                        said += say(tok, lm, part, t)
                    on += t.on.tolist()
            else:
                said = say(tok, lm, texts[:150]) + say(tok, lm, texts[150:])
            ok = [right_anywhere(s, compute(a, b, o)) for s, (a, b) in zip(said, pairs)]
            res[name][OPS[o]] = {"right": sum(ok), "of": n, "interval": interval(sum(ok), n)}
            if t:
                res[name][OPS[o]].update(gate_open=sum(on), right_when_open=sum(k for k, g in zip(ok, on) if g))
            res[name]["examples"] += [f"{x} said {s!r}, right is {compute(a, b, o)}" for x, s, k, (a, b) in zip(texts, said, ok, pairs) if not k][:4]
        print(name, json.dumps(res[name]), flush=True)
        del tok, lm, t; torch.cuda.empty_cache()
    json.dump(res, open(path, "w"), indent=1)


def main():
    what = sys.argv[1]
    if what == "table":
        return table()
    if what == "long":
        return long()
    if what == "plain":
        return plain()
    if what == "finetuned":
        tok, lm = load_lora(os.path.join(HERE, "checkpoints", "lora.pt"))
        base = json.load(open(os.path.join(HERE, "results", "compare_replies.json")))["qwen"]
        save("finetuned", ask(tok, lm), chat_surprise=surprise(tok, lm, messages()[0]["chat"], base["chat"]))
        return
    tok, lm = load_lm()
    out = ask(tok, lm)
    save("qwen", out, chat_surprise=surprise(tok, lm, messages()[0]["chat"], out["chat"]))
    trained = Calculator("calculator_d4")
    for name, t in [("transplant", (trained,)), ("old_gate", (trained, "reader_before_fix.pt"))] + [(f"untrained_{s}", (untrained(s),)) for s in range(3)]:
        print(name, flush=True)
        save(name, ask(tok, lm, Transplant(tok, lm, *t)))


if __name__ == "__main__":
    main()
