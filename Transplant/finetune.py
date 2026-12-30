"""
The rival: ordinary fine-tuning of Qwen (LoRA), given a fair chance against the transplant.

  * Same training sentences as the transplant's readers and writer, but fresh random numbers in
    every batch, so it sees far more different sums than they did.
  * One third of every batch are the messages the gate learned to leave alone, with Qwen's own
    original reply as the target: this is what keeps the rest of the model in place.
  * Stopped by the clock, so that it can get the same GPU time as the calculator and its connections.

    python finetune.py --minutes 40 --rank 32 --targets all --lr 3e-4 --out lora
"""
import argparse
import json
import os
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import HERE, VAL_PHRASES, compute, load_lm, prompt, questions, sample
from progress import fmt_time
from read import not_sums
from sentences import EXAM_3_SUMS, NEAR_TRAIN
from transplant import right_anywhere, say
from write import SENTENCES

TARGETS = {"qv": ["q_proj", "v_proj"], "all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}


class LoRA(nn.Module):
    """A frozen linear layer plus a trainable low-rank correction (starts at zero)."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.down = nn.Parameter(torch.randn(base.in_features, rank, device="cuda") / rank ** 0.5 / base.in_features ** 0.5 * 4)
        self.up = nn.Parameter(torch.zeros(rank, base.out_features, device="cuda"))

    def forward(self, x):
        return self.base(x) + (x @ self.down.to(x.dtype)) @ self.up.to(x.dtype)


def add_lora(lm, rank, targets):
    for block in lm.model.layers:
        for part in (block.self_attn, block.mlp):
            for name in TARGETS[targets]:
                if hasattr(part, name):
                    setattr(part, name, LoRA(getattr(part, name), rank))
    return [p for p in lm.parameters() if p.requires_grad]


def load_lora(path):
    """Qwen with a saved fine-tuning applied."""
    ck = torch.load(path)
    tok, lm = load_lm()
    for p, v in zip(add_lora(lm, ck["rank"], ck["targets"]), ck["params"]):
        p.data = v.cuda()
    return tok, lm


def keep_replies(tok, lm):
    """The gate's training non-sums with Qwen's own replies (made once)."""
    path = os.path.join(HERE, "data", "keep_replies.json")
    if not os.path.exists(path):
        q = not_sums(2800, NEAR_TRAIN, json.load(open(os.path.join(HERE, "data", "chat.json")))["train"], 130)["q"]
        order, out = sorted(range(len(q)), key=lambda i: len(q[i])), {}
        for i in range(0, len(q), 150):
            texts = [q[j] for j in order[i:i + 150]]
            out.update(zip(texts, say(tok, lm, texts)))
        json.dump(out, open(path, "w"), indent=0)
    return list(json.load(open(path)).items())


def batch(tok, pairs):
    """Left-padded prompt + reply; labels only on the reply. A reply cut off at 40 tokens gets no end mark."""
    end = tok.convert_tokens_to_ids("<|im_end|>")
    rows = []
    for text, reply in pairs:
        p, r = tok(prompt(tok, text))["input_ids"], tok(reply)["input_ids"]
        rows.append((p, r + [end] if len(r) < 39 else r))
    T = max(len(p) + len(r) for p, r in rows)
    ids, mask, lab = torch.full((len(rows), T), tok.pad_token_id), torch.zeros(len(rows), T, dtype=torch.long), torch.full((len(rows), T), -100)
    for i, (p, r) in enumerate(rows):
        ids[i, T - len(p) - len(r):] = torch.tensor(p + r); mask[i, T - len(p) - len(r):] = 1; lab[i, T - len(r):] = torch.tensor(r)
    return ids.cuda(), mask.cuda(), lab.cuda()


def validate(tok, lm, n=300):
    a, b, o = sample(n, 400)
    q = questions(a, b, o, {k: VAL_PHRASES[k] + EXAM_3_SUMS[k] for k in range(3)}, 401, suffix=0.5)
    return sum(right_anywhere(s, compute(*p)) for s, p in zip(sum((say(tok, lm, q[i:i + 150]) for i in range(0, n, 150)), []), zip(a.tolist(), b.tolist(), o.tolist()))) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=40); ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--targets", default="all", choices=TARGETS); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=36); ap.add_argument("--checks", type=int, default=8); ap.add_argument("--out", default="lora")
    args = ap.parse_args()
    tok, lm = load_lm()
    keep = keep_replies(tok, lm)
    params = add_lora(lm, args.rank, args.targets)
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler, rng = torch.amp.GradScaler("cuda", init_scale=1024.0), random.Random(0)
    budget, used, steps, seen, hist, losses, last = args.minutes * 60, 0.0, 0, 0, [], [], 0.0
    torch.manual_seed(0)
    print(f"LoRA rank {args.rank} on {args.targets}: {n_params / 1e6:.2f}M trainable numbers, {len(keep)} messages to leave alone", flush=True)
    while used < budget:
        t0 = time.time()                                                  # only training is on the clock, not the checks
        k = args.bs * 2 // 3
        opt.zero_grad(); step_loss = 0.0
        a, b, o = sample(k, 10 ** 6 + steps)
        q = questions(a, b, o, SENTENCES, 2 * 10 ** 6 + steps, suffix=0.5)
        sums = [(x, str(compute(*p))) for x, p in zip(q, zip(a.tolist(), b.tolist(), o.tolist()))]
        for pairs in (sums, rng.sample(keep, args.bs - k)):               # one after the other: 4 GB is not enough for both
            ids, mask, lab = batch(tok, pairs)
            here = lab[:, 1:] >= 0                                        # word scores only where a reply token is due
            h = lm.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1][here]
            token = F.cross_entropy(lm.lm_head(h).float(), lab[:, 1:][here], reduction="none")
            loss = (token / here.sum(1).repeat_interleave(here.sum(1))).sum() / args.bs      # every message counts the same, long or short
            scaler.scale(loss).backward(); step_loss += loss.item()
        f = used / budget
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, f / 0.03 + 0.01) * (1.0 if f < 0.5 else max(0.02, 2 * (1 - f)))
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(params, 1.0); scaler.step(opt); scaler.update()
        losses.append(step_loss); steps += 1; seen += k; used += time.time() - t0
        if used - last > 1:
            last, w = used, int(30 * min(1, used / budget))
            print(f"\rfine-tuning [{'#' * w}{'-' * (30 - w)}] {min(1, used / budget):6.1%} | elapsed {fmt_time(used)} | remaining {fmt_time(budget - used)} | "
                  f"loss {sum(losses[-50:]) / len(losses[-50:]):.4f}   ", end="", flush=True)
        if used >= budget * (len(hist) + 1) / args.checks or used >= budget:
            hist.append({"minutes": round(used / 60, 2), "steps": steps, "sums_seen": seen, "validation": validate(tok, lm)})
            print(f"\n{hist[-1]}", flush=True)
    torch.save({"rank": args.rank, "targets": args.targets, "params": [p.detach().cpu().half() for p in params]}, os.path.join(HERE, "checkpoints", args.out + ".pt"))
    json.dump({"args": vars(args), "trainable": n_params, "history": hist, "peak_gpu_mb": torch.cuda.max_memory_allocated() >> 20},
              open(os.path.join(HERE, "results", args.out + ".json"), "w"), indent=1)
    print("peak GPU MB", torch.cuda.max_memory_allocated() >> 20)


if __name__ == "__main__":
    main()
