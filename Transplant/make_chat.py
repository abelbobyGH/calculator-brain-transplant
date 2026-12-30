"""Ordinary chat messages for training the gate, written by Qwen itself (offline) -> data/chat.json.
Messages for the exam come from topics that are not used for training."""
import json
import os
import re

import torch

from common import HERE, Progress, load_lm

TRAIN = """cooking;football;gardening;Indian history;space;dogs;job interviews;music;movies;travel in Europe;mental health;coding in Python;school homework;weather;fashion;
birthday parties;cars;novels;grammar;chemistry;politics;fitness;video games;photography;religion;economics;babies;art;phones and laptops;dreams;law;farming;geography;relationships;sleep;
marketing;the ocean;robots;festivals;board games;news;philosophy;medicine;trains;poetry;time management;insects;architecture;small talk;jokes""".replace("\n", "").split(";")
VAL = "physics;cricket;baking;moving house;dinosaurs;public speaking".split(";")
EXAM = "volcanoes;camping;learning English;bicycles;painting;ancient Egypt;saving energy;theatre;birds;coffee;exam stress;maps;knitting;astronomy;etiquette".split(";")
ASKS = ["Write 8 different messages that a person might send to a chat assistant about {}. One message per line, no numbering.",
        "Write 8 short questions about {}, one per line, no numbering.",
        "Write 8 requests to a chat assistant about {}. Each one mentions a number, such as a year, an age, a price or an amount. One per line, no numbering."]


@torch.no_grad()
def write(tok, lm, topics, rounds, label):
    asks = [a.format(t) for _ in range(rounds) for t in topics for a in ASKS]
    out, bar = set(), Progress(len(asks))
    for i in range(0, len(asks), 64):
        texts = [tok.apply_chat_template([{"role": "user", "content": a}], tokenize=False, add_generation_prompt=True) for a in asks[i:i + 64]]
        e = tok(texts, return_tensors="pt", padding=True).to("cuda")
        g = lm.generate(**e, max_new_tokens=170, do_sample=True, temperature=1.0, top_p=0.95, pad_token_id=tok.pad_token_id)
        for reply in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True):
            for line in reply.split("\n")[:-1]:                                    # the last line may be cut off
                line = re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line).strip().strip('"').strip()
                n = len(tok(line)["input_ids"])
                # two or more numbers might really be a sum: leave those to the hand-written near-misses
                if 3 <= n <= 40 and line.isascii() and len(re.findall(r"\d+", line)) < 2:
                    out.add(line)
        bar.draw(min(len(asks), i + 64), label)
    bar.clear()
    return sorted(out)


if __name__ == "__main__":
    tok, lm = load_lm()
    torch.manual_seed(0)
    chat = {"train": write(tok, lm, TRAIN, 2, "chat for training"), "val": write(tok, lm, VAL, 2, "chat for validation"), "exam": write(tok, lm, EXAM, 2, "chat for the exam")}
    seen = set(chat["train"]) | set(chat["val"])
    chat["exam"] = [c for c in chat["exam"] if c not in seen]
    json.dump(chat, open(os.path.join(HERE, "data", "chat.json"), "w"), indent=0)
    for k, v in chat.items():
        print(k, len(v), "| with a number:", sum(bool(re.search(r"\d", c)) for c in v), "|", v[::max(1, len(v) // 5)][:5])
