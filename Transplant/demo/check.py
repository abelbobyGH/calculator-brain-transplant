"""
Checks that the demo shows the real system: on exam sentences, everything the demo says must be word for word what
transplant.py says for the same message, gate and numbers included. Close the live demo first (one GPU).

    python demo/check.py           60 messages, first 12 words: about a minute
    python demo/check.py --full    97 messages, first 40 words: about 5 minutes
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brain import Brain                                              # noqa: E402  (also makes the folder above importable)
from common import Progress, questions, sample                       # noqa: E402
from read import not_sums                                            # noqa: E402
from sentences import EXAM_3_CHAT, EXAM_5_NEAR, EXAM_5_SUMS          # noqa: E402
from transplant import say                                           # noqa: E402


def main(n_sums=36, n_near=16, n_chat=8, words=12):
    b = Brain()
    a, c, o = sample(n_sums, 4321)
    texts = questions(a, c, o, EXAM_5_SUMS, 4322, 0.5) + not_sums(n_near, EXAM_5_NEAR, [], 4323)["q"] + EXAM_3_CHAT[:n_chat]
    bar, opened, bad = Progress(len(texts)), 0, []
    for i, q in enumerate(texts):
        ev = list(b.ask(q, max_new=words))
        shown = ev[0]["reply"] if ev[0]["open"] else ev[-1]["alone"]
        b.t.calculator = b.calculator("calculator_d4")
        with b.t:
            real = say(b.tok, b.lm, [q], b.t, max_new_tokens=words)[0]
        alone = say(b.tok, b.lm, [q], max_new_tokens=words)[0] if ev[0]["open"] else real      # gate shut: `real` is Qwen alone
        same = shown == real and ev[-1]["alone"] == alone and bool(b.t.on) == ev[0]["open"] and [x.item() for x in b.t.problem] == ev[0]["problem"]
        opened += ev[0]["open"]
        if not same:
            bad.append((q, shown, real, ev[-1]["alone"], alone))
        bar.draw(i + 1, "comparing", f" | {len(bad)} different")
    bar.clear()
    print(f"{len(texts)} messages, gate open on {opened}: {len(texts) - len(bad)} identical, {len(bad)} different")
    for x in bad:
        print("  ", *map(repr, x), sep="\n     ")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main(60, 25, 12, 40) if "--full" in sys.argv else main()
