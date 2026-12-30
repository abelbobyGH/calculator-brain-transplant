"""
Shared setup for the calculator transplant: the language model (Qwen2.5-0.5B-Instruct,
frozen), the question phrasings, and loading of the trained calculators from
../Calculator_v2 (read only).

Digit slots: every operand is 4 digits, most significant first, zero-padded. That is the
input layout of calculator_d4; the 3-digit calculator uses the last 3 slots.
"""
import importlib.machinery
import os
import random
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CALC = os.path.join(os.path.dirname(HERE), "Calculator_v2")
sys.path[:0] = [CALC, os.path.join(CALC, "bignum")]
import bigcalc                                        # noqa: E402
from dataset import encode_inputs                     # noqa: E402
from model import load_checkpoint                     # noqa: E402
from progress import Progress                         # noqa: E402,F401
from sentences import NAMES, THINGS                   # noqa: E402

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
sys.stdout.reconfigure(encoding="utf-8")
# The installed torchaudio does not match torch and crashes on import; transformers only
# needs it for audio models, so an empty stand-in is enough here.
_ta = types.ModuleType("torchaudio")
_ta.__spec__, _ta.__version__ = importlib.machinery.ModuleSpec("torchaudio", None), "0"
sys.modules.setdefault("torchaudio", _ta)
import transformers                                   # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

LM = "Qwen/Qwen2.5-0.5B-Instruct"
OPS = ["+", "-", "*"]
SLOTS = 4

# {a} and {b} are always the operands of "a op b"; some phrasings say b first.
_EXPRESSIONS = {
    0: ["{a} + {b}", "{a}+{b}", "{a} plus {b}", "the sum of {a} and {b}", "{a} and {b} together", "{a} increased by {b}",
        "{a} with {b} on top", "{a} and {b} added up", "{a} combined with {b}"],
    1: ["{a} - {b}", "{a}-{b}", "{a} minus {b}", "{b} subtracted from {a}", "{a} decreased by {b}", "{a} reduced by {b}",
        "{b} taken from {a}", "the difference {a} minus {b}", "{a} with {b} removed"],
    2: ["{a} * {b}", "{a}*{b}", "{a} times {b}", "the product of {a} and {b}", "{a} lots of {b}", "{a} groups of {b}",
        "{a} x {b}", "{a} multiplied with {b}", "{a} scaled up {b} times"],
}
_FRAMES = ["{}", "{}?", "How large is {}?", "{} equals what?", "Could you do {} for me?", "I was wondering what {} is.", "hey, {}", "What does {} make?", "Result of {}?",
           "What is {}?", "Calculate {}.", "{} =", "Compute {}", "Solve: {}=?", "I need {}.", "Find {}, please.",
           "Give me the answer to {}.", "Do you know {}?", "Quick question: {}?"]
_WHOLE = {
    0: ["Add {a} and {b}.", "What do you get if you add {b} to {a}?", "I start with {a} and add {b}. What do I have?",
        "Can you add {a} to {b}?", "I had {a} and got {b} more. How many now?"],
    1: ["Subtract {b} from {a}.", "What do you get if you take {b} away from {a}?", "I start with {a} and subtract {b}. What do I have?",
        "Can you subtract {b} from {a}?", "I had {a} and lost {b}. How many now?", "By how much is {a} bigger than {b}?"],
    2: ["Multiply {a} by {b}.", "What do you get if you multiply {a} and {b}?", "I have {a} boxes with {b} in each. How many in total?",
        "Can you multiply {b} by {a}?"],
}
TRAIN_PHRASES = {op: [f.replace("{}", e) for f in _FRAMES for e in _EXPRESSIONS[op]] + _WHOLE[op] * 4 for op in range(3)}
VAL_PHRASES = {    # used only to choose layers
    0: ["Evaluate {a} + {b} now.", "Let me know what {a} and {b} add up to.", "What number is {b} more than {a}?"],
    1: ["Evaluate {a} - {b} now.", "Let me know what {a} take away {b} is.", "What number is {b} less than {a}?"],
    2: ["Evaluate {a} * {b} now.", "Let me know what {a} multiplied with {b} is.", "What number is {a} times as big as {b}?"],
}
TEST_PHRASES = {   # never fitted on, but looked at while designing the reader
    0: ["Please work out {a} + {b} for me.", "How much is {a} added to {b}?", "Tell me the total of {a} and {b}."],
    1: ["Please work out {a} - {b} for me.", "How much is {a} less {b}?", "Tell me what is left when {b} is removed from {a}."],
    2: ["Please work out {a} * {b} for me.", "How much is {a} multiplied by {b}?", "Tell me the result of {a} times {b}."],
}
EXAM_1 = {  # first exam: written before the first full run. Its failures led to a fix, so it is no longer unseen
    0: ["Could you tell me what {a} and {b} make?", "{a} and another {b} is how much?", "My two scores are {a} and {b}. What is my combined score?",
        "Work out the value of {a} + {b}"],
    1: ["Could you tell me what {a} minus {b} makes?", "Take {b} from {a}. How much remains?", "I owe {b} and I have {a}. What is my balance after paying?",
        "Work out the value of {a} - {b}"],
    2: ["Could you tell me what {a} times {b} makes?", "There are {a} rows of {b} seats. How many seats are there?", "{a} multiplied by {b} is how much?",
        "Work out the value of {a} * {b}"],
}
EXAM_2 = {  # second exam: written after that fix, before the reader was refitted; nothing was changed after seeing it
    0: ["Please tally {a} and {b}.", "Combine {a} with {b}. What is the result?", "How big is {a} + {b}?", "{b} more than {a} is what number?",
        "A shop sold {a} cups on Monday and {b} on Tuesday. How many cups is that?"],
    1: ["Deduct {b} from {a}.", "Starting at {a}, go down by {b}. Where do I end up?", "How big is {a} - {b}?", "{a} take away {b} leaves how much?",
        "A tank held {a} litres and {b} leaked out. How many are left?"],
    2: ["Scale {a} by a factor of {b}.", "Each of {a} children gets {b} sweets. How many sweets is that?", "How big is {a} * {b}?",
        "Give me {a} multiplied by {b}.", "A box holds {a} pens and I buy {b} boxes. How many pens do I get?"],
}
SUFFIX = " Reply with only the number."


def compute(a, b, o):
    return a + b if o == 0 else a - b if o == 1 else a * b


def load_lm():
    tok = AutoTokenizer.from_pretrained(LM)
    tok.padding_side = "left"
    lm = AutoModelForCausalLM.from_pretrained(LM, dtype=torch.float16).cuda().eval()
    lm.requires_grad_(False)
    return tok, lm


def prompt(tok, text):
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def sample(n, seed, max_digits=4, times_digits=2):
    """n problems (a, b, op) with a uniformly chosen length per operand, at most 2 digits for * (what the calculator can do)."""
    g = torch.Generator().manual_seed(seed)
    o = torch.randint(0, 3, (n,), generator=g)

    def operand():
        length = torch.randint(1, max_digits + 1, (n,), generator=g)
        length = torch.where(o == 2, length.clamp(max=times_digits), length)
        lo = torch.where(length == 1, 0, 10 ** (length - 1))
        return lo + (torch.rand(n, generator=g, dtype=torch.float64) * (10 ** length - lo)).long()

    return operand(), operand(), o


def questions(a, b, o, phrases, seed, suffix=1.0):
    """One sentence per problem. `suffix`: the share that ends with "Reply with only the number."."""
    rng = random.Random(seed)
    return [fill(rng.choice(phrases[op]), rng, x, y) + (SUFFIX if rng.random() < suffix else "") for x, y, op in zip(a.tolist(), b.tolist(), o.tolist())]


def fill(template, rng, a, b, c=None):
    n, m = rng.sample(NAMES, 2)
    return template.format(a=a, b=b, c=c, n=n, m=m, t=rng.choice(THINGS))


def digits(x, n=SLOTS):
    return torch.stack([(x // 10 ** (n - 1 - i)) % 10 for i in range(n)], 1)


def undigits(d):
    return sum(d[:, i] * 10 ** (d.shape[1] - 1 - i) for i in range(d.shape[1]))


class Calculator:
    """A trained calculator from Calculator_v2, behind one call: digits in, answers out.

    `off` lists neurons to silence as (layer, index), numbered as in the probing report.
    """

    def __init__(self, name, off=()):
        path = os.path.join(CALC, "checkpoints", name + ".pth")
        self.big = name == "calculator_d4"
        self.max_operand = 9999 if self.big else 999
        self.net = (bigcalc.load(path) if self.big else load_checkpoint(path))[0]
        for layer, i in off:
            self.net.layers[layer - 1].register_forward_hook(lambda m, x, z, i=i: z.index_fill(1, torch.tensor([i]), -1.0))

    @torch.no_grad()
    def __call__(self, a, b, o):
        a, b, o = a.cpu(), b.cpu(), o.cpu()
        if self.big:
            return bigcalc.decode(self.net.predict(bigcalc.encode(a, b, o, self.net.fmt)), self.net.fmt)
        t = self.net.predict(torch.from_numpy(encode_inputs(a.numpy(), b.numpy(), o.numpy())))
        return torch.where(t[:, 0] == 1, -undigits(t[:, 1:]), undigits(t[:, 1:]))
