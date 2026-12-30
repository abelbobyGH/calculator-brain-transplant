# Calculator brain transplant

**A tiny neural network that only knows arithmetic, plugged into a language model, without retraining either one.**

### [Open the interactive 3D demo](https://abelbobygh.github.io/calculator-brain-transplant/)

[![The language model as a tower of 24 floors on the left, the small calculator network on the right, joined by cables. The answer 3458 is written in near the top.](images/answer.jpg)](https://abelbobygh.github.io/calculator-brain-transplant/)

Small language models are good with words and shaky with sums. Asked "What is 87 × 46?", Qwen2.5-0.5B says 3922. With our calculator network plugged in, it says **4002**, which is right.

## How it works

1. **Read.** On layer 1 of 24, the digits in your message are recognised from the model's own signals.
2. **Gate.** On layer 14, a small gate decides whether the message asks for one sum. If not, nothing is touched.
3. **Which sum.** On layer 18, a reader picks +, − or ×, and the order of the two numbers.
4. **Calculate.** The calculator, a separately trained network with two layers of 512 neurons, works out the answer.
5. **Write.** On layer 22, the answer is written into the model's signals, one digit at a time.

Only these connections were trained: about 22,000 numbers, next to the model's 494 million.

## What we found

1,000 sums in sentences that were not used for training, short answers:

| | Sums right | Ordinary chat replies left unchanged |
|---|---|---|
| Qwen alone | 40.6% | |
| Qwen + an untrained calculator | 0% | 619 of 619 |
| Qwen, fine-tuned on sums for 40 minutes | 88.0% | 198 of 619 |
| **Qwen + the trained calculator** | **99.6%** | **619 of 619** |

- **The big model inherits the small one's only mistake.** Our first calculator got 99 + 1 wrong. Plugged in, Qwen gets it wrong too, and switching off a single small neuron repairs both.
- **It can be traced.** You can follow an answer to the neurons that produced it.

**Please read these numbers with care:**
- Given room to write out its working, Qwen alone reaches 60%, or about 81% when it is not told to give only the number.
- The transplant got a second round of improvements before this test and the fine-tuned model did not. Before that, they were level at 84%.
- It handles exactly two whole numbers written in digits: up to 9999 for + and −, up to 99 for ×. It can misread a sentence.
- The test sentences were written by the same author as the training sentences.

## The three parts

| Folder | What it is | Interactive page |
|---|---|---|
| [`Calculator_v2`](Calculator_v2) | the calculator network: trained, checked on every possible problem, probed neuron by neuron, and grown | [Reading the mind of a calculator](https://abelbobygh.github.io/calculator-brain-transplant/calculator/) |
| [`Grokking_Link`](Grokking_Link) | a small transformer that suddenly learns to add on a clock, compared with the calculator | [The clock inside](https://abelbobygh.github.io/calculator-brain-transplant/grokking/) |
| [`Transplant`](Transplant) | the calculator inside Qwen: gate, readers, writer, exams, comparison and the live demo | [Calculator brain transplant](https://abelbobygh.github.io/calculator-brain-transplant/) |

Each folder has its own README with the full method, results and limits.

![The calculator network working out 6305 − 2847](images/small-brain.jpg)

## Type your own questions

The web page replays recorded runs. To ask anything you like, run it yourself. You need Python and an NVIDIA graphics card (we used one with 4 GB).

```powershell
pip install -r requirements.txt
```

The first time, let it download Qwen (about 1 GB):

```powershell
$env:HF_HUB_OFFLINE = "0"; python Transplant/demo/serve.py
```

After that, `python Transplant/demo/serve.py` works without internet. Or ask from the command line:

```powershell
python Transplant/transplant.py "How much is 4729 added to 8164?"
```

## Built with

The language model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) by Alibaba Cloud. It is not included here. Related work that connects language models to hand-built calculators: [OccamLLM](https://arxiv.org/abs/2406.06576) and [IGC](https://arxiv.org/abs/2501.00684).
