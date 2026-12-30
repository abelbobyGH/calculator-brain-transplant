# Transplant: a small trained calculator inside a language model

**Question:** can a skill learned by a small network work inside a much bigger one, without retraining either?

**Host:** Qwen2.5-0.5B-Instruct (494M parameters, frozen). **Transplant:** the calculators from `../Calculator_v2` (about 0.3M parameters, frozen; that folder is only read). **Trained here:** about 22,000 numbers that connect the two.

```
message -> Qwen layers 1..22 ----------------------------------------> [write] -> layers 23, 24 -> reply
             |  layer 1:  the two numbers                                  ^
             |  layer 14: is this a sum? (gate)                            |
             |  layer 18: which one? (operation)                           |
             +-------------------> calculator network ---------------------+
                                   gate closed: nothing is changed
```

## Results (exam 5)

Sentences written before the gate was repaired and refitted, and used once. Half of the sums end with "Reply with only the number.", half do not.

| 1,000 sums, 18 new sentences | Qwen alone, short reply (40 tokens) | Qwen alone, room for working (300 tokens) | With the transplant |
|---|---|---|---|
| all | 40.6% | 60.0% | **99.6%** |
| "Reply with only the number." (506) | 39.9% | 39.9% | **99.4%** |
| without it (494) | 41.3% | 80.6% (75.9% as its final number) | **99.8%** |

By operation, with the transplant: + 100%, − 98.8%, × 100%.

| Messages it should leave alone | Gate opened |
|---|---|
| ordinary chat (50 written by hand, 569 written by Qwen on topics not used in training) | **0 of 619** |
| near-misses: numbers, but not a sum for the calculator ("What method would you use for 52 - 17?") | **1 of 250** |

- **With the gate closed, all replies are word for word Qwen's own** (868 of 868).
- **The gate opened on all 1,000 sums, and whenever the sum was read correctly the answer was right.**
- All 4 mistakes are the same sentence, "The phone costs # and I get # off. What do I pay?", read as a sum or in the wrong order.
- The near-miss it answered: "Tell me 2 / 2." It read the division as a minus and said 0; Qwen alone says 1.
- Marking: for Qwen the right number anywhere in the reply counts. When the gate is open, the transplant's reply must be exactly the number.
- Of the sums that Qwen alone got right in a short reply, the transplant lost none.
- A second run with other batch sizes gave 99.7%: half-precision rounding tips one borderline message.

**Exam 5 turned out easier than exam 4:** the old gate scores 84.4% on exam 4 but 94.5% here. So the size of the repair is the difference on the same exam: 94.5% → 99.6%.

### The big model inherits the small one's only mistake, and one neuron repairs it

The original 3-digit calculator is right on all 2,010,000 problems except 99 + 1, which it answers with 0. Probing traced that to layer-2 neuron N121. We asked 99 + 1 in 191 sentences, with the gate in place:

| | says 100 | says 0 | other |
|---|---|---|---|
| Qwen alone | 127 | 0 | 64 |
| with the original calculator | 3 | **188** | 0 |
| with the original calculator, **N121 off** | **191** | 0 | 0 |
| with the original calculator, another neuron off (10 controls, each also firing on 99 + 1) | 3 | 188 | 0 |

The gate opened on all 191. So the error of a 494M-parameter system was predicted, and repaired, from one neuron in a 0.3M-parameter network.

**N121 is not the only cure.** We switched off each of the 1,024 neurons in turn and re-ran all 2,010,000 problems (`demo/make_cells.py`, results in `demo/data/cells.json`): 19 neurons cure 99 + 1 on their own, but 14 of them break between 1 and 78 other sums. Five cure it without breaking anything, which makes the calculator right on all 2,010,000: N121 and N78 in layer 2, and N27, N497 and N507 in layer 1. The 10 controls in the table happened to contain none of the 19. N121 is the one that probing explained: it belongs to the times table.

## The comparison (`compare.py`)

Same exam for everybody, short replies. Fine-tuning is LoRA on Qwen (0.54M trainable numbers; settings picked in three 2-minute trials) with the training sentences and the messages to leave alone that the old gate had, and 40 minutes of GPU time: about what the 4-digit calculator (35) and its connections (4) took together. It saw 105,744 sums.

| Exam 5 | Sums right (95% interval) | Chat replies unchanged | Near-miss replies unchanged |
|---|---|---|---|
| Qwen alone, short reply | 40.6% (38–44) | | |
| Qwen + **untrained** calculator (3 random starts) | 0.0% (0–0.4) | 619 of 619 | 249 of 250 |
| Qwen, **fine-tuned** | **88.0%** (86–90) | 198 of 619 | 45 of 250 |
| Qwen + trained calculator, old gate | 94.5% (93–96) | 619 of 619 | 250 of 250 |
| Qwen + **trained** calculator, repaired gate | **99.6%** (99–99.8) | **619 of 619** | **249 of 250** |

1. **The skill comes from the small network, not from the wiring.** With an untrained calculator in the same place, every answer is wrong.
2. **The transplant is ahead of fine-tuning on this exam, but the rival did not get a second round.** On exam 4, before the repair, they were level (84.4% and 84.1%). The gate was then improved with new training sentences; the fine-tuned model was not. It was also still improving slowly when its 40 minutes ended (validation 84% at 30 minutes, 87% at 40).
3. **They fail differently.** The transplant can misread a sentence, but never miscalculates. Fine-tuning mostly slips in the arithmetic: 82 of its 120 wrong answers have the right length and at most 2 wrong digits. More training sentences would not obviously cure that.
4. **Fine-tuning changes the rest of the model.** Two thirds of its chat replies differ from the original, although it was trained to keep them. Different is not the same as worse: the average surprise at Qwen's original replies only rose from 0.49 to 0.53. The transplant leaves every one identical.
5. **Only the transplant can be traced and repaired** (99 + 1 and N121). There is no known counterpart inside the fine-tuned model.

Arithmetic only: "What is a + b?" with 4-digit numbers (× with 2-digit numbers), 300 each. This sentence is in everybody's training data; only the numbers are new.

| | + | − | × |
|---|---|---|---|
| Qwen alone | 89.0% | 82.7% | 62.0% |
| Qwen, fine-tuned | 89.7% | 88.7% | 76.7% |
| Qwen + trained calculator, old gate | 96.3% | 86.3% | 99.7% |
| Qwen + trained calculator, repaired gate | **100%** | **100%** | **100%** |

## The demo (`demo/`)

A chat page with a 3D view: type a message and follow the real signals through Qwen's 24 layers, the gate, the calculator and back. It has a guided tour for people who know nothing about it, a switch to unplug the calculator, a view of what Qwen would say after every layer, and the "cure 99 + 1" game.

```powershell
python demo/serve.py
```

It opens http://127.0.0.1:8770; Qwen needs about 15 seconds to load. Without the graphics card the same page replays 18 recorded runs: https://abelbobygh.github.io/calculator-brain-transplant/.

- **What is real:** every dot, score, word and connection is recorded from the networks while they answer (`demo/brain.py`). Brightness is the distance from a signal's usual value. The cables, the gate's ring and the slow pace are drawings.
- **Checked:** on 97 messages the demo said word for word what `transplant.py` says (`python demo/check.py --full`).
- **Limit:** messages of at most 48 tokens, because the readers look at the last 56.

## How it works

**Gate (`read.py`), layer 14.** Four learned attention queries and a linear map score "this asks for the result of one sum". It opens above a threshold set on validation messages to let almost no non-sums through. Two plain rules are added: exactly two numbers of at most 4 digits, and within the calculator's range.

### The gate repair

The first gate stayed closed on many plain sums with two 4-digit numbers. Three causes, found by measuring its score for every combination of number lengths:

1. **One mislabelled sentence set the threshold.** "What is 345 * 27?" was listed as a non-sum because it is out of the calculator's range. It is a sum, so the gate rightly scored it high, and the threshold ended up at exactly that score (5.23). The range rule blocks it anyway. Now only messages that pass the fixed rules set the threshold, which is 0.
2. **It had learned "short numbers = a sum".** In training, × only had 1- and 2-digit numbers. Now × is trained with up to 4 digits; the range rule still blocks what the calculator cannot do.
3. **"What is a + b?" was 8 times rarer in training than its near-miss "What is a + b + c?".** Now balanced, and ten questions *about* a sum ("Is a − b a negative number?") were added to the messages to leave alone.

| "What is a − b?", share of messages where the gate opens | 1- and 2-digit numbers | two 4-digit numbers |
|---|---|---|
| before | 94% | 12% |
| after | 100% | 100% |

(25 messages per length combination.) Exam 5 was written before the refit; the old gate is kept as `checkpoints/reader_before_fix.pt` and took the same exam.

**Read (`read.py`).**
- *Numbers, layer 1:* a token is a digit if its activation is close to one of the ten digits. This template is measured, not trained. The furthest real digit is at distance 0.7, the closest other token at 16.5.
- *Operation, layer 18:* one attention query and a linear map choose between first + second, first − second, second − first and first × second.

**Write (`write.py`), layer 22.** One direction per symbol (0–9, minus, end of answer). The part of the activation along those directions is replaced by the direction for the wanted symbol. Test: make Qwen say 1,000 random numbers unrelated to the question. No edit: 0.1%. Untrained directions (Qwen's own average activation per symbol, layer 23): 88.1%. Tuned directions: **100%**.

## How we got here

| Version | Sums right (Qwen alone) | Chat disturbed | What changed next |
|---|---|---|---|
| no gate, exam 1 | 84.1% (40.1%) | always | better digit detector |
| no gate, exam 2 | 92.2% (27.7%) | always | gate added; readers trained without "only the number" too (reading had dropped to 35% without it) |
| gate, exam 3 | 83.9% (35.7%) | 0 of 619, near-misses 21 of 250 | more varied training sentences; writer tuned without "only the number" too |
| gate, exam 4 | 84.4% (28.8%) | 0 of 619, near-misses 1 of 250 | gate repaired (see above) |
| **repaired gate, exam 5** | **99.6% (40.6%)** | **0 of 619, near-misses 1 of 250** | |

Exams 1 and 2 always included "Reply with only the number." and marked Qwen on its first number. Later exams cut its replies at 40 tokens, which hides sums it would have solved with longer working (see Results). The exams are not equally hard, so rows cannot be compared directly. After the repair, 400 sums from exam 4 score 98.8%, but exam 4 was used for validation by then, so exam 5 is the fair number.

## Honest limits

- **New wordings can still fail.** In exam 5 only "The phone costs # and I get # off" did, but exam 4 was harder, and other people's wordings are untested.
- **Reading the digits is reading the text:** each digit is its own token and is recognised at layer 1. What uses Qwen's understanding is the gate (layer 14), the operation and the order (layer 18).
- **Writing happens late** (layer 22 of 24). Layer 20 also works (99.0% on validation).
- **The reply is just the number**, even when a sentence would be nicer.
- **One message at a time:** earlier turns of a conversation were not tested. Whole numbers from 0 to 9999 only (0 to 99 for ×).
- **Fixed rules, not networks,** turn digits into numbers, check the range and decide which symbol comes next.
- The exam sentences were written by the same author as the training sentences. One language model, one training seed.

Related work that connects a language model to a hand-built calculator: OccamLLM (arXiv 2406.06576) and IGC (arXiv 2501.00684), which also uses a gate. A quick search found none that transplants a trained, probed network; a proper literature review is still needed.

## Run it

```powershell
python transplant.py "How much is 4729 added to 8164?"
```
```powershell
python transplant.py "Which is larger, 45 or 78?"
```
```powershell
python transplant.py --test
```

Comparison: `python finetune.py --minutes 40 --rank 8 --targets qv --lr 1e-3`, then `python compare.py base`, `finetuned`, `plain`, `long`, `table`.

Refit (about 1.5 and 3 minutes): `python read.py`, `python write.py`. `python make_chat.py` regenerates the chat messages.

| File | What it does |
|---|---|
| `common.py` | loads Qwen and the calculators; question phrasings |
| `sentences.py`, `make_chat.py`, `data/chat.json` | story sums, near-misses, chat, and the exams |
| `read.py` | fits the gate and the readers |
| `write.py` | fits the writer |
| `transplant.py` | the joined system, the exams, and the N121 experiment |
| `finetune.py`, `compare.py` | the fine-tuning rival, and the comparison |
| `demo/` | the live page: `serve.py` (start this), `brain.py` (runs the system and records it), `scene.js` (3D view), `app.js`, `index.html`, `check.py`, `make_cells.py` |
| `results/` | all numbers above (`transplant.json` and `compare*.json` are exam 5; files ending in `_exam_3`, `_exam_4`, `_before_fix` are earlier versions; `before_gate/` is exams 1 and 2) |
