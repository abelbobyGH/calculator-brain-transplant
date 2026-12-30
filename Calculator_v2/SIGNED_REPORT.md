# Extension: negative numbers

The calculator now accepts negative operands:

| Operator | Operand range | Result range | Possible problems |
|---|---|---|---|
| `+` | −999 … 999 | −1998 … 1998 | 3,996,001 |
| `-` | −999 … 999 | −1998 … 1998 | 3,996,001 |
| `*` | −99 … 99 | −9801 … 9801 | 39,601 |
| **total** | | | **8,031,603** (4× the unsigned domain) |

**Final model:** `checkpoints/calculator_signed.pth` (512 → 512, 317,994 parameters).
**Result:** it gets **all 8,031,603 problems exactly right**.

```powershell
python demo.py --ckpt checkpoints/calculator_signed.pth
python evaluate.py --ckpt checkpoints/calculator_signed.pth
```

## How it was done

1. **Encoding** (`dataset.py`, `signed=True`). The digits still encode |a| and |b|. Two **sign inputs**, *a is negative* and *b is negative*, are appended at the end, so the input grows from 63 to 65. The output already had a sign position, so it is unchanged. Zero is never negative, so its sign input is 0.
2. **Growing the input** (`model.add_inputs`). The trained unsigned model gets two new input columns with **small random weights (not zeros)**. On every non-negative problem the sign inputs are 0, so the grown model gives **bit-for-bit identical outputs** (logit difference 0.0) on all 2,010,000 original problems. This was checked for both the small model and the 4 × 1024 deep_wide model from Step 3. It is the input-side version of the Step 3 expansion.
3. **Fine-tuning** (`train.py --signed --init <checkpoint>`): 30 epochs (lr 1e-3). The training set covers 30% of the + and − problems, as before, plus the full signed times table.

## Results

All three models were checked on all 8,031,603 signed problems:

| Model | Start | Epochs | 99% val reached at | 100% val reached at | Training time | Wrong answers (of 8,031,603) |
|---|---|---|---|---|---|---|
| **small (512 × 2), warm start** | unsigned calculator + sign inputs | 30 | epoch 3 | epoch 13 | 5.9 min | **0** |
| deep_wide (4 × 1024), warm start | Step 3 expansion + sign inputs | 30 | epoch 2 | epoch 6 | 12.3 min | **0** |
| small (512 × 2), from scratch | random | 100 | epoch 24 | epoch 41 | 18.7 min | **0** |

- **Every sign case is 100% for every operator.** The cases are (a ≥ 0 or a < 0) × (b ≥ 0 or b < 0).
- **The 70% of + and − problems never seen in training are also 100%.** The model generalises with signs just as it did without them.
- **The old `99 + 1 = 0` error is gone.**
- **Warm starts are much faster.** The warm-started small model was at 99.4% after 3 epochs and 100% after 13. The scratch model needed 24 and 41 epochs. The schedules differ (30- versus 100-epoch one-cycle), so the epoch counts are indicative, not exact.
- **Total compute is about equal, as in Step 3.** The warm start to 100% took about 2.6 min plus the original model's ~5 min of training; from scratch to 100% took about 7.7 min. The gain comes from **reusing** an already-trained model. The final model is no better.

## How the network handles signs (`probe/p6_sign_logic.py`)

![sign logic](probe/figures/p6_sign_logic_small_warm.png)

With signs, every problem reduces to an operation on the magnitudes. For example, a + b means *add* |a| and |b| if the signs agree and *subtract* them if they differ. So the model must compute "do the signs differ?". That is an **XOR** of its two sign inputs, the classic function a single linear layer cannot compute.

Held-out balanced accuracy of a linear probe (50% = chance):

| Variable | Input | Layer 1 | Layer 2 |
|---|---|---|---|
| signs differ (XOR) | **49.0%** | **100%** | 99.9% |
| `+`: magnitudes are subtracted | 49.8% | 100% | 100% |
| `-`: magnitudes are subtracted | 51.1% | 100% | 100% |
| `*`: result negative | 49.6% | 100% | 100% |
| result negative (`+`/`-`) | 75.1% | 88.9% | **100%** |
| \|a\| < \|b\| | 99.1% | 100% | 99.2% |

**Findings**
- **XOR is computed in layer 1.** It can't be read from the input at all, but layer 1 makes it perfectly readable.
- **Layer 1 counts negative signs.** Neuron **N208** has equal weights on both sign inputs (+0.79, +0.79) and bias −0.25. It never fires when both numbers are non-negative, fires on about 40% of problems with one negative, and on 69% with two. "Count the negatives, then threshold" is the textbook two-step construction of XOR.
- **Layer 2 has clean single-neuron switches for the operation actually performed:**
  - **N135** (r = +0.82): an addition has become a magnitude subtraction.
  - **N413** (r = −0.80): the same for subtraction.
  - **N436** (r = −0.85): the product is negative.
- **The sign of a + or − result needs both layers** (75% → 89% → 100%). It depends on the signs and on which magnitude is larger, so it is combined last.

### Did the old circuits survive?

The same neurons were compared on the original non-negative problems, before and after the sign training:

| Step 2 neuron | Role | r before → after | Activation pattern kept |
|---|---|---|---|
| L2 N114 | tens carry | +0.81 → +0.74 | 0.86 |
| L1 N492 | tens column "no carry" | −0.79 → −0.72 | 0.88 |
| L2 N317 | units carry | +0.78 → +0.72 | 0.79 |
| L2 N224 | a < b | −0.80 → −0.59 | 0.76 |
| L2 N264 | hundreds carry → thousands digit | +0.88 → **+0.10** | 0.17 |

The carry circuits **survived** the fine-tuning: they were reused, not relearned. The one exception is N264, the neuron that produced the thousands digit. It was **repurposed**, because results of 1000 or more now also arise from negative operands (for example −999 − 999 = −1998), so that job had to change.

## Files

- `dataset.py`: `signed=True` encoding, ranges, splits (`data/splits_v3_signed.npz`) and parser (accepts `-12 - -7`, `5 * -9`).
- `model.py`: `input_dim` stored in checkpoints; `add_inputs()` grows the input layer without changing any answer.
- `train.py`: `--signed` and `--init`.
- `evaluate.py` and `demo.py`: detect signed models automatically.
- `runs/signed/`: the three signed runs (checkpoints, logs, histories).
- `probe/p6_sign_logic.py`: the probe above.
