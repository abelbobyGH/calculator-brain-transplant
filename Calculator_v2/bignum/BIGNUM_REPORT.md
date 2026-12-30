# Extension: numbers bigger than 999 (4 digits)

**Model:** `checkpoints/calculator_d4.pth` (512 → 512, 333,364 parameters).

| Operator | Operand range | Possible problems |
|---|---|---|
| `+` | −9,999 … 9,999 | 399,960,001 |
| `-` | −9,999 … 9,999 | 399,960,001 |
| `*` | −99 … 99 | 39,601 |
| **total** | | **799,959,603** |

**Result: every one of the 799,959,603 problems is correct. 99.55% of them were never seen in training.**

```powershell
python bignum/demo_big.py
python bignum/eval_big.py --ckpt checkpoints/calculator_d4.pth
```

Larger multiplication is handled separately, by long multiplication: see [`../longmul/LONG_MULTIPLY_REPORT.md`](../longmul/LONG_MULTIPLY_REPORT.md).

## How it was made

1. **Configurable digit count** (`bigcalc.py`).
   - The input is D one-hot digits for |a|, D for |b|, the operator and the two sign inputs, in the same order as the 3-digit model.
   - The output is a sign plus max(D + 1, 4) digits.
   - Problems are encoded on the GPU batch by batch, because 800 million problems cannot be stored pre-encoded in 4 GB.
2. **Growing 3 → 4 digits without changing any answer** (`grow`).
   - Old input columns keep their weights.
   - Each new thousands digit gets 10 columns with small *random* weights. On old problems that digit is always 0, so only its "0" column is active, and its weight is subtracted from the bias, which cancels it exactly.
   - The new leading output digit gets random weights and a bias for "0" calibrated on all old problems.
   - Checked on all 8,031,603 old problems: the grown model gives the same answer on every one, hidden activations differ by at most 8e-6 (float rounding), and no weight is zero (`check_grow.py`).
   - Before training, it already scored 100% on problems with up to 3-digit numbers and about 2% with a 4-digit number.
3. **Fine-tuning** (`train_big.py`): 40 epochs, lr 1e-3, 24.5 min on the RTX 3050 Ti.
   - Training set: a fixed random 2,000,000 problems per + and − (about 0.45% of the space). Half are uniform and half have a uniformly chosen digit *length*, so short numbers are not drowned out.
   - Multiplication: the full signed times table.

## Results (`eval_big.py`, exhaustive)

| Operator | Problems | Wrong | Seen in training | Never seen | Accuracy on never-seen |
|---|---|---|---|---|---|
| `+` | 399,960,001 | **0** | 1,791,774 | 398,168,227 | **100%** |
| `-` | 399,960,001 | **0** | 1,791,744 | 398,168,257 | **100%** |
| `*` | 39,601 | **0** | 39,601 | 0 | n/a |

- **Every output position** (sign and all five digits) and **every number length** (1 to 4 digits) are 100%.
- **Learning curve** (validation exact accuracy):
  - 46.5% before training (the old 3-digit part is already right);
  - 99.75% by epoch 4;
  - first 100% at epoch 22;
  - 100% at every epoch from 32 on.

## What this shows

- **The network learned the addition and subtraction rule, not a lookup table.** With 3 digits it was trained on 30% of the problems; with 4 digits on less than 0.5%. In both cases it answers all the rest correctly, because addition and subtraction have a column-by-column structure the network can learn. Multiplication, which has no such simple structure for this network, stays memorised, hence the separate long-multiplication approach.
- **Growing the model works for input size, not just for width and depth.** The same "copy the small model exactly, then fine-tune" idea from Step 3 and the sign extension also adds a digit: the bigger model starts by doing everything the small one could.
- **Not done yet: a from-scratch comparison.** A 4-digit model trained from random weights (about 70 min) would show how much the warm start helps here. In the 3-digit sign extension the warm start reached 100% about 3× sooner in epochs.

## Files

- `bigcalc.py`: format, GPU encoding, `BigCalculator`, `grow()`, loading of Calculator_v2 checkpoints.
- `check_grow.py`: checks that conversion and growth are exact.
- `train_big.py`: training with a live progress bar and time remaining. `run_d4.ps1` runs training and then the full check.
- `eval_big.py`: exhaustive (or `--sample N`) evaluation with a progress bar.
- `demo_big.py`: interactive demo.
- `runs/d4_warm.*`: checkpoint, log and history. `results/d4_warm_summary.json`: the full-check results.
