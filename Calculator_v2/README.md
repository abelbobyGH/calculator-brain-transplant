# Calculator_v2: an exact, probe-able digit calculator

Step 1 of the revised capstone plan: a small neural calculator that gives
**exactly correct** answers and has internals simple enough to probe neuron by neuron.

## Why digits instead of raw numbers

The earlier models (`PREVIOUS/`, `CK_Code`) took numbers as single real values.
That gave either a trivially linear model (the gated `SimpleCal_Probe`, where the
features already do the arithmetic) or an inaccurate one (CK's MLP: about 12% slope
shrinkage and division collapse). Here every number is split into one-hot digits
and the model predicts each answer digit as a 10-way class. The network therefore
has to compute things like **carries and borrows** itself, and those are what the
probing in Step 2 will look for.

## Task

| Operator | Operand range | Result range | Training data |
|---|---|---|---|
| `+` | 0–999 | 0–1998 | 300,000 of 1,000,000 problems (rest unseen) |
| `-` | 0–999 | −999–999 | 300,000 of 1,000,000 problems (rest unseen) |
| `*` | 0–99 | 0–9801 | the whole times table (10,000 pairs) |

- **Input (63):** 3 one-hot digits of `a` (30) + 3 of `b` (30) + operator one-hot (3).
- **Output (42):** sign logits (2) + 4 digits × 10 logits (thousands → units).
- **Model:** `63 → 512 → ReLU → 512 → ReLU → 42`. ReLU makes "firing" literal:
  a neuron is exactly 0 or active.
- **Training:** AdamW (lr 2e-3, weight decay 0.1), one-cycle schedule, 100 epochs,
  multiplication rows repeated 15× per epoch so the ops are balanced.

## Results (final model, `checkpoints/calculator.pth`, epoch 100)

Checked on **every** possible problem (2,010,000 in total), not a sample:

| Operator | Problems | Exact accuracy | Never seen in training | Wrong |
|---|---|---|---|---|
| `+` | 1,000,000 | 99.9999% | 700,000 at 100.000% (rounded) | 1 |
| `-` | 1,000,000 | **100%** | 700,000 at 100% | 0 |
| `*` | 10,000 | **100%** | (whole table trained) | 0 |

The single error is **`99 + 1 = 0`**, which should be 100: a carry that has to ripple
through two 9s, and the hundreds digit misses it. In an earlier run (epoch 67,
archived in `runs/v2_epoch67/`) all 20 errors had this same long-carry/borrow
pattern, always with the hundreds digit exactly 100 off. This is the first flaw
pattern for Step 2 to trace back to specific neurons.

Training took about 5 minutes on an RTX 3050 Ti Laptop GPU (about 3 s per epoch).

## Why multiplication trains on the whole table

An earlier experiment (`runs/v1_mul_holdout/`) held out 20% of the times table.
Results on problems the model had not seen during training:

| Run | + | − | × (unseen pairs) |
|---|---|---|---|
| 256-256, weight decay 1e-4 | 99.66% | 99.52% | 19.0% |
| 256-256, weight decay 0.1 | 99.98% | 99.76% | 32.4% |
| 256-256, weight decay 1.0 | 89.0% | 84.8% | 6.2% |
| 512-512, weight decay 0.1 | 100.00% | 100.00% | 47.0% |

Addition and subtraction **generalise** (the model learns the algorithm), but
multiplication is **memorised** (100% on seen pairs, 47% on unseen). The domain
is finite, so the final model is trained on the whole times table and checked on
every entry. The memorisation-versus-algorithm contrast is kept as a finding for
Step 2.

## Files

| File | Purpose |
|---|---|
| `dataset.py` | encoding, split construction (`data/splits_v2.npz`), expression parser |
| `model.py` | `DigitCalculator`; `forward(x, return_acts=True)` returns every pre- and post-ReLU activation |
| `train.py` | training (uses CUDA automatically if available) |
| `evaluate.py` | exact accuracy on the test split and on **every** possible problem, per-digit accuracy, CSV of all wrong answers |
| `demo.py` | interactive calculator that also prints which neurons fired |
| `checkpoints/` | final model and training log |
| `results/` | evaluation summaries and error lists |
| `runs/v1_mul_holdout/` | the multiplication hold-out experiments above |

## Step 2: Probing

`probe/` contains five probing scripts and [`probe/PROBING_REPORT.md`](probe/PROBING_REPORT.md):
firing statistics, carry/borrow neurons with their input-weight tables, linear
probes per layer, ablation and patching, and the explanation of the `99 + 1`
error (a multiplication neuron, L2 N121, leaking into addition; patching it fixes the answer).

## Step 3: Expansion

`expand/` moves the trained model into deeper and wider networks that give identical
answers on all 2,010,000 problems, with dense weights and no dead neurons. It then compares
warm-start fine-tuning with training from scratch on a new task. See
[`expand/EXPANSION_REPORT.md`](expand/EXPANSION_REPORT.md).

## Extension: negative numbers

`checkpoints/calculator_signed.pth` accepts −999 … 999 for + and −, and −99 … 99 for ×.
It was made by adding two sign inputs to the trained model (no answer changes) and
fine-tuning. It gets all 8,031,603 signed problems right. See [`SIGNED_REPORT.md`](SIGNED_REPORT.md).

```powershell
python demo.py --ckpt checkpoints/calculator_signed.pth
```

## Extension: multiplying big numbers

`longmul/long_multiply.py` multiplies numbers of any length. The shorter one can have up to 11 digits. It works by
long multiplication, column by column, and every product and sum in it is done by the signed calculator. All
3,996,001 products in −999 … 999 and 305,000 random big products were correct. See
[`longmul/LONG_MULTIPLY_REPORT.md`](longmul/LONG_MULTIPLY_REPORT.md).

```powershell
python longmul/long_multiply.py "-12345 * 6789"
```

## Extension: numbers bigger than 999

`checkpoints/calculator_d4.pth` accepts −9,999 … 9,999 for + and − (and −99 … 99 for ×). It was made by growing the
signed calculator by one digit, without changing any old answer, then fine-tuning on under 0.5% of the problems. It gets
all 799,959,603 problems right, including the 99.55% it never saw. See [`bignum/BIGNUM_REPORT.md`](bignum/BIGNUM_REPORT.md).

```powershell
python bignum/demo_big.py
```

## Commands

```powershell
python -u train.py
python evaluate.py
python demo.py
```
