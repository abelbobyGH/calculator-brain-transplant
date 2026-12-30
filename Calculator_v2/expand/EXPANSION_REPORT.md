# Step 3: Transferring the small calculator into bigger networks

**Goal:** train only a small model, then move what it learned into a bigger, deeper model that gives the same answers. Then test whether that is actually useful.

**Small model:** `checkpoints/calculator.pth`. Its shape is 63 → 512 → 512 → 42, with 316,970 parameters. It gets 2,009,999 of the 2,010,000 possible problems right; the one error is 99 + 1.

## 1. How the transfer works (`expand.py`)

The network is treated as a stack of linear maps with ReLU between them. Three operations are combined. Each one leaves the output unchanged on every valid problem, and none of them uses zero padding.

| Operation | What it does | Why the output is unchanged |
|---|---|---|
| **Recycle dead neurons** | The 45 layer-2 neurons that never fire (Step 2) are overwritten with copies of live neurons. Each live neuron's outgoing weights are split between it and its copy (random split between 25% and 75%). | A dead neuron contributed exactly 0. Two copies whose outgoing weights add up to the original contribute the same as the original. |
| **Deepen** | A new ReLU layer is inserted after a hidden layer h. Its neurons are the positive and negative halves of h's **principal directions**: `u = ReLU([P h ; −P h])`. P comes from the exact covariance of h over all 2,010,000 problems. | ReLU(z) − ReLU(−z) = z and PᵀP = I, so h = Pᵀ(u₊ − u₋). This is folded into the next layer's weights. The constant part that P drops is folded into the next layer's bias. |
| **Widen** (Net2WiderNet, Chen et al. 2016) | Neurons are cloned to reach the target width. Each neuron's outgoing weights are split between its clones in **random unequal** proportions. | The clones' contributions add up to the original. Because the splits are unequal, clones get different gradients and can become different neurons during fine-tuning. |

### What the new layers contain

![principal directions](figures/principal_directions.png)

Each inserted neuron is half of a principal direction of the small model's activity. These directions match the variables found in Step 2:

| Layer 2 direction | Variance | Most correlated with |
|---|---|---|
| PC1 | 19.7% | operator + versus − (r = −0.92 / +0.94) |
| PC2 | 8.6% | tens carry (+0.78), a < b (−0.64) |
| PC3 | 6.2% | a < b (+0.88) |
| PC4 | 5.8% | operator × (−0.76) |
| PC7 | 3.1% | hundreds carry (+0.52) |

Layer 2's activity varies in exactly **467 = 512 − 45** directions. The 45 dead neurons carried no information, and recycling accounts for exactly those directions. Layer 1 needs 307 directions for 99% of its variance, and layer 2 needs 262.

## 2. Verification on every problem

| Model | Hidden layers | Parameters | Zero weights | Identical answers to the small model | Max logit difference |
|---|---|---|---|---|---|
| small | 512, 512 | 316,970 | 0% | (reference) | (reference) |
| **deeper** | 512, 1024, 512, 1024 | 1,651,242 | **0.0000%** | **2,010,000 / 2,010,000** | 3.8 × 10⁻⁴ |
| **wider** | 1024, 1024 | 1,158,186 | **0.0000%** | **2,010,000 / 2,010,000** | 2.9 × 10⁻⁴ |
| **deep_wide** | 1024, 1024, 1024, 1024 | 3,257,386 | **0.0000%** | **2,010,000 / 2,010,000** | 4.0 × 10⁻⁴ |

All three bigger models reproduce the small model exactly, including its single error (99 + 1 = 0). The logit differences are float32 rounding. Nothing is padded with zeros, and every neuron is used:

![expanded firing](figures/expanded_firing.png)

| Model | Dead neurons per layer | Fraction firing per layer |
|---|---|---|
| small | 0, **45** | 34%, 44% |
| deeper | 0, 0, 0, 0 | 34%, 50%, 48%, 51% |
| wider | 0, 0 | 34%, 48% |
| deep_wide | 0, 0, 0, 0 | 34%, 50%, 48%, 51% |

## 3. Is "train small, then grow" useful? (`finetune.py`)

Copying a model exactly into a bigger one gives it no new ability on its own. The benefit has to come from **training the bigger copy further**. So all models were given a **new task** in the same input/output format: **3-digit × 1-digit multiplication** (100–999 × 0–9, and 0–9 × 100–999). That makes 18,000 new problems. Half were used for training and half held out to test generalisation. Each epoch also replays the same number of old training problems, to measure forgetting.

All conditions use the same data, 30 epochs, AdamW (lr 1e-3, weight decay 0.1) and a one-cycle schedule. Results are over **3 seeds**; each seed uses a different train/held-out split of the new problems.

![fine-tuning curves](figures/finetune_curves.png)

| Condition | New task, held-out exact | Epochs to 90% held-out | Lowest old × accuracy during fine-tuning | Original task afterwards (all 2,010,000) | 99 + 1 |
|---|---|---|---|---|---|
| small, continued | 88.9% ± 0.3% | never | 54% | 99.9934% | fixed 3/3 |
| wider, warm start | 92.1% ± 0.4% | 15, 16, 18 | 58% | 99.9991% | fixed 3/3 |
| **deep_wide, warm start** | **98.2% ± 0.2%** | **10, 10, 11** | **79%** | **100.0000% (all 3 seeds)** | fixed 3/3 |
| deep_wide, from scratch | 91.9% ± 0.3% | 20, 19, 17 | 3% | 99.9988% | fixed 3/3 |

### Longer training (seed 0): does the advantage last?

| Run | New task, held-out at end (best) | Epochs to 90% / 99% | Fine-tuning time | Original task afterwards |
|---|---|---|---|---|
| deep_wide, warm start, 100 epochs | 99.71% (99.84%) | 18 / **35** | 290 s | 100.0000% |
| deep_wide, from scratch, 130 epochs | 99.58% (99.88%) | 37 / 58 | 379 s | 100.0000% |

130 scratch epochs is about the same total compute as the warm-start path: about 5 minutes to train the small model, plus 30 fine-tuning epochs. These runs use a longer one-cycle schedule, so their early epochs are not comparable with the 30-epoch runs above.

**Findings**
1. **With a fixed fine-tuning budget, the warm-started big model wins clearly.** After 30 epochs, the expanded deep_wide model gets 98.2% of the held-out new problems right. The same architecture from random initialisation gets 91.9%, and the small model 88.9%. The gap holds on every seed, with spreads of only 0.2–0.4%.
2. **It learns about twice as fast:** 90% held-out in 10–11 epochs against 17–20, and, in the longer runs, 99% in 35 epochs against 58.
3. **It never loses the old skills.** Its lowest old times-table accuracy during fine-tuning was 79%, against 3% for the scratch model, which starts from nothing. Afterwards it answers **all 2,010,000 original problems correctly** on every seed, including 99 + 1 = 100.
4. **Depth matters, not just size.** The wider warm start (2 layers, 1.2M parameters) only reaches 92.1%. The extra layers give room for the multi-step carrying that 3-digit × 1-digit multiplication needs.
5. **But the final quality is the same.** Given enough training, the scratch model catches up: 99.58% against 99.71% at the end, and 99.88% against 99.84% at best. Expansion buys **speed and stability**, not a better final model.
6. **The compute saving depends on the small model already existing.** For a single new task, counting the small model's ~5 minutes of training, training the big model from scratch reached 99% with less total compute. The case for "train small, then grow" is **reuse**: train the small model once, then expand and fine-tune it whenever a bigger or extended model is needed. Each expansion then gets a model that is correct from the first step and learns the new skill quickly without forgetting.

### Answer to the original question

> *"We only need to train a smaller model, yet it can work in a bigger layer model by finding a distribution that gives us the same output."*

- **Yes, the distribution exists, and it was found exactly.** Every expanded model gives identical answers on all 2,010,000 problems, with fully dense weights and no dead neurons. The new layers are interpretable: they are the principal directions of what the small model computes.
- **Copying alone adds no new ability.** The bigger model is the same function until it is trained further.
- **The benefit of the bigger copy:** it is correct from the first step, learns a new skill faster, and keeps the old ones. It does not end up better than a big model trained from scratch for long enough.

## Files

| File | Purpose |
|---|---|
| `expand.py` | the three operations, the recipes (`deeper`, `wider`, `deep_wide`), and verification on all 2,010,000 problems |
| `probe_expanded.py` | neuron activity in the expanded models and what the principal directions mean |
| `finetune.py` | warm-start versus from-scratch experiment on the new task |
| `aggregate_seeds.py`, `plot_finetune.py` | seed summary table and learning curves |
| `checkpoints/` | expanded models (`deeper`, `wider`, `deep_wide`); fine-tuned models `ft_<condition>_seed<n>.pth` (30 epochs), plus `ft_deep_wide_warm_100ep_seed0.pth` and `ft_deep_wide_scratch_130ep_seed0.pth` (longer runs; they replace the 30-epoch seed-0 checkpoints of those two conditions, whose results remain in `results/finetune_*_all_seed0.json`) |
| `results/` | JSON summaries and logs |

```powershell
python -u expand.py --all
python probe_expanded.py
python -u finetune.py --seed 0
python aggregate_seeds.py
python plot_finetune.py
```
