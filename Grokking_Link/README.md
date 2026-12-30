# Grokking_Link: from a modular-arithmetic transformer back to the calculator

This sub-project connects the original capstone synopsis (a small Transformer on
modular arithmetic, grokking, linear probes, sparse autoencoders) to the
finished decimal calculator in `../Calculator_v2/` (which is only read here,
never changed). It has three parts:

1. **A transformer that groks** `a + b mod 97`: a PyTorch copy of the earlier
   TensorFlow model, with checkpoints saved before, during and after grokking.
2. **Looking inside it at every checkpoint**: Fourier analysis of the embeddings,
   linear probes, and a sparse autoencoder (SAE).
3. **Back to the calculator**: does it use the same "clock" trick for the digits
   (column addition is arithmetic mod 10)? And does multiplication, which the
   calculator only memorised, start to generalise ("grok") with strong weight
   decay and very long training?

Every number below was produced by the scripts in this folder. Null and partial
results are reported as they came out.

### The findings in five lines

1. **Grokking reproduced.** On unseen pairs the transformer sits at 15–38% for
   ~800 epochs, then jumps to 96.5% by epoch 1000 and 99.7% later.
2. **It grokked by building clocks.** After grokking, 79% of the number embedding
   is at 5 of 48 frequencies (mainly k = 1, 9, 37). Removing them drops accuracy to
   chance (2%).
3. **The clock forms before the jump.** Linear probes see cos/sin(w·(a+b))
   rising from epoch ~100 and saturating at ~800, while validation accuracy is
   still under 40%. Sparse-autoencoder features turn into single-frequency clock
   readers from epoch ~700. Every such feature is on k = 1, 9 or 37.
4. **The calculator uses only a partial mod-10 clock.** Its digit codes have
   periodic parts (a loop, an even/odd split), but it keeps the column sum
   on a number line, because it needs that for the carry.
5. **Multiplication does not grok** with weight decay 0.1 / 0.3 / 1.0 over 100k–200k
   steps. It reaches 29–47% on unseen pairs, no better than the original ~47%. The
   middle digits, which need partial products and carries, never generalise.

---

## 1. The modular transformer groks

**Model** (`common.py`, `train_modular.py`). Same as `PREVIOUS/Modular_Transformer/train_modular.py`:
input tokens `[a, b, +]`. One layer of 4-head self-attention with **no MLP**
(d_model 128, learned position embedding, LayerNorm before and after). The answer
is read out at the position of the `+` token. Training: AdamW, learning rate 1e-3,
**weight decay 1.0**, batch 512. The 9,409 pairs are split **40% train /
60% validation** (validation pairs are never trained on). 3,000 epochs took 4 min
20 s on the RTX 3050 Ti. Checkpoints were saved every 10 epochs up to epoch 400
and every 50 after that (98 files in `checkpoints/modular/`).

![grokking curve](figures/mod_1_grokking_curve.png)

| epoch | train acc | validation acc | weight norm |
|---:|---:|---:|---:|
| 100 | 60.7% | 15.4% | 55.7 |
| 500 | 82.5% | 26.6% | 36.6 |
| 700 | 89.9% | 32.1% | 32.0 |
| 800 | 96.1% | 37.7% | 29.4 |
| 900 | 98.5% | 55.7% | 27.7 |
| 950 | 100.0% | 80.2% | 27.1 |
| 1000 | 100.0% | **96.5%** | 26.6 |
| 3000 | 100.0% | **99.7%** | 20.5 |

**In plain words:** for its first ~700 epochs the model mostly memorises the
training pairs. Training accuracy climbs, but on unseen pairs it stays at ~15–32%.
Then, in about 250 epochs (≈740 → 990, shaded yellow in the figures),
validation accuracy shoots up to 96%. After that it slowly "cleans up" (99.7%),
while weight decay keeps shrinking the weights. Below, "memorising" = epochs
0–738, "grokking" = 738–989 (validation goes from 35% to 95%), "clean-up" = after 989.

(Compared with the earlier TensorFlow run, which grokked at epoch ~150, this run
groks later. Training accuracy also lags more here, so the gap between training
and validation is smaller than in the textbook picture. The shape is the same:
a long plateau on unseen pairs, then a sudden jump.)

## 2. What is inside, and how it changes

All of this is in `analysis/modular_analysis.py` (numbers in
`results/modular_metrics.json`) and `analysis/plot_modular.py`.

### 2a. The embeddings turn into a few "clocks" (Fourier analysis)

Each number 0..96 has a 128-dim embedding. We write each embedding dimension, as a
function of the number x, as a sum of waves cos(w·x), sin(w·x) with w = 2πk/97
for k = 1..48. A model that uses the "clock" algorithm of Nanda et al. (2023)
puts almost everything into a few frequencies k.

![embedding Fourier](figures/mod_2_embedding_fourier.png)

* At initialisation the embedding is spread evenly over all 48 frequencies
  (top-5 share ≈ 12%).
* During memorisation the share in the eventual key frequencies creeps up
  slowly (17% at epoch 400, 25% at 700). During grokking it rises steeply,
  to 66% at epoch 1000 and 79% in clean-up.
* The final embedding is dominated by **k = 37, 1, 9** (23%, 21%, 21% of the
  embedding), with smaller amounts at k = 2 and 23. Each number has been placed
  on three "clock faces", which turn at different speeds.

**Causal check (ablation).** We rebuilt the embedding from its key-frequency
part only (k = 1, 2, 9, 23, 37), and separately removed exactly that part:

| embedding | accuracy on all 9,409 pairs (final model) |
|---|---:|
| unchanged | 99.8% |
| **only** the key frequencies (5 of 48) | 74% |
| key frequencies **removed** (43 of 48 kept) | **2.2%** (chance = 1%) |

Removing ~80% of the embedding's size at the key frequencies destroys the model,
and keeping only those 5 frequencies keeps three quarters of its accuracy. The
clock frequencies are what the model actually uses. The other frequencies still
carry a little (about 25 points of accuracy), so the picture is mostly, not
perfectly, clean. Before grokking the same ablations do nothing special, because
there is no clock yet (figure 3, right).

### 2b. Linear probes: the "answer clock" forms *before* the jump

Probes are fitted on half of all pairs and scored (R²) on the other half. They are
fitted on the activation the answer is read from (the post-LayerNorm vector at the
`+` position).

![probes](figures/mod_3_probes_ablation.png)

* **cos/sin(w·(a+b))**, the clock hand pointing at the answer, is the signal
  that matters. At the three main frequencies it rises **gradually during
  memorisation**, then saturates at R² ≈ 0.74:
  * k = 9: R² 0.12 (epoch 200), 0.46 (epoch 600), 0.74 (epoch 800)
  * k = 1: R² 0.26 (epoch 600), 0.66 (epoch 800)
  * k = 37: forms last, R² 0.49 at epoch 900, 0.73 at epoch 1000
  * control frequencies (not used by the model): R² ≈ 0 throughout.
  * k = 2 and 23 appear in the embedding but **not** in the answer (R² < 0.05).
* A linear probe for the answer itself, (a+b) mod 97, goes from 16% (epoch 400)
  to 58% (epoch 800) to 100% (epoch 1000). It leads the model's own validation
  accuracy (38% at epoch 800).
* Probes for cos/sin(w·a) and cos/sin(w·b) alone are **not informative here**.
  This position mixes a and b, and with 128 dimensions for 97 values almost any
  function of a can be partly decoded even at initialisation (R² ≈ 0.45 for key
  *and* control frequencies at epoch 0). We report them but draw no conclusion.

**Meaning:** grokking is not a sudden discovery. The generalising circuit
(the answer clock) is built slowly, frequency by frequency, while the model
still looks like it is only memorising. The sudden jump in validation accuracy
is the moment this circuit becomes strong enough to outvote the memorised
lookup table. Weight decay then removes what is left of the lookup table
(the weight norm falls from 29 to 20). This matches the "circuit formation →
clean-up" story of Nanda et al. (2023).

A 2-D Fourier picture of the same activation over the 97×97 grid of (a, b)
shows this directly. Early on the power is everywhere. After grokking it sits in
a few bright spots at (±k, ±k) for k = 1, 9, 37:

![2-D Fourier](figures/mod_5_activation_fourier2d.png)

At the final checkpoint, **75%** of the activation's variance is a function of
the answer a+b, **12%** a function of a−b (spots on the other diagonal: a
by-product of building cos(w(a+b)) from products of cos(wa) and cos(wb) in an
attention-only model), and only 5% each of a or b alone.

### 2c. Sparse autoencoder: features become clock readers

At 21 checkpoints we trained an SAE on the same activation (128 → 512
features, ReLU, L1 penalty 0.1, unit-norm decoder; about 17–25 features active
per input; 2–6% of variance unexplained). For every live feature we measured:

* **direction purity:** project the activations onto the feature's decoder
  direction, take the 2-D Fourier transform over the (a, b) grid, and find the
  share of its variance at the single best frequency k. Random directions score
  ≈ 0.1%.
* **answer dependence:** the share of the feature's variance explained by the
  answer (a+b) mod 97 (vs. by a alone or b alone).

![SAE](figures/mod_4_sae.png)

| epoch | phase | features with direction purity > 50% | …on a key frequency | feature variance explained by the answer | …by a or b alone |
|---:|---|---:|---:|---:|---:|
| 200 | memorising | 0% | n/a | 2% | 16% |
| 600 | memorising | 0% | n/a | 2% | 16% |
| 700 | memorising | 26% | 100% | 3% | 16% |
| 800 | grokking | 48% | 100% | 5% | 15% |
| 950 | grokking | 53% | 100% | 26% | 9% |
| 1000 | end of grokking | 52% | 100% | 36% | 6% |
| 3000 | clean-up | 49% | 100% | 42% | 5% |

* Before ~epoch 650 no SAE feature corresponds to a clock. The features are
  scattered, lookup-table-like directions. From epoch 700 on, about half of the
  features read **exactly one** clock frequency, and **every** such feature is
  on a key frequency. In the final SAE they split as 73 features on k = 1, 46 on
  k = 9 and 34 on k = 37: the three frequencies the probes found, with nothing on
  the 45 other frequencies.
* The SAE also gets simpler: live features drop from 512 to ~300 after grokking,
  and it fits better (2% unexplained, vs. 6% at epoch 600).
* The SAE features follow the answer clock **later** than the probes do
  (answer dependence jumps between 900 and 1000, the probes at 600–800). On their
  own, sparse features of the activation would have spotted the circuit only
  around the jump.
* **Honest limit:** no single SAE feature is a clean "the answer is s" detector
  (none is >90% explained by the answer; the average is 42%). The features read a
  clock direction, but each one switches on over an arc of that clock, so it also
  picks up the a−b by-product. The SAE finds the *clock axes*, not one feature per
  answer.

---

## 3. Back to the calculator

### 3a. Does the calculator use a mod-10 clock for its digits?

Column addition is modular arithmetic: units answer = (a₀ + b₀) mod 10,
tens answer = (a₁ + b₁ + carry) mod 10. If the calculator
(`Calculator_v2/checkpoints/calculator.pth`, ReLU MLP 63 → 512 → 512 → 42) had
found the transformer's trick, then for each answer column the **average hidden
vector for each answer digit 0–9** would lie on a circle. The Fourier spectrum of
those 10 averages would then be one tall bar, instead of flat (each digit its own
unrelated direction, like a one-hot "lookup" code) or mostly k = 1 with a fading
tail (a "ramp": digits on a number line).
Script: `calculator_link/calculator_clock.py`; 200,000 random problems per
operator; numbers in `results/calculator_clock.json`.

![centroid spectra](figures/calc_centroid_spectra.png)
![units digit centroids](figures/calc_units_centroids_pca.png)

| addition, layer h2 | k=1 | k=2 | k=3 | k=4 | k=5 |
|---|---:|---:|---:|---:|---:|
| units answer digit | 0.27 | 0.27 | 0.01 | 0.10 | 0.35 |
| tens answer digit | 0.49 | 0.21 | 0.01 | 0.01 | 0.28 |
| hundreds answer digit | 0.51 | 0.41 | 0.04 | 0.04 | 0.00 |
| *one-hot reference (no structure)* | 0.22 | 0.22 | 0.22 | 0.22 | 0.11 |
| *ramp reference (number line)* | 0.64 | 0.18 | 0.09 | 0.07 | 0.03 |
| *modular transformer, mod 97 (top-3 of 48 frequencies)* | | | | | **0.99** in 3 |

What we found:

* **It is not a clean mod-10 clock.** No answer digit puts most of its
  structure into one frequency the way the transformer does (99% in 3 of 48
  frequencies). The calculator's digit codes spread over 2–3 of the 5 possible
  frequencies.
* **But it is not a plain lookup table either.** Some structure is present:
  * k = 3 is almost empty at every layer (≤ 4%), against 22% for a one-hot code.
  * In layer 1 the ten units-digit averages form a rough **loop**
    0→1→2→3→4→…→9→back near 0 (picture, middle).
  * In layer 2 they split into an **even/odd** arrangement
    (left column 0, 2, 4, 6, 8; right column 1, 3, 5, 7, 9; picture, right).
    That is the k = 5 component: parity. It sits together with a k = 2
    component (the digit mod 5).
  * Linear probes read cos/sin(2πk·digit/10) from layer 2 with R² 0.87–0.98 for
    k = 1, 2, 5 (units digit, addition), but only 0.23 for k = 3.
* **The calculator keeps the sum before the wrap-around.** In layer 2 a linear
  probe recovers the raw column sum (0–19, before taking mod 10) just as well as
  the answer digit (100% for both). For addition, the Fourier spectrum of the 20
  raw sums looks like a **number line** (k = 1 share 0.52–0.60 in every column of
  both layers), not a 10-periodic clock (k = 2, the period-10 wave, only
  0.09–0.17). Subtraction is similar, except in the hundreds column, where the
  period-10 share reaches 0.3. The calculator needs the
  un-wrapped sum: whether it is ≥ 10 decides the carry into the next column. The
  mod-97 task never needs that, so a pure clock is enough there.
* **First-layer weights:** for each hidden neuron, the 10 weights from one input
  digit look a little more like a single wave than random numbers do (best single
  frequency: 61% of the weight pattern, vs. 48% for random 10-vectors). They are
  not ramps either (a straight line explains 16–22% on average). This is weak
  structure, not a clock.

**Meaning:** the two networks solve "add, then wrap" differently because the
tasks reward different things. The transformer only ever needs the answer mod 97,
and rotating clocks are the cheapest way to get it. The calculator must also send
a carry onward, so it keeps a number-line copy of the column sum. On top of that
it builds a partial periodic code (loop, parity, mod-5) for the digit it writes.
**Verdict: partial, not a clean mod-10 clock.**

### 3b. Does multiplication grok?

The calculator memorised multiplication. In the earlier hold-out runs
(`Calculator_v2/runs/v1_mul_holdout/`, at most 100 epochs) the best model got
100% on the 8,000 seen pairs of the 100×100 times table but only ~47% on the
2,000 unseen pairs. Grokking usually needs strong weight decay **and** training
far past the point of memorisation, so we tried exactly that. The network type
and encoding are unchanged (DigitCalculator 512-512, one-hot digits, four
answer-digit outputs) and so is the seen/unseen split
(`splits_v1_mul_holdout.npz`). We trained on multiplication only, full batch,
AdamW lr 1e-3, constant learning rate, for 100k–200k steps.
Script: `calculator_link/train_mul_grok.py`; numbers in `results/mul_grok_summary.json`.

![multiplication grokking test](figures/calc_mul_grokking.png)

| weight decay | steps | seen pairs | unseen pairs (final / best) | unseen digit accuracy: thousands / hundreds / tens / units | time |
|---:|---:|---:|---:|---|---:|
| 0.1 | 100,000 | 100% | 29.0% / 32.3% | 96% / 48% / 59% / 100% | 22 min |
| 0.3 | 200,000 | 100% | **47.3% / 47.7%** | 97% / 57% / 82% / 100% | 39 min |
| 1.0 | 200,000 | 98.4% | 43.6% / 45.0% | 97% / 59% / 73% / 100% | 36 min |
| *earlier calculator (mixed +, −, ×; ≤100 epochs)* | | *100%* | *~47%* | | |

**Result: multiplication did not grok.** This is a null result.

* No run shows the sudden jump on unseen pairs seen in figure 1. The unseen
  accuracy creeps up slowly (the x-axis is logarithmic). The best run
  (weight decay 0.3) ends at 47.3%, the same level as the earlier calculator.
* Weight decay 1.0, the setting that made the mod-97 transformer grok, is too
  strong for this network. It never finishes memorising (98.4% on seen pairs), and
  its weights do **not** shrink after memorisation (the norm stays ≈ 66). Grokking
  needs that shrinking. In the transformer the norm fell from 29 to 20 after the jump.
* Weight decay 0.1 memorises fastest and generalises worst (29%). More
  regularisation helps a bit, but steadily, not as a phase change.
* With weight decay 0.3 training becomes unstable after ~20k steps (repeated
  spikes in loss and weight norm). The tens-digit accuracy on unseen pairs is still
  rising at the end (82%). We **cannot rule out** a much later or slower transition
  with millions of steps or other settings; we only show it does not happen within
  200k full-batch steps (~40 min per run).
* **Which digits generalise says why.** The units digit of a×b is
  (a₀·b₀) mod 10, which depends only on the two units digits. All 100
  combinations appear in training, so it is 100% right on unseen pairs. The
  thousands digit is mostly "how big is the product", which is also easy (97%).
  The **hundreds and tens digits** need the partial products a₁·b₀, a₀·b₁, a₁·b₁
  added together with carries. That is a real multi-step algorithm, and the
  network does not find it (hundreds stays 48–59%). Addition has no such middle
  step (each column needs only its own two digits and one carry), which is why
  + and − generalised easily and × did not.

**Meaning:** grokking is not automatic. The mod-97 task has a compact
algorithm (rotate three clocks) that a small network can express and that weight
decay prefers over a lookup table. For the times table, in this encoding and
network, either no such compact circuit is within easy reach, or reaching it
takes far longer than we tried. The calculator's "+ and − generalise,
× is memorised" finding therefore holds up under strong weight decay and
200k steps of training.

---

## Files

| Path | What it is |
|---|---|
| `common.py` | model, dataset, Fourier basis, progress bar (imported from `Calculator_v2/bignum/progress.py`) |
| `train_modular.py` | Step 1: trains the mod-97 transformer, saves checkpoints + `history.json` |
| `analysis/modular_analysis.py` | Step 2: Fourier, ablation, probes, SAE at every checkpoint → `results/modular_metrics.json` |
| `analysis/plot_modular.py` | figures `mod_1` … `mod_5` |
| `calculator_link/calculator_clock.py` | Step 3a: mod-10 clock test on the calculator → `results/calculator_clock.json`, `calc_*` figures |
| `calculator_link/train_mul_grok.py` | Step 3b: long × hold-out training with strong weight decay |
| `calculator_link/plot_mul.py` | figure `calc_mul_grokking.png`, `results/mul_grok_summary.json` |
| `checkpoints/modular/` | 98 transformer checkpoints (epoch 0 … 3000), `history.json`, `train.log` |
| `explainer/` | interactive page "The clock inside" (`index.html`; data from `explainer/build_data.py`), published at https://abelbobygh.github.io/calculator-brain-transplant/grokking/. To view it locally, serve the folder: `python -m http.server 8766 --directory explainer` |
| `checkpoints/mul_grok/` | × runs: checkpoints at ~30 log-spaced steps, histories, logs |

Reproduce (from this folder, about 30–60 min in total on the RTX 3050 Ti; every long step shows a progress bar with time remaining):

```powershell
python -u train_modular.py
```
```powershell
python -u analysis/modular_analysis.py; python analysis/plot_modular.py
```
```powershell
python -u calculator_link/calculator_clock.py
```
```powershell
python -u calculator_link/train_mul_grok.py --weight_decay 1.0 --steps 200000 --tag wd1
```
```powershell
python calculator_link/plot_mul.py
```

Reference: N. Nanda, L. Chan, T. Lieberum, J. Smith, J. Steinhardt,
"Progress measures for grokking via mechanistic interpretability", ICLR 2023.
