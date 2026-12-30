# Step 2: Probing the Calculator_v2 network

**Model probed:** `checkpoints/calculator.pth`, an MLP with the shape 63 → 512 → ReLU → 512 → ReLU → 42. It answers 2,009,999 of the 2,010,000 possible problems exactly; the one error is 99 + 1.

**Question:** which neurons fire, why and how they fire, and where the flaws come from.

Every number below comes from the scripts in this folder (`p1_…` to `p5_…`). Raw outputs are in `results/` and figures in `figures/`. Unless stated otherwise, the probe set is 50,000 random + problems, 50,000 random − problems and the full times table (10,000).

---

## Probe 1: Which neurons fire (`p1_firing.py`)

![firing overview](figures/p1_firing_overview.png)

| | Layer 1 | Layer 2 |
|---|---|---|
| Dead (never fire) | 0 | **45** |
| Fire for one operator only | 5 (× only) | 6 (× only) |
| Silent for exactly one operator | 25 | 11 |
| Shared ("mixed") | 482 | 450 |
| Mean neurons firing per problem (+ / − / ×) | 159 / 177 / **235** | 242 / 201 / 259 |

**Findings**
- **Neurons are shared between operators.** Each neuron has a preferred operator (the three blocks in the heatmap), but almost none are exclusive to one. The network reuses most of its units for all three operations.
- **Multiplication uses the most layer-1 neurons**: 235 per problem, against 159 for addition. This fits the Step 1 result that multiplication is memorised, not computed. Storing a 10,000-entry lookup table needs more of the network than running a carry algorithm.
- **45 layer-2 neurons are dead.** They were most likely switched off by the strong weight decay (0.1). This is spare capacity, and it matters for Step 3.

## Probe 2: Which neurons encode carries, borrows and sign, and why (`p2_variable_neurons.py`)

![best neuron per variable](figures/p2_best_neuron_per_variable.png)
![neuron cards](figures/p2_neuron_cards.png)

Each layer-1 neuron receives a one-hot input, so its pre-activation is **exactly** the sum of seven entries from its weight table:

`bias + W[a hundreds] + W[a tens] + W[a units] + W[b hundreds] + W[b tens] + W[b units] + W[operator]`

So the weight table on each neuron card is a complete explanation of when that neuron fires.

| Variable | Best L1 neuron (r) | Best L2 neuron (r) | L2 fires when variable = 1 / 0 |
|---|---|---|---|
| + carry out of units | N194 (−0.69) | N317 (+0.78) | 96% / 17% |
| + carry out of tens | N492 (−0.79) | **N114 (+0.81)** | 98% / 12% |
| + carry out of hundreds | N402 (+0.72) | N264 (+0.88) | 100% / 46% |
| − result negative | N124 (+0.78) | N224 (−0.80) | 3% / 94% |
| − borrow from tens | N225 (+0.08) | N419 (+0.36) | 36% / 15% |
| − borrow from hundreds | N1 (+0.06) | N423 (−0.26) | 55% / 50% |
| × units × units ≥ 10 | N272 (+0.64) | N315 (−0.61) | 37% / 91% |

**Why and how they fire**
- **L1 N194 detects "small units-column sum".** Its weights fall steadily with the value of a's units digit (+0.6 for 0 down to −1.5 for 9), and similarly for b's units digit. It therefore fires only when a_units + b_units is small, which means no carry. It is a learned threshold on the column sum.
- **L1 N492 does the same for the tens column but ignores the units column completely.** Layer 1 cannot know whether a carry is arriving from the units, so this information has to be combined in layer 2.
- **L2 N114 is the tens-carry neuron.** Its activation map over (units sum, tens sum) shows the correct staircase: it fires when the tens sum is 10 or more. It *also* fires when the tens sum is 9 and the units carry, but only weakly. That case is where the model's flaws concentrate (Probe 5).
- **L1 N124 compares the hundreds digits.** Its weights go down with a's hundreds digit and up with b's hundreds digit, so it approximates "a < b" from the most significant digits.
- **Subtraction borrows have no single neuron** (best r = 0.36). Probe 3 shows why.

## Probe 3: Where each variable becomes readable (`p3_linear_probes.py`)

![linear probes](figures/p3_linear_probes.png)

Held-out balanced accuracy of a logistic-regression probe (50% = chance):

| Variable | Input | Layer 1 | Layer 2 |
|---|---|---|---|
| + carry out of units / tens / hundreds | 100 / 99.9 / 99.7 | 100 / 100 / 99.9 | 100 / 100 / 100 |
| + chained carry (tens = 9) | **74.4** | **100** | 100 |
| + chained carry (hundreds = 9) | **71.2** | **99.9** | 100 |
| − result negative | 99.7 | 99.9 | 100 |
| − borrow from tens | **50.5** | 74.4 | **99.9** |
| − borrow from hundreds | **50.3** | 76.6 | **99.7** |
| − chained borrow | 50.6 | 96.0 | 99.8 |

**Findings**
- **The network computes these variables.** A linear probe can't read them from the input, but can from the hidden layers. Chained carries appear in layer 1. Subtraction borrows only become readable in **layer 2**.
- **Borrows need two layers.** A borrow in |a − b| depends on which number is bigger, and that decision itself takes a layer. So the borrow is spread across many layer-2 neurons rather than held by one, which matches Probe 2.

## Probe 4: Causal tests (`p4_ablation_patching.py`)

![ablation and patching](figures/p4_ablation_patching.png)

There are two interventions. **Ablation** replaces the k neurons most correlated with a variable by their mean activation. **Injection / removal** overwrites them with their mean on problems where the variable is 1 (or 0), and checks whether the answer shifts by exactly the value of that carry.

| Variable | Accuracy after ablating top 30 L1 neurons (30 random) | Injection / removal with 30 L2 neurons |
|---|---|---|
| + carry out of units | 77.8% (96.8%) | 17.5% / 0.9% |
| + carry out of tens | 72.3% (97.9%) | 1.8% / 7.4% |
| + carry out of hundreds | **40.4%** (98.6%) | **93.2% / 97.7%** |
| − borrow from tens | 91.7% (99.7%) | 16.5% / 21.8% |
| − borrow from hundreds | 96.0% (98.7%) | 0.0% / 0.2% |

**Findings**
- **The neurons found by correlation are causally important.** Ablating them does far more damage than ablating the same number of random neurons; for the hundreds carry, 40% accuracy against 99%.
- **The network is highly redundant.** Removing up to 10 of the top neurons changes almost nothing. The information is spread across many units.
- **The thousands carry is a clean switch.** Writing 30 layer-2 neurons adds or removes exactly 1000 in 93% / 98% of problems. This works because that carry *is* the output digit.
- **Lower carries and the borrows are not separate switches.** The network stores them combined with the digit values ("the tens digit is 7 *and* there's a carry"). A single average carry pattern can't be added on top without breaking the digit information, so injection mostly fails. This is a real finding about *how* the network represents arithmetic: as combined patterns, not as a carry bit next to a digit sum.

## Probe 5: Patterns of flawed behaviour and the 99 + 1 failure (`p5_failure_99plus1.py`)

![margins](figures/p5_margins_and_lookalikes.png)
![99 + 1 neurons](figures/p5_99plus1_neurons.png)

**Margin** = logit of the correct digit minus the best wrong digit, taken for the weakest digit of each answer. It was computed on **all 2,000,000** + and − problems.

| | + | − |
|---|---|---|
| Problems with a column summing to 9 (+) / equal digits (−) | 19.0% of all | 19.0% of all |
| … among the 200 least-confident problems | **66%** | **86%** |
| Median margin with 0 / 1 / 2 such columns | 14.0 / 12.8 / **10.0** | 13.1 / 12.0 / **8.2** |
| Least-confident problems | 99+1 (−1.7, wrong), 4+95, 95+9, 79+21 | 99−798, 0−100, 67−267, 895−96 |

- **The flaw pattern: columns that sum to exactly 9 (or have equal digits in subtraction).** In these columns the output digit depends entirely on whether a carry or borrow arrives from below. Confidence drops with every such column. **19 of the 20 errors** made by the under-trained epoch-67 model had this pattern, though only 8 had a carry that actually rippled. The model fails in both directions on these columns: it misses a carry (99 + 1 → 0) or invents one (4 + 95 → 199).

**Why 99 + 1 specifically fails**
- **It is the only failure among its 450 look-alikes.** These are problems where the units carry must pass through a tens column summing to 9 to make the hundreds digit 1. For 99 + 1, the logit gap between hundreds '1' and '0' is **−1.72**. For the other 449 the median is **+11.25** and the minimum is +2.34.
- **The carry neurons work as usual.** What breaks it is an interfering neuron. Layer-2 **N121** fires on 42% of multiplication problems and only about 1% of additions, and it tracks "small product". It votes for hundreds digit **0** (readout weight +0.92) and against **1** (−1.11), which is right for small products. On 99 + 1 it fires at 1.13, against 0.03 on the look-alikes, because the input looks like a small-operand problem (a < 100, b < 10). N121 fires on 35% of such additions.
- **Repair test:** setting N121 alone to its look-alike mean makes the model answer **99 + 1 = 100**.

**Conclusion:** the one remaining error is **interference between operators**. A neuron shared with the memorised times table fires on an addition whose operands look like a small multiplication. Its vote lands on the most fragile kind of column, a tens column summing to 9 that depends on an incoming carry, so it flips that digit.

---

## Summary for the report

1. **Firing:** most neurons are shared across operators. Multiplication uses the most neurons, which matches memorisation. 45 layer-2 neurons are dead.
2. **Why neurons fire:** layer-1 neurons are column-sum thresholds and digit comparators, readable straight from their weight tables. Layer 2 combines columns to produce carries, chained carries and borrows.
3. **Where variables appear:** carries and chained carries in layer 1, borrows only in layer 2.
4. **Causation:** the identified neurons matter far more than random ones. The thousands carry is a clean switch, while lower carries are stored combined with digit values.
5. **Flaws:** confidence collapses on columns that sum to 9 or have equal digits. The single remaining error (99 + 1) comes from a multiplication neuron leaking into addition, and patching that one neuron fixes it.

## How to reproduce

```powershell
cd probe
python p1_firing.py
python p2_variable_neurons.py
python p3_linear_probes.py
python p4_ablation_patching.py
python p5_failure_99plus1.py
```
