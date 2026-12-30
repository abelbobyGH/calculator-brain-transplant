# Extension: multiplying big numbers with the network

## The problem

The calculator memorises its times table (−99 … 99). On products it never saw in training it gets about 47% right (see the hold-out experiment in the main README), so it cannot simply be trained on larger numbers and be expected to multiply them.

## The approach: long multiplication, every arithmetic step done by the network

A fixed, hand-written procedure, the paper method worked column by column, splits a big product into steps that the trained signed calculator (`checkpoints/calculator_signed.pth`) already does:

```
for each result column k (units, tens, hundreds, ...):
    s = carry
    for each digit pair a_i, b_j with i + j = k:
        p = NET(a_i * b_j)          one-digit product (its times table)
        s = NET(s + p)              running column sum
    result digit k = units digit of the network's answer s
    carry          = the other digits of s
sign of the result = NET(sign_a * sign_b)        (±1) × (±1)
```

**The procedure itself only:**
- loops over the columns;
- chooses which digits to send to the network;
- reads digits off the network's answers (place value).

It never adds or multiplies numbers itself. Every call goes through `NeuralALU`, which refuses any step outside the range the network was verified on.

### Example: `python long_multiply.py "-12345 * 6789"`

```
NET: 5 * 9 = 45
NET: 0 + 45 = 45        -> digit 5, carry 4
NET: 5 * 8 = 40
NET: 4 + 40 = 44
NET: 4 * 9 = 36
NET: 44 + 36 = 80       -> digit 0, carry 8
...
NET: -1 * 1 = -1        -> negative
-12345 * 6789 = -83810205   OK   (41 network steps)
```

## Why it is always right, and where it stops

- **Each step is guaranteed correct.** Every step is a problem from the domain where the signed calculator was checked exhaustively: all 8,031,603 problems are correct. So the whole product is correct too.
- **The limit is the column sum.** It must stay ≤ 999, the addition range of the network. That holds when the **shorter number has at most 11 digits**; the **longer number can have any length**. The worst case, 99,999,999,999², reaches a column sum of 980. With 12 nines the sum would exceed 999, so the procedure refuses.

## Verification (`python verify_long_multiply.py`)

| Products | Problems | Wrong | Largest column sum | Network steps each |
|---|---|---|---|---|
| **every** a × b, a, b in −999 … 999 | 3,996,001 | **0** | 260 | 19 |
| random 4-digit × 4-digit | 100,000 | **0** | 294 | 33 |
| random 6-digit × 6-digit | 100,000 | **0** | 399 | 73 |
| random 8-digit × 5-digit | 50,000 | **0** | 346 | 81 |
| random 11-digit × 11-digit | 20,000 | **0** | 603 | 243 |
| random 40-digit × 11-digit | 5,000 | **0** | 605 | 881 |
| random 100-digit × 3-digit | 5,000 | **0** | 267 | 601 |
| 99,999,999,999² (worst case) | 1 | **0** | 980 | |

## Honest framing

- **The network does not learn the algorithm.** The procedure is hand-written; the network supplies the arithmetic facts (one-digit products, sums up to 999, the sign rule), much like a pupil who knows the times table follows the method taught in school. The result shows that a small network that only memorised its times table becomes a general multiplier once a procedure feeds it the right steps, and that its exhaustive verification carries over to inputs of any length.
- **No new training was needed.** The steps are smaller than the "number × one digit" step in the original plan (option 1), so the already-verified calculator does all of them.
- **What a learned version would take.** For the network to learn the procedure itself, it would need a model that writes intermediate steps (a scratchpad / sequence model). That would be a natural next step.

## Files

- `long_multiply.py`: `NeuralALU` (range-checked network calls), `long_multiply()` (batched over many problems), and a command-line demo that prints every network step.
- `verify_long_multiply.py`: the verification above, written to `results/long_multiply_verification.json`.
