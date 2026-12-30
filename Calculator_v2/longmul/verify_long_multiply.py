"""
Verify long multiplication done by the network:
  1. every product a * b with a, b in -999..999 (3,996,001 problems)
  2. random samples of bigger numbers, up to the limit (shorter number <= 11 digits)
Writes results/long_multiply_verification.json
"""
import json, os, time
import numpy as np
from long_multiply import NeuralALU, long_multiply

HERE = os.path.dirname(os.path.abspath(__file__))
alu = NeuralALU()
out = {}
t0 = time.time()
r = np.arange(-999, 1000)
A, B = np.meshgrid(r, r, indexing="ij"); A, B = A.ravel().tolist(), B.ravel().tolist()
res, mx = long_multiply(alu, A, B)
wrong = sum(x != a * b for x, a, b in zip(res, A, B))
out["all 3-digit x 3-digit (-999..999)"] = {"n": len(A), "wrong": wrong, "max_column_sum": mx,
                                            "network_steps_per_problem": alu.problems / len(A)}
print(f"all -999..999 x -999..999: {len(A):,} problems, {wrong} wrong, largest column sum {mx}, "
      f"{alu.problems / len(A):.0f} network steps each [{time.time() - t0:.0f}s]")

rng = np.random.default_rng(0)
def rand_int(digits, n):
    return [int(rng.choice([-1, 1])) * int("".join(str(d) for d in [rng.integers(1, 10)] + list(rng.integers(0, 10, digits - 1)))) for _ in range(n)]

for da, db, n in [(4, 4, 100_000), (6, 6, 100_000), (8, 5, 50_000), (11, 11, 20_000), (40, 11, 5_000), (100, 3, 5_000)]:
    t0 = time.time(); alu.problems = 0
    A, B = rand_int(da, n), rand_int(db, n)
    res, mx = long_multiply(alu, A, B)
    wrong = sum(x != a * b for x, a, b in zip(res, A, B))
    k = f"random {da}-digit x {db}-digit"
    out[k] = {"n": n, "wrong": wrong, "max_column_sum": mx, "network_steps_per_problem": alu.problems / n}
    print(f"{k}: {n:,} problems, {wrong} wrong, largest column sum {mx}, "
          f"{alu.problems / n:.0f} network steps each [{time.time() - t0:.0f}s]")

# worst case for the column sum: all nines
for d in (11, 12):
    a = b = int("9" * d)
    try:
        (x,), mx = long_multiply(alu, [a], [b])
        print(f"{d} nines squared: {'OK' if x == a * b else 'WRONG'}, largest column sum {mx}")
        out[f"{d} nines squared"] = {"ok": x == a * b, "max_column_sum": mx}
    except ValueError as e:
        print(f"{d} nines squared: refused - {e}")
        out[f"{d} nines squared"] = {"refused": str(e)}
os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "results", "long_multiply_verification.json"), "w"), indent=2)
