"""Type I error of the two fit() permutation methods, with a correlated nuisance.

The source of the numbers in doc/guides/beyond-infer.md. Each simulated
dataset has n = 30 rows, x2 correlated 0.7 with x1, y = 3 * x1 + skewed
(exponential) noise, so x2 has no effect. For each dataset both methods test
x2 at the 5% level with 199 permutations from the same generate() call.
Also prints the mean standard deviation of each null distribution of the x2
coefficient, with the standard deviation of the observed x2 coefficient
across datasets for comparison.

    uv run python -u tools/freedman_lane_simulation.py   # about 3 minutes
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from moderndive import specify

SIMS, N, REPS, ALPHA = 400, 30, 199, 0.05


def main() -> None:
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(2026)
    methods = ("response", "freedman-lane")
    rejected = dict.fromkeys(methods, 0)
    null_sd = {m: [] for m in methods}
    observed_x2 = []
    for s in range(SIMS):
        x1 = rng.normal(size=N)
        x2 = 0.7 * x1 + np.sqrt(1 - 0.49) * rng.normal(size=N)
        y = 3 * x1 + rng.exponential(size=N)
        spec = specify(pl.DataFrame({"y": y, "x1": x1, "x2": x2}), formula="y ~ x1 + x2")
        obs = spec.fit()
        observed_x2.append(obs.estimate_for("x2"))
        gen = spec.hypothesize(null="independence").generate(reps=REPS, type="permute", seed=s)
        for m in methods:
            null = gen.fit(permutation=m)
            x2_null = null.data.filter(pl.col("term") == "x2")["estimate"].to_numpy()
            null_sd[m].append(x2_null.std(ddof=1))
            p = null.get_p_value(obs, "two-sided").filter(pl.col("term") == "x2")["p_value"][0]
            rejected[m] += p <= ALPHA
        if (s + 1) % 50 == 0:
            print(f"{s + 1}/{SIMS} datasets", flush=True)
    se = np.sqrt(ALPHA * (1 - ALPHA) / SIMS)
    print(f"rejection rate at {ALPHA} (Monte Carlo SE {se:.3f}):")
    for m in methods:
        print(f"  {m:14s} {rejected[m] / SIMS:.3f}   mean null SD of x2: {np.mean(null_sd[m]):.3f}")
    print(f"  SD of the observed x2 coefficient across datasets: {np.std(observed_x2, ddof=1):.3f}")


if __name__ == "__main__":
    main()
