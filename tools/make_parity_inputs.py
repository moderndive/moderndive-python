"""Write the fixed "simulated" statistics that tools/parity_reference.R feeds to R.

R and Python draw different random numbers, so their simulations cannot be
compared. Instead both sides use these fixed vectors as the simulated
statistics. The values include exact ties at 2.5, so the bias-corrected
interval's tie rule (R counts values equal to the estimate) is tested.

    uv run python tools/make_parity_inputs.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

OUT = Path(__file__).resolve().parents[1] / "tests/fixtures/parity"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261229)
    stats = np.round(np.r_[rng.normal(2.0, 1.5, 990), np.full(10, 2.5)], 2)
    pl.DataFrame({"stat": stats}).write_csv(OUT / "fixed_stats.csv")

    reps = 200
    centers = {"age": 0.006, "collegedegree": 1.53, "intercept": 40.6}
    spreads = {"age": 0.05, "collegedegree": 1.4, "intercept": 2.1}
    rows = []
    for r in range(1, reps + 1):
        for term, c in centers.items():
            rows.append((r, term, round(float(rng.normal(c, spreads[term])), 6)))
    pl.DataFrame(rows, schema=["replicate", "term", "estimate"], orient="row").write_csv(
        OUT / "fixed_fit.csv"
    )
    print(f"wrote {OUT}/fixed_stats.csv and fixed_fit.csv")


if __name__ == "__main__":
    main()
