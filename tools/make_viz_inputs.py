"""Write the simulated statistics that the R plotting reference is built from.

R and Python draw different random numbers from the same seed, so the plotting
parity tests do not compare two simulations. This script writes one fixed set
of simulated statistics per case to ``tests/fixtures/viz/``. Then
``tools/viz_reference.R`` gives the same values to R ``infer`` and records what
R draws from them (bins, shaded tail areas, theory curves, titles, labels) in
``tests/fixtures/viz/r_viz_reference.json``.

Run both after a change to the plotting code in R ``infer`` or ``moderndive``::

    uv run python tools/make_viz_inputs.py
    Rscript tools/viz_reference.R
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

import moderndive as md
from moderndive import specify

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "viz"


def _stats(dist) -> pl.DataFrame:
    return dist.data.select("replicate", "stat")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    almonds = md.load_almonds_sample_100()
    evals = md.load_evals()
    gss = md.load_gss()
    sar = md.load_saratoga_houses()

    # One mean, null centered at 3.6 (not at 0): the two-sided mirror case.
    mean_null = (
        specify(almonds, response="weight")
        .hypothesize(null="point", mu=3.6)
        .generate(reps=1000, type="bootstrap", seed=1)
        .calculate(stat="mean")
    )
    _stats(mean_null).write_csv(OUT / "mean_null.csv")

    # Two-sample t null (theory type "Two sample t", Welch df).
    t_null = (
        specify(evals, formula="score ~ gender")
        .hypothesize(null="independence")
        .generate(reps=1000, type="permute", seed=2)
        .calculate(stat="t", order=("male", "female"))
    )
    _stats(t_null).write_csv(OUT / "t_null.csv")

    # Chi-square test of independence and ANOVA F nulls.
    chisq_null = (
        specify(gss, formula="finrela ~ sex")
        .hypothesize(null="independence")
        .generate(reps=500, type="permute", seed=3)
        .calculate(stat="Chisq")
    )
    _stats(chisq_null).write_csv(OUT / "chisq_null.csv")
    f_null = (
        specify(evals, formula="score ~ rank")
        .hypothesize(null="independence")
        .generate(reps=500, type="permute", seed=4)
        .calculate(stat="F")
    )
    _stats(f_null).write_csv(OUT / "f_null.csv")

    # A statistic with fewer than 10 distinct values: R draws a bar chart.
    rng = np.random.default_rng(5)
    few = np.round(rng.binomial(8, 0.5, size=300) / 8, 3)
    pl.DataFrame({"replicate": np.arange(1, 301), "stat": few}).write_csv(OUT / "few_values.csv")

    # Regression fit null (one row per replicate and term).
    fit_null = (
        specify(sar, formula="price ~ living_area + bedrooms")
        .hypothesize(null="independence")
        .generate(reps=300, type="permute", seed=6)
        .fit()
    )
    fit_null.data.select("replicate", "term", "estimate").write_csv(OUT / "fit_null.csv")


if __name__ == "__main__":
    main()
