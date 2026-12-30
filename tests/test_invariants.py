"""Rules that every inference result must follow, over a grid of inputs.

Added December 30, 2026, after three outside reports (theory p-value underflow,
F and chi-square mirror, issue #24) that each broke one of these rules at an
extreme input. Each test loops over its grid and reports every case that
breaks the rule, so one failure shows the whole pattern.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import plotnine
import polars as pl
import pytest

import moderndive as md

THEORY = [
    ("z", None),
    ("t", 1),
    ("t", 3),
    ("t", 30),
    ("Chisq", 1),
    ("Chisq", 4),
    ("Chisq", 100),
    ("F", (1, 1)),
    ("F", (5, 10)),
    ("F", (50, 200)),
]
QS = [1e-12, 1e-6, 1e-3, 0.025, 0.3, 0.5, 0.7, 0.975, 0.999, 1 - 1e-6, 1 - 1e-12]
DIRS = ["left", "right", "two-sided"]


def _assume(name, df):
    return md.assume(name, df=df) if df is not None else md.assume(name)


def _report(fails):
    assert not fails, f"{len(fails)} cases break the rule:\n" + "\n".join(fails[:20])


def test_theory_p_values_follow_the_tails():
    """p-values equal the tail areas, stay in [0, 1], and aliases agree."""
    fails = []
    for name, df in THEORY:
        t = _assume(name, df)
        d = t._dist()
        xs = [float(d.ppf(q)) for q in QS] + [0.0, -1.0, math.inf, -math.inf]
        for x in (x for x in xs if not math.isnan(x)):
            lo, up = float(d.cdf(x)), float(d.sf(x))
            want = {"left": lo, "right": up, "two-sided": min(1.0, 2 * min(lo, up))}
            for dr in DIRS:
                got = float(t.get_p_value(x, dr)["p_value"][0])
                if not (0.0 <= got <= 1.0 and math.isclose(got, want[dr], rel_tol=1e-12)):
                    fails.append(f"{name} {df} x={x:.6g} {dr}: {got!r} vs {want[dr]!r}")
            for a, b in [("two-sided", "both"), ("right", "greater"), ("left", "less")]:
                pa = float(t.get_p_value(x, a)["p_value"][0])
                pb = float(t.get_p_value(x, b)["p_value"][0])
                if pa != pb:
                    fails.append(f"{name} {df} x={x:.6g} {a} vs {b}")
    _report(fails)


def _tails(p):
    curve = next(t for t in p.figure.data if t.name == "theory curve")
    return curve, [t for t in p.figure.data if getattr(t, "fill", None) == "tozeroy"]


def test_theory_shading_geometry():
    """Shading runs left to right, inside the drawn curve, on it, and its
    probability is the p-value (less what lies past the drawn curve)."""
    fails = []
    for (name, df), q, dr in itertools.product(THEORY, QS, DIRS):
        t = _assume(name, df)
        d = t._dist()
        obs = float(d.ppf(q))
        if not np.isfinite(obs):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = t.visualize() + md.shade_p_value(obs_stat=obs, direction=dr)
        curve, tails = _tails(p)
        cx, cy = np.asarray(curve.x, float), np.asarray(curve.y, float)
        lo, hi = cx.min(), cx.max()
        case = f"{name} {df} q={q:g} {dr}"
        if not lo <= obs <= hi:
            fails.append(f"{case}: curve does not reach the statistic")
        shaded = 0.0
        for tr in tails:
            x, y = np.asarray(tr.x, float), np.asarray(tr.y, float)
            if not np.all(np.diff(x) >= 0):
                fails.append(f"{case}: x runs backward")
            if x.min() < lo - 1e-9 * max(1, abs(lo)) or x.max() > hi + 1e-9 * max(1, abs(hi)):
                fails.append(f"{case}: shade past the drawn curve")
            if not np.allclose(y, np.interp(x, cx, cy), rtol=0, atol=2e-3 * cy.max()):
                fails.append(f"{case}: shade off the drawn curve")
            at_left = x.min() <= lo + 1e-9 * max(1, abs(lo))
            at_right = x.max() >= hi - 1e-9 * max(1, abs(hi))
            is_left = at_left and not (at_right and x.min() > lo)
            shaded += float(d.cdf(x.max())) if is_left else float(d.sf(x.min()))
        pv = float(t.get_p_value(obs, dr)["p_value"][0])
        cut = float(d.cdf(lo)) + float(d.sf(hi))
        if not (pv * (1 - 1e-3) - cut - 1e-12 <= shaded <= pv * (1 + 1e-3) + 1e-12):
            fails.append(f"{case}: shaded {shaded:.6g} vs p-value {pv:.6g}")
        if q in (1e-6, 0.5, 1 - 1e-6):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                g = t.visualize(engine="plotnine") + md.shade_p_value(obs_stat=obs, direction=dr)
            areas = [lay for lay in g.gg.layers if isinstance(lay.geom, plotnine.geoms.geom_area)]
            if sum(len(lay._data) for lay in areas) != sum(len(tr.x) for tr in tails):
                fails.append(f"{case}: plotnine and plotly tails differ")
    _report(fails)


@pytest.mark.parametrize(
    "values",
    [
        np.random.default_rng(1).normal(10, 2, 40),
        np.random.default_rng(2).exponential(2, 40),
        np.random.default_rng(3).integers(0, 3, 25).astype(float),
    ],
    ids=["symmetric", "skewed", "discrete"],
)
def test_simulation_p_values_and_shading(values):
    """Simulation p-values are the counts R uses; shading draws, left to right."""
    data = pl.DataFrame({"y": values})
    null = (
        md.specify(data, response="y")
        .hypothesize(null="point", mu=float(values.mean()))
        .generate(reps=300, type="bootstrap")
        .calculate(stat="mean")
    )
    s = np.asarray(null.stats, float)
    span = float(np.ptp(s)) or 1.0
    fails = []
    for obs in [s.min() - span, *np.quantile(s, [0, 0.01, 0.5, 0.99, 1]), s.max() + span]:
        obs = float(obs)
        left, right = float(np.mean(s <= obs)), float(np.mean(s >= obs))
        want = {"left": left, "right": right, "two-sided": min(1.0, 2 * min(left, right))}
        for dr in DIRS:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                got = float(md.get_p_value(null, obs, dr)["p_value"][0])
                p = null.visualize() + md.shade_p_value(obs_stat=obs, direction=dr)
                null.visualize(engine="plotnine") + md.shade_p_value(obs_stat=obs, direction=dr)
            if not math.isclose(got, want[dr]):
                fails.append(f"obs={obs:.4g} {dr}: {got} vs {want[dr]}")
            for tr in [t for t in p.figure.data if getattr(t, "fill", None) == "tozeroy"]:
                if not np.all(np.diff(np.asarray(tr.x, float)) >= 0):
                    fails.append(f"obs={obs:.4g} {dr}: x runs backward")
    _report(fails)


def test_intervals_follow_r_definitions():
    """Percentile = type-7 quantiles; bias-corrected has width when the estimate
    is inside the statistics and stays finite."""
    fails = []
    for seed in range(3):
        values = np.random.default_rng(seed).normal(0, 1, 40)
        boot = (
            md.specify(pl.DataFrame({"y": values}), response="y")
            .generate(reps=300, type="bootstrap")
            .calculate(stat="mean")
        )
        s = np.asarray(boot.stats, float)
        for level in (0.5, 0.9, 0.95, 0.999):
            ci = md.get_confidence_interval(boot, level=level, type="percentile").row(0)
            want = np.quantile(s, [(1 - level) / 2, (1 + level) / 2])
            if not np.allclose(ci, want) or ci[0] > ci[1]:
                fails.append(f"seed {seed} level {level}: {ci} vs {tuple(want)}")
        for est in np.quantile(s, [0.1, 0.5, 0.9]):
            ci = md.get_confidence_interval(
                boot, level=0.95, type="bias-corrected", point_estimate=float(est)
            ).row(0)
            if not (np.isfinite(ci).all() and ci[0] < ci[1]):
                fails.append(f"seed {seed} bias-corrected at {est:.4g}: {ci}")
    _report(fails)
