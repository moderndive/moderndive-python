"""The bootstrap-t (studentized) interval: get_confidence_interval(type="bootstrap-t").

Not in R infer, so there is no R reference: each interval is checked against a
computation by hand from the same resampling plans.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import moderndive as md
from moderndive.infer.core import _se_of


def _skewed(n=15, seed=1):
    return pl.DataFrame({"x": np.random.default_rng(seed).chisquare(1, n)})


def _by_hand(stats, ses, estimate, se, level=0.95):
    t = (np.asarray(stats) - estimate) / np.asarray(ses)
    t = t[np.isfinite(t)]
    q_lo, q_hi = np.quantile(t, [(1 - level) / 2, (1 + level) / 2])
    return estimate - q_hi * se, estimate - q_lo * se


def test_mean_matches_a_hand_computation_from_the_same_plans():
    df = _skewed()
    spec = md.specify(df, response="x")
    gen = spec.generate(reps=800, type="bootstrap", seed=3)
    boot = gen.calculate("mean")
    obs = spec.calculate("mean")
    x = df["x"].to_numpy()
    n = x.size
    means = [x[p].mean() for p in gen.plans]
    ses = [x[p].std(ddof=1) / np.sqrt(n) for p in gen.plans]
    np.testing.assert_allclose(boot.replicate_se, ses, rtol=1e-12)
    for level in (0.8, 0.95):
        ci = md.get_confidence_interval(boot, level=level, type="bootstrap-t", point_estimate=obs)
        lo, hi = _by_hand(means, ses, x.mean(), x.std(ddof=1) / np.sqrt(n), level)
        assert ci["lower_ci"][0] == pytest.approx(lo, rel=1e-12)
        assert ci["upper_ci"][0] == pytest.approx(hi, rel=1e-12)


def test_skewed_data_gives_a_longer_upper_end():
    # Right skew: resamples with a low mean also have a small SE, so the low
    # t quantile is long, and it sets the upper end of the interval.
    df = _skewed(n=12, seed=1)
    spec = md.specify(df, response="x")
    boot = spec.generate(reps=1000, type="bootstrap", seed=7).calculate("mean")
    obs = spec.calculate("mean")
    ci = boot.get_ci(type="bootstrap-t", point_estimate=obs)
    lower, upper = ci["lower_ci"][0], ci["upper_ci"][0]
    est = float(obs)
    assert lower < est < upper
    assert upper - est > 2 * (est - lower)


def test_each_replicate_se_comes_from_its_own_resample():
    # The diagnostic for the pairing: on skewed data a resample's mean and its
    # own SE correlate strongly; drawn from separate resamples they would not.
    spec = md.specify(_skewed(n=30, seed=4), response="x")
    boot = spec.generate(reps=1000, type="bootstrap", seed=5).calculate("mean")
    assert np.corrcoef(boot.stats, boot.replicate_se)[0, 1] > 0.6


@pytest.mark.parametrize("alias", ["bootstrap-t", "bootstrap_t", "studentized"])
def test_aliases_give_the_same_interval(alias):
    spec = md.specify(_skewed(), response="x")
    boot = spec.generate(reps=200, type="bootstrap", seed=1).calculate("mean")
    obs = spec.calculate("mean")
    ref = boot.get_ci(type="bootstrap-t", point_estimate=obs)
    assert boot.get_ci(type=alias, point_estimate=obs).equals(ref)


def _groups_frame():
    rng = np.random.default_rng(2)
    return pl.DataFrame(
        {
            "y": rng.exponential(2, 40),
            "g": ["a"] * 20 + ["b"] * 20,
            "ok": rng.choice(["yes", "no"], 40, p=[0.3, 0.7]),
        }
    )


@pytest.mark.parametrize(
    ("kwargs", "stat", "order"),
    [
        ({"formula": "y ~ g"}, "diff in means", ("a", "b")),
        ({"response": "ok", "success": "yes"}, "prop", None),
        ({"formula": "ok ~ g", "success": "yes"}, "diff in props", ("a", "b")),
    ],
)
def test_other_statistics_match_a_hand_computation(kwargs, stat, order):
    df = _groups_frame()
    spec = md.specify(df, **kwargs)
    gen = spec.generate(reps=400, type="bootstrap", seed=9)
    boot = gen.calculate(stat, order=order)
    obs = spec.calculate(stat, order=order)
    resp = spec._response_values
    expl = spec._explanatory_values
    ses = [
        _se_of(resp[p], None if expl is None else expl[p], stat, spec.success, order)
        for p in gen.plans
    ]
    np.testing.assert_allclose(boot.replicate_se, ses, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ci = boot.get_ci(type="bootstrap-t", point_estimate=obs)
    lo, hi = _by_hand(boot.stats, ses, float(obs), obs.se)
    assert ci["lower_ci"][0] == pytest.approx(lo, rel=1e-12)
    assert ci["upper_ci"][0] == pytest.approx(hi, rel=1e-12)


def test_se_formulas():
    y = np.array([1.0, 2.0, 4.0, 7.0])
    g = np.array(["a", "a", "b", "b"])
    assert _se_of(y, None, "mean", None, None) == pytest.approx(np.std(y, ddof=1) / 2)
    assert np.isnan(_se_of(np.array([3.0]), None, "mean", None, None))
    assert _se_of(np.array(["s", "f", "f", "f"]), None, "prop", "s", None) == pytest.approx(
        np.sqrt(0.25 * 0.75 / 4)
    )
    assert _se_of(y, g, "diff in means", None, ("a", "b")) == pytest.approx(
        np.sqrt(0.5 / 2 + 4.5 / 2)
    )
    assert np.isnan(_se_of(y, np.array(["a", "b", "b", "b"]), "diff in means", None, ("a", "b")))
    ok = np.array(["s", "f", "s", "s"])
    assert _se_of(ok, g, "diff in props", "s", ("a", "b")) == pytest.approx(np.sqrt(0.25 / 2))
    assert np.isnan(_se_of(ok, np.array(["b"] * 4), "diff in props", "s", ("a", "b")))


def test_zero_se_replicates_are_dropped_with_a_warning():
    # Three distinct values in 4 rows: some resamples repeat one value, SE 0.
    df = pl.DataFrame({"x": [1.0, 1.0, 2.0, 9.0]})
    spec = md.specify(df, response="x")
    boot = spec.generate(reps=300, type="bootstrap", seed=2).calculate("mean")
    zero = int((boot.replicate_se == 0).sum())
    assert zero > 0
    with pytest.warns(UserWarning, match=rf"^{zero} replicates had a standard error of 0"):
        ci = boot.get_ci(type="bootstrap-t", point_estimate=spec.calculate("mean"))
    keep = boot.replicate_se > 0
    obs = spec.calculate("mean")
    lo, hi = _by_hand(boot.stats[keep], boot.replicate_se[keep], float(obs), obs.se)
    assert ci["lower_ci"][0] == pytest.approx(lo, rel=1e-12)
    assert ci["upper_ci"][0] == pytest.approx(hi, rel=1e-12)


def test_no_usable_replicate_or_no_observed_spread_gives_nan():
    df = pl.DataFrame({"x": [4.0, 4.0, 4.0]})
    spec = md.specify(df, response="x")
    boot = spec.generate(reps=20, type="bootstrap", seed=1).calculate("mean")
    ci = boot.get_ci(type="bootstrap-t", point_estimate=spec.calculate("mean"))
    assert np.isnan(ci["lower_ci"][0]) and np.isnan(ci["upper_ci"][0])
    # A usable distribution but an observed SE of 0 also gives NaN, NaN.
    other = md.specify(_skewed(), response="x")
    boot2 = other.generate(reps=20, type="bootstrap", seed=1).calculate("mean")
    ci2 = boot2.get_ci(type="bootstrap-t", point_estimate=spec.calculate("mean"))
    assert np.isnan(ci2["lower_ci"][0]) and np.isnan(ci2["upper_ci"][0])


def test_all_replicates_unusable_gives_nan_with_a_warning():
    spec = md.specify(_skewed(), response="x")
    boot = spec.generate(reps=10, type="bootstrap", seed=1).calculate("mean")
    flat = type(boot)(
        data=boot.data, stat=boot.stat, type=boot.type, replicate_se=np.zeros(len(boot))
    )
    with pytest.warns(UserWarning, match="^10 replicates"):
        ci = flat.get_ci(type="bootstrap-t", point_estimate=spec.calculate("mean"))
    assert np.isnan(ci["lower_ci"][0]) and np.isnan(ci["upper_ci"][0])


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_level_must_be_inside_zero_and_one(level):
    spec = md.specify(_skewed(), response="x")
    boot = spec.generate(reps=20, type="bootstrap", seed=1).calculate("mean")
    with pytest.raises(ValueError, match="between 0 and 1"):
        boot.get_ci(level=level, type="bootstrap-t", point_estimate=spec.calculate("mean"))


def test_errors_name_what_is_missing():
    df = _groups_frame()
    spec = md.specify(df, response="y")
    boot = spec.generate(reps=20, type="bootstrap", seed=1).calculate("mean")
    obs = spec.calculate("mean")
    with pytest.raises(ValueError, match="from calculate\\(\\) on the observed data"):
        boot.get_ci(type="bootstrap-t", point_estimate=float(obs))
    with pytest.raises(ValueError, match="from calculate\\(\\) on the observed data"):
        boot.get_ci(type="bootstrap-t")
    with pytest.raises(ValueError, match="must be the observed 'mean', not 'median'"):
        boot.get_ci(type="bootstrap-t", point_estimate=spec.calculate("median"))
    median = spec.generate(reps=20, type="bootstrap", seed=1).calculate("median")
    assert median.replicate_se is None
    with pytest.raises(ValueError, match="needs a bootstrap distribution of a 'mean'"):
        median.get_ci(type="bootstrap-t", point_estimate=spec.calculate("median"))
    perm = (
        md.specify(df, formula="y ~ g")
        .hypothesize(null="independence")
        .generate(reps=20, type="permute", seed=1)
        .calculate("diff in means", order=("a", "b"))
    )
    assert perm.replicate_se is None
    with pytest.raises(ValueError, match="needs a bootstrap distribution"):
        perm.get_ci(
            type="bootstrap-t",
            point_estimate=md.specify(df, formula="y ~ g").calculate(
                "diff in means", order=("a", "b")
            ),
        )
    fit = md.specify(df, formula="y ~ g").generate(reps=10, type="bootstrap", seed=1).fit()
    with pytest.raises(ValueError, match="not fit\\(\\) or assume\\(\\)"):
        fit.get_confidence_interval(type="bootstrap-t")
    with pytest.raises(ValueError, match="'bootstrap-t'"):
        boot.get_ci(type="nope", point_estimate=obs)


def test_other_interval_types_are_unchanged_by_the_new_field():
    spec = md.specify(_skewed(), response="x")
    boot = spec.generate(reps=300, type="bootstrap", seed=4).calculate("mean")
    assert list(boot.data.columns) == ["replicate", "stat"]
    pct = boot.get_ci(type="percentile")
    lo, hi = np.quantile(boot.stats, [0.025, 0.975])
    assert pct["lower_ci"][0] == pytest.approx(lo) and pct["upper_ci"][0] == pytest.approx(hi)


def test_point_estimate_of_another_statistic_is_refused_even_with_an_se():
    from moderndive.infer.core import ObservedStatistic

    spec = md.specify(_skewed(), response="x")
    boot = spec.generate(reps=20, type="bootstrap", seed=1).calculate("mean")
    other = ObservedStatistic(value=0.5, stat="prop", se=0.1)
    with pytest.raises(ValueError, match="must be the observed 'mean', not 'prop'"):
        boot.get_ci(type="bootstrap-t", point_estimate=other)


def test_zero_se_replicates_give_only_the_package_warning():
    # No stray NumPy RuntimeWarning from dividing by an SE of 0.
    df = pl.DataFrame({"x": [1.0, 1.0, 2.0, 9.0]})
    spec = md.specify(df, response="x")
    boot = spec.generate(reps=300, type="bootstrap", seed=2).calculate("mean")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        boot.get_ci(type="bootstrap-t", point_estimate=spec.calculate("mean"))
    assert [w.category for w in caught] == [UserWarning]


def test_se_of_a_mean_needs_only_two_values():
    assert _se_of(np.array([1.0, 3.0]), None, "mean", None, None) == pytest.approx(1.0)
    y = np.array([1.0, 3.0, 2.0, 6.0])
    g = np.array(["a", "a", "b", "b"])
    assert _se_of(y, g, "diff in means", None, ("a", "b")) == pytest.approx(np.sqrt(1.0 + 4.0))
