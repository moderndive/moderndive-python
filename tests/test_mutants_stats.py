"""Rules pinned after a mutation-testing (mutmut) run on infer's statistics,
intervals, p-values, and resampling: each test fails on at least one mutant
that the rest of the suite let through."""

from __future__ import annotations

import re
import warnings

import numpy as np
import polars as pl
import pytest
from scipy import stats as sps

import moderndive as md
from moderndive.infer.intervals import get_fit_confidence_interval
from moderndive.infer.statistics import compute_statistic


def _boot_means(reps=200):
    data = pl.DataFrame({"y": np.arange(30.0) ** 1.5})
    return (
        md.specify(data, response="y")
        .generate(reps=reps, type="bootstrap", seed=1)
        .calculate(stat="mean")
    )


def _fits():
    rng = np.random.default_rng(3)
    x = rng.normal(size=40)
    data = pl.DataFrame({"x": x, "y": 2.0 * x + rng.normal(size=40)})
    spec = md.specify(data, formula="y ~ x")
    return spec.fit(), spec.generate(reps=100, type="bootstrap", seed=4).fit()


# --- statistics -----------------------------------------------------------


def test_diff_in_medians_uses_medians_not_means():
    # Groups whose medians and means differ: a: median 2, mean 11/3; b: median 5, mean 12.
    y = np.array([1.0, 2.0, 8.0, 4.0, 5.0, 27.0])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    assert compute_statistic(y, g, "diff in medians", order=("a", "b")) == pytest.approx(-3.0)


def test_one_proportion_z_matches_the_formula():
    # z = (phat - p0) / sqrt(p0 (1 - p0) / n); R's prop.test(7, 20, p = 0.3,
    # correct = FALSE) X-squared is z^2 = 0.2380952.
    data = pl.DataFrame({"x": ["s"] * 7 + ["f"] * 13})
    z = float(md.specify(data, response="x", success="s").calculate("z", p=0.3))
    assert z == pytest.approx(0.05 / np.sqrt(0.3 * 0.7 / 20))
    assert z**2 == pytest.approx(0.2380952, abs=1e-7)


def test_correlation_value():
    data = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 1.0, 4.0, 3.0]})
    r = float(md.specify(data, response="y", explanatory="x").calculate("correlation"))
    assert r == pytest.approx(0.6)


def test_slope_stays_accurate_far_from_zero():
    # Centering both x and y keeps the slope accurate when x sits near 1e9;
    # the reference fits the same points moved (exactly) next to zero.
    x = 1e9 + np.arange(10.0)
    y = 2e9 + 2.0 * np.arange(10.0) + np.sin(np.arange(10.0))
    reference = np.polyfit(x - 1e9, y - 2e9, 1)[0]
    assert compute_statistic(y, x, "slope") == pytest.approx(reference, rel=1e-10)


def test_anova_f_with_three_groups_matches_scipy():
    y = np.array([1.0, 2.0, 4.0, 3.0, 5.0, 9.0, 8.0, 7.0, 12.0])
    g = np.array(["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    data = pl.DataFrame({"y": y, "g": g})
    f = float(md.specify(data, formula="y ~ g").calculate("F"))
    assert f == pytest.approx(sps.f_oneway(y[:3], y[3:6], y[6:]).statistic)


def test_chisq_independence_three_by_three_with_small_cells_matches_scipy():
    # Three levels on each side (a row or column swap no longer hides a wrong
    # table) and some expected counts below 1.
    resp = np.array(list("aaaaaabbbc") + list("aabbbbbccc") + list("ac"))
    expl = np.array(["x"] * 10 + ["y"] * 10 + ["z"] * 2)
    data = pl.DataFrame({"r": resp, "e": expl})
    chisq = float(md.specify(data, response="r", explanatory="e").calculate("Chisq"))
    table = np.array([[np.sum((resp == r) & (expl == c)) for c in "xyz"] for r in "abc"])
    expected = sps.chi2_contingency(table, correction=False)
    assert expected.expected_freq.min() < 1
    assert chisq == pytest.approx(expected.statistic)


def test_chisq_gof_keeps_small_expected_counts_and_skips_zero_ones():
    # Expected 3.6 and 0.4: the 0.4 cell counts. A level with p = 0 adds nothing
    # (and must not divide by zero).
    data = pl.DataFrame({"x": ["a", "a", "a", "b"]})
    spec = md.specify(data, response="x")
    small = float(spec.calculate("Chisq", p={"a": 0.9, "b": 0.1}))
    assert small == pytest.approx(sps.chisquare([3, 1], f_exp=[3.6, 0.4]).statistic)
    zero = float(spec.calculate("Chisq", p={"a": 0.5, "b": 0.5, "c": 0.0}))
    assert zero == pytest.approx(1.0)


def test_custom_statistic_receives_the_explanatory_variable():
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "g": ["a", "a", "a", "b"]})
    value = md.specify(data, response="y", explanatory="g").calculate(
        lambda r, e: float(np.sum(e == "a"))
    )
    assert float(value) == 3.0


def test_proportion_of_an_empty_group_is_nan_without_a_warning():
    # A bootstrap replicate can lose a whole group: its proportion is NaN, quietly.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        value = compute_statistic(
            np.array(["s", "f"], dtype=object),
            np.array(["a", "a"], dtype=object),
            "diff in props",
            success="s",
            order=("a", "b"),
        )
    assert np.isnan(value)


def test_statistic_error_messages():
    y = pl.DataFrame({"y": [1.0, 2.0, 3.0]})
    with pytest.raises(
        ValueError, match=re.escape("stat 't' (one sample) requires hypothesize(mu=...)")
    ):
        md.specify(y, response="y").calculate("t")
    with pytest.raises(
        ValueError, match=re.escape("stat 'z' on a mean requires hypothesize(mu=..., sigma=...)")
    ):
        md.specify(y, response="y").calculate("z", sigma=2.0)
    s = pl.DataFrame({"x": ["s", "f", "s"]})
    with pytest.raises(
        ValueError, match=re.escape("stat 'z' (one proportion) requires hypothesize(p=...)")
    ):
        md.specify(s, response="x", success="s").calculate("z")
    with pytest.raises(ValueError, match="stat 'diff in means' requires an explanatory variable"):
        md.specify(y, response="y").calculate("diff in means")
    with pytest.raises(ValueError, match=re.escape("requires `order=(group1, group2)`")):
        compute_statistic(np.array([1.0, 2.0]), np.array(["a", "b"]), "diff in means")
    with pytest.raises(ValueError, match="Unknown stat 'foo'. Supported: Chisq, F, correlation"):
        compute_statistic(np.array([1.0, 2.0]), np.array(["a", "b"]), "foo")


# --- resampling -------------------------------------------------------------


def test_median_point_null_shifts_by_the_median():
    # Shifted data: [1, 2, 3, 10, 100] - 3 + 5. With n odd, every bootstrap
    # median is one of those values.
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0, 10.0, 100.0]})
    null = (
        md.specify(data, response="y")
        .hypothesize(null="point", med=5.0)
        .generate(reps=100, type="bootstrap", seed=2)
        .calculate(stat="median")
    )
    assert set(null.stats.tolist()) <= {3.0, 4.0, 5.0, 12.0, 102.0}


# --- intervals --------------------------------------------------------------


def test_level_must_be_strictly_between_0_and_1():
    msg = re.escape("The value of `level` must be between 0 and 1, non-inclusive.")
    for level in (0.0, 1.0):
        with pytest.raises(ValueError, match=msg):
            md.get_confidence_interval(_boot_means(), level=level)


def test_interval_type_and_point_estimate_errors():
    with pytest.raises(ValueError, match="type must be 'percentile', 'se', 'bias-corrected'"):
        md.get_confidence_interval(_boot_means(), type="normal")
    with pytest.raises(ValueError, match=re.escape("type='se' requires `point_estimate`")):
        md.get_confidence_interval(_boot_means(), type="se")


def test_default_interval_type_is_percentile():
    boot = _boot_means()
    lo, hi = np.quantile(boot.stats, [0.025, 0.975])
    ci = md.get_confidence_interval(boot)
    assert ci["lower_ci"][0] == pytest.approx(lo) and ci["upper_ci"][0] == pytest.approx(hi)


def test_theory_interval_passes_type_through():
    # R: theory-based intervals only allow type = "se"; asking for another is an error.
    data = pl.DataFrame({"y": np.arange(20.0)})
    spec = md.specify(data, response="y")
    obs = spec.calculate("mean")
    with pytest.raises(ValueError, match="only `type` option for theory-based"):
        md.get_confidence_interval(spec.assume("t"), type="percentile", point_estimate=obs)


def test_fit_interval_passes_level_type_and_point_estimate_through():
    observed, boot = _fits()
    ci = md.get_confidence_interval(boot, level=0.9, type="se", point_estimate=observed)
    z = sps.norm.ppf(0.95)
    for row in ci.iter_rows(named=True):
        draws = boot.data.filter(pl.col("term") == row["term"])["estimate"].to_numpy()
        est = observed.data.filter(pl.col("term") == row["term"])["estimate"][0]
        se = np.std(draws, ddof=1)
        assert row["lower_ci"] == pytest.approx(est - z * se)
        assert row["upper_ci"] == pytest.approx(est + z * se)


def test_fit_interval_default_level_is_95():
    _, boot = _fits()
    assert get_fit_confidence_interval(boot).equals(get_fit_confidence_interval(boot, level=0.95))


# --- p-values ---------------------------------------------------------------


def test_ordinary_p_value_gives_no_zero_warning():
    boot = _boot_means()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = md.get_p_value(boot, float(np.quantile(boot.stats, 0.3)), "left")["p_value"][0]
    assert 0.2 < p < 0.4


def test_bad_direction_message_lists_r_aliases():
    # R infer's message, word for word.
    msg = (
        "The provided value for `direction` is not appropriate. Possible values are "
        '"less", "greater", "two-sided", "left", "right", "both", "two_sided", '
        '"two sided", or "two.sided".'
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        md.get_p_value(_boot_means(), 10.0, "up")


def test_fit_p_value_with_other_terms_gives_r_message():
    # R infer's message when the null fits and the observed fit use other terms.
    rng = np.random.default_rng(5)
    data = pl.DataFrame(
        {"x": rng.normal(size=30), "w": rng.normal(size=30), "y": rng.normal(size=30)}
    )
    observed = md.specify(data, formula="y ~ x + w").fit()
    null = (
        md.specify(data, formula="y ~ x")
        .hypothesize(null="independence")
        .generate(reps=20, type="permute", seed=6)
        .fit()
    )
    msg = (
        "The explanatory variables used to generate the distribution of null fits are "
        "not the same used to fit the observed data."
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        null.get_p_value(observed, "two-sided")
