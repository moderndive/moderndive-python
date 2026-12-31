"""Pins found by mutation testing: the theory-based tests, assume(), and theory.py.

Each test names the rule it pins. R numbers come from R 4.x ``t.test()``,
``prop.test()``, and ``chisq.test()`` on the same data.
"""

from __future__ import annotations

import re
import warnings

import polars as pl
import pytest

import moderndive as md
from moderndive import theory
from moderndive._messaging import ModernDiveMessage
from moderndive.infer.core import ObservedStatistic

A = [1.0, 2.0, 3.0, 4.0, 9.0]
B = [2.0, 8.0, 9.0, 15.0, 20.0, 30.0, 31.0]
TWO = pl.DataFrame({"y": A + B, "g": ["a"] * len(A) + ["b"] * len(B)})
SMALL_WARN = "Chi-squared approximation may be incorrect"


def _counts(spec: dict[str, tuple[int, int]]) -> pl.DataFrame:
    """A frame with `yes`/`no` counts per group: {group: (yes, no)}."""
    r, g = [], []
    for grp, (yes, no) in spec.items():
        r += ["yes"] * yes + ["no"] * no
        g += [grp] * (yes + no)
    return pl.DataFrame({"r": r, "g": g})


# --- wrappers: input handling -------------------------------------------------


def test_wrappers_accept_pandas_and_response_explanatory_kwargs():
    # A pandas frame is converted; explanatory= (not only formula=) selects the
    # two-sample / independence form. R: t.test(A, B) Welch t = -2.845608.
    for data in (TWO, TWO.to_pandas()):
        out = md.t_test(data, response="y", explanatory="g", order=("a", "b"))
        assert out["statistic"][0] == pytest.approx(-2.8456082243807, abs=1e-9)
        assert out["t_df"][0] == pytest.approx(7.2529189681446, abs=1e-9)
        assert out["p_value"][0] == pytest.approx(0.0239314263586, abs=1e-10)
    df = _counts({"a": (60, 40), "b": (30, 50)})
    for data in (df, df.to_pandas()):
        out = md.prop_test(
            data, response="r", explanatory="g", success="yes", order=("a", "b"), correct=False
        )
        assert out["statistic"][0] == pytest.approx(9.0, abs=1e-9)
        out = md.chisq_test(data, response="r", explanatory="g", correct=False)
        assert out["statistic"][0] == pytest.approx(9.0, abs=1e-9)


# --- t_test ---------------------------------------------------------------------


@pytest.mark.parametrize("level", [0.0, 1.0, 1.5])
def test_t_test_conf_level_must_be_strictly_between_0_and_1(level):
    # R infer 1.1.0 stops too ("The `conf_level` argument must be a number between
    # 0 and 1."); the wording here differs, so only the gist is pinned.
    with pytest.raises(ValueError, match=r"`conf_level` .*between 0 and 1"):
        md.t_test(TWO, response="y", conf_level=level)


def test_t_test_two_observations_is_enough():
    # R: t.test(c(2, 5)) works: t = 2.333333, df = 1, p = 0.2577621.
    out = md.t_test(pl.DataFrame({"y": [2.0, 5.0]}), response="y")
    assert out["statistic"][0] == pytest.approx(2.333333333333, abs=1e-9)
    assert out["t_df"][0] == 1.0
    assert out["p_value"][0] == pytest.approx(0.257762116818, abs=1e-9)
    assert out["lower_ci"][0] == pytest.approx(-15.559307104262, abs=1e-8)


@pytest.mark.parametrize(("order", "which"), [(("a", "b"), "x"), (("b", "a"), "y")])
def test_t_test_group_of_one_gives_rs_error(order, which):
    # R's t.test(): "not enough 'x' observations" (or 'y').
    df = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0], "g": ["a", "b", "b", "b"]})
    with pytest.raises(ValueError, match=rf"^not enough '{which}' observations$"):
        md.t_test(df, formula="y ~ g", order=order)


# --- _warn_small_expected ------------------------------------------------------


def test_expected_count_of_exactly_5_does_not_warn():
    # R warns only when an expected count is below 5 (E < 5, not E <= 5 or E < 6).
    df = pl.DataFrame({"r": ["a"] * 5 + ["b"] * 5})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = md.chisq_test(df, response="r", p={"a": 0.5, "b": 0.5})
    assert out["statistic"][0] == 0.0


# --- chisq_test -----------------------------------------------------------------


def test_chisq_goodness_of_fit_unseen_level_counts_zero_and_warns():
    # R: chisq.test(c(10, 6, 0), p = c(.5, .3, .2)) -> X-squared = 4, p = 0.1353353,
    # with the small-expected warning (expected 8, 4.8, 3.2).
    df = pl.DataFrame({"r": ["a"] * 10 + ["b"] * 6})
    with pytest.warns(UserWarning, match=SMALL_WARN):
        out = md.chisq_test(df, response="r", p={"a": 0.5, "b": 0.3, "c": 0.2})
    assert out["statistic"][0] == pytest.approx(4.0, abs=1e-12)
    assert out["chisq_df"][0] == 2.0
    assert out["p_value"][0] == pytest.approx(0.135335283237, abs=1e-10)


def test_chisq_independence_matches_r_and_warns():
    # R: chisq.test(matrix(c(12, 5, 9, 4, 15, 7), nrow = 2)) -> 0.02606952 on 2 df,
    # with the warning (smallest expected count is 4).
    rows = []
    for c, (nx, ny) in zip("pqr", [(12, 5), (9, 4), (15, 7)], strict=True):
        rows += [("x", c)] * nx + [("y", c)] * ny
    df = pl.DataFrame({"r": [r for r, _ in rows], "c": [c for _, c in rows]})
    with pytest.warns(UserWarning, match=SMALL_WARN):
        out = md.chisq_test(df, response="r", explanatory="c")
    assert out["statistic"][0] == pytest.approx(0.0260695187166, abs=1e-10)
    assert out["chisq_df"][0] == 2.0
    assert out["p_value"][0] == pytest.approx(0.9870498252055, abs=1e-10)
    # Three response levels, so a swapped-row table is not the same table.
    # R: chisq.test(matrix(c(10, 5, 8, 4, 9, 12), nrow = 3)) -> 4.438658 on 2 df.
    rows = []
    for c, counts in zip("pq", [(10, 5, 8), (4, 9, 12)], strict=True):
        for r, k in zip("xyz", counts, strict=True):
            rows += [(r, c)] * k
    df3 = pl.DataFrame({"r": [r for r, _ in rows], "c": [c for _, c in rows]})
    out3 = md.chisq_test(df3, formula="r ~ c")
    assert out3["statistic"][0] == pytest.approx(4.438658385093, abs=1e-9)
    assert out3["p_value"][0] == pytest.approx(0.108681989066, abs=1e-10)


# --- prop_test ------------------------------------------------------------------


def test_prop_test_three_level_response_is_an_error():
    # R infer: a response with more than 2 levels is not allowed.
    df = pl.DataFrame({"r": ["a", "b", "c", "a"]})
    with pytest.raises(
        ValueError,
        match=r"^This test is not defined for response variables with more than 2 levels\.$",
    ):
        md.prop_test(df, response="r")


def test_prop_test_three_groups_is_a_k_sample_chisq_and_warns_when_small():
    # R: prop.test(c(10, 20, 15), c(30, 30, 30)) -> X-squared = 6.666667, df = 2.
    df = _counts({"a": (10, 20), "b": (20, 10), "c": (15, 15)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = md.prop_test(df, formula="r ~ g", success="yes")
    assert out["statistic"][0] == pytest.approx(6.6666666666667, abs=1e-9)
    assert out["chisq_df"][0] == 2.0
    assert out["p_value"][0] == pytest.approx(0.0356739933473, abs=1e-10)
    small = _counts({"a": (1, 5), "b": (2, 4), "c": (3, 3)})
    with pytest.warns(UserWarning, match=SMALL_WARN):
        md.prop_test(small, formula="r ~ g", success="yes")


def test_prop_test_one_sample_warns_on_small_failure_expectation():
    # Expected counts are n*p and n*(1-p): n = 20, p = 0.8 gives 16 and 4 (< 5).
    df = pl.DataFrame({"r": ["yes"] * 15 + ["no"] * 5})
    with pytest.warns(UserWarning, match=SMALL_WARN):
        md.prop_test(df, response="r", success="yes", p=0.8)


@pytest.mark.parametrize(
    "groups",
    [
        {"a": (4, 16), "b": (20, 80)},  # only na * ppool < 5
        {"a": (16, 4), "b": (80, 20)},  # only na * (1 - ppool) < 5
        {"a": (20, 80), "b": (4, 16)},  # only nb * ppool < 5
        {"a": (80, 20), "b": (16, 4)},  # only nb * (1 - ppool) < 5
    ],
)
def test_prop_test_two_sample_warns_on_each_small_expected_cell(groups):
    # R warns if any of the four pooled expected counts is below 5.
    with pytest.warns(UserWarning, match=SMALL_WARN):
        md.prop_test(_counts(groups), formula="r ~ g", success="yes", order=("a", "b"))


# --- assume() -------------------------------------------------------------------


def _spec_two():
    return md.specify(TWO, formula="y ~ g")


def test_assume_spec_with_distribution_keyword_and_keeps_spec():
    # assume(spec, distribution="t") uses the data: df = n - 1 = 4; .spec is kept.
    spec = md.specify(pl.DataFrame({"y": A}), response="y")
    dist = md.assume(spec, distribution="t")
    assert dist.df == 4.0
    assert dist.spec is spec
    assert md.assume(spec, "t").spec is spec


def test_assume_argument_errors():
    with pytest.raises(
        TypeError, match=r"^assume\(\) takes a specification and/or a distribution name$"
    ):
        md.assume()
    with pytest.raises(TypeError, match=r"^assume\(\) needs a `distribution`$"):
        md.assume(_spec_two())


@pytest.mark.parametrize(
    ("data", "kwargs", "dist", "msg"),
    [
        (
            pl.DataFrame({"r": ["u", "v", "u"]}),
            {"response": "r"},
            "t",
            "a categorical (2 level) response variable (r) and no explanatory variable.",
        ),
        (
            pl.DataFrame({"r": ["u", "v", "w"]}),
            {"response": "r"},
            "z",
            "a categorical (>2 level) response variable (r) and no explanatory variable.",
        ),
        (
            pl.DataFrame({"y": [1.0, 2, 3], "g": ["u", "v", "w"]}),
            {"formula": "y ~ g"},
            "t",
            "a numeric response variable (y) and a categorical (>2 level) explanatory "
            "variable (g).",
        ),
        (
            pl.DataFrame({"y": [1.0, 2, 3], "a": ["u", "v", "u"], "b": ["p", "q", "q"]}),
            {"formula": "y ~ a + b"},
            "t",
            "a numeric response variable (y) and no explanatory variable.",
        ),
    ],
)
def test_assume_not_well_defined_message(data, kwargs, dist, msg):
    # R infer: 'The supplied distribution "t" is not well-defined for a ... response
    # variable (y) and ...'.
    spec = md.specify(data, **kwargs)
    full = f'The supplied distribution "{dist}" is not well-defined for {msg}'
    with pytest.raises(ValueError, match=f"^{re.escape(full)}$"):
        md.assume(spec, dist)


def test_assume_f_with_a_df_tuple_is_accepted_silently():
    # F takes (k - 1, n - k); a tuple df is checked element by element.
    df = pl.DataFrame({"y": [1.0, 2, 3, 4, 5, 6], "g": ["a", "a", "b", "b", "c", "c"]})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dist = md.assume(md.specify(df, formula="y ~ g"), "F", df=(2, 3))
    assert dist.df == (2, 3)


def test_assume_one_sample_t_accepts_n_minus_1_silently():
    # acceptable_dfs for one-sample t is [n - 1].
    spec = md.specify(pl.DataFrame({"y": A}), response="y")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert md.assume(spec, "t", df=4).df == 4


def _two_with_null():
    # Group a: 5 values; group b: 7 values plus one row with a missing response.
    df = pl.DataFrame({"y": [*A, *B, None], "g": ["a"] * 5 + ["b"] * 8})
    with pytest.warns(UserWarning, match="^Removed 1 rows containing missing values"):
        return md.specify(df, formula="y ~ g")


@pytest.mark.parametrize("df", [7, 10, 4])
def test_assume_two_sample_t_acceptable_dfs_are_silent(df):
    # R infer accepts round(Welch df) = 7, n - 2 = 10 (rows with a missing response
    # dropped), and min(group n) - 1 = 4.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        md.assume(_two_with_null(), "t", df=df)


@pytest.mark.parametrize("df", [14, 11, 9, 6, 3])
def test_assume_two_sample_t_other_dfs_get_rs_message(df):
    full = (
        "The supplied `df` argument does not match its expected value.\n"
        "  → If this is unexpected, check your calculation for `df` "
        "or supply df=None to assume()."
    )
    with pytest.warns(ModernDiveMessage) as rec:
        md.assume(_two_with_null(), "t", df=df)
    assert [str(w.message) for w in rec] == [full]


def test_assume_two_sample_t_groups_of_two_are_enough():
    # R: t.test(c(1, 3), c(2, 5, 9))$parameter = 2.764206.
    df = pl.DataFrame({"y": [1.0, 3, 2, 5, 9], "g": ["a", "a", "b", "b", "b"]})
    dist = md.assume(md.specify(df, formula="y ~ g"), "t")
    assert dist.df == pytest.approx(2.76420640105, abs=1e-9)


# --- TheoreticalDistribution intervals and aliases --------------------------------


def _mean_obs():
    spec = md.specify(pl.DataFrame({"y": A}), response="y")
    return md.assume(spec, "t"), spec.calculate(stat="mean")


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_theory_ci_level_must_be_strictly_between_0_and_1(level):
    dist, obs = _mean_obs()
    with pytest.raises(
        ValueError, match=r"^The value of `level` must be between 0 and 1, non-inclusive\.$"
    ):
        dist.get_confidence_interval(level, point_estimate=obs)


def test_theory_ci_get_ci_alias_and_point_estimate_errors():
    dist, obs = _mean_obs()
    assert dist.get_ci(0.9, point_estimate=obs).equals(
        dist.get_confidence_interval(0.9, point_estimate=obs)
    )
    with pytest.raises(
        ValueError,
        match=r"^For theoretical confidence intervals, the `point_estimate` argument must be "
        r"the output of `calculate\(\)` or `observe\(\)`\.$",
    ):
        dist.get_confidence_interval(point_estimate=3.8)
    allowed = (
        r'^The only allowable statistics for theoretical confidence intervals are "mean", '
        r'"prop", "diff in means", and "diff in props"\.$'
    )
    # A mean with no standard error, and a disallowed statistic that has one.
    for pe in (ObservedStatistic(3.8, "mean"), ObservedStatistic(3.8, "median", se=1.0)):
        with pytest.raises(ValueError, match=allowed):
            dist.get_confidence_interval(point_estimate=pe)


def test_theory_visualise_alias_passes_the_engine():
    dist = md.assume("t", df=5)
    assert dist.visualise(engine="plotnine").engine == "plotnine"


# --- theory.py ------------------------------------------------------------------


def test_theory_t_test_one_sample_defaults_and_alternative():
    # R: t.test(x) -> t = 7.740471 (mu = 0); t.test(x, alternative = "greater")
    # p = 0.000287574; df = n - 1 = 5.
    x = [3.1, 4.7, 5.2, 6.8, 7.4, 8.0]
    out = theory.t_test_one_sample(x)
    assert out["statistic"][0] == pytest.approx(7.74047114955, abs=1e-9)
    assert out["df"][0] == 5.0
    out = theory.t_test_one_sample(x, alternative="greater")
    assert out["p_value"][0] == pytest.approx(0.00028757398188, abs=1e-12)


def test_theory_t_confidence_interval_default_level_is_95():
    # R: t.test(x)$conf.int = (3.918368, 7.814965).
    out = theory.t_confidence_interval([3.1, 4.7, 5.2, 6.8, 7.4, 8.0])
    assert out["lower_ci"][0] == pytest.approx(3.91836836832, abs=1e-9)
    assert out["upper_ci"][0] == pytest.approx(7.81496496501, abs=1e-9)


def test_theory_t_test_two_sample_is_welch_by_default():
    # R: t.test(A, B) -> Welch t = -2.845608; alternative = "less" p = 0.01196571.
    out = theory.t_test_two_sample(A, B)
    assert out["statistic"][0] == pytest.approx(-2.8456082243807, abs=1e-9)
    assert out["p_value"][0] == pytest.approx(0.0239314263586, abs=1e-10)
    out = theory.t_test_two_sample(pl.Series(A), pl.Series(B), alternative="less")
    assert out["p_value"][0] == pytest.approx(0.0119657131793, abs=1e-10)


@pytest.mark.parametrize(
    ("alternative", "p"),
    [
        ("two-sided", 0.00269979606326019),
        ("greater", 0.00134989803163009),
        ("less", 0.99865010196837),
    ],
)
def test_theory_prop_test_two_sample_matches_r(alternative, p):
    # R: prop.test(c(60, 30), c(100, 80), correct = FALSE) -> X-squared = 9, so z = 3.
    out = theory.prop_test_two_sample((60, 30), (100, 80), alternative=alternative)
    assert out["estimate"][0] == pytest.approx(0.6 - 0.375)
    assert out["statistic"][0] == pytest.approx(3.0, abs=1e-12)
    assert out["p_value"][0] == pytest.approx(p, abs=1e-12)
