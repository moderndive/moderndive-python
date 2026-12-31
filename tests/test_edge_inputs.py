"""Degenerate inputs: a clear error or R's answer, never a silent wrong number."""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl
import pytest

import moderndive as md
from moderndive.infer.intervals import _interval
from moderndive.infer.viz import _common as C


def _null(values=None):
    data = pl.DataFrame({"y": np.arange(20.0) if values is None else values})
    return (
        md.specify(data, response="y")
        .hypothesize(null="point", mu=5.0)
        .generate(reps=50, type="bootstrap")
        .calculate(stat="mean")
    )


@pytest.mark.parametrize("direction", ["left", "right", "two-sided"])
def test_nan_observed_statistic_is_an_error_not_zero(direction):
    # R stops ("missing value where TRUE/FALSE needed"); a count against NaN gave 0.
    with pytest.raises(ValueError, match="observed statistic is `NaN`"):
        md.get_p_value(_null(), float("nan"), direction)


def test_bias_corrected_nan_estimate_gives_nan_not_zero_width():
    stats = np.arange(1.0, 51.0)
    lo, hi = _interval(stats, 0.95, "bias-corrected", float("nan"))
    assert np.isnan(lo) and np.isnan(hi)


@pytest.mark.parametrize("kind", ["percentile", "se", "bias-corrected"])
def test_interval_of_no_estimates_is_nan(kind):
    # R's quantile() of no estimates gives NA for both ends.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lo, hi = _interval(np.array([np.nan, np.nan]), 0.95, kind, 1.0)
    assert np.isnan(lo) and np.isnan(hi)


def test_visualize_omits_nan_statistics_with_r_warning():
    values = np.arange(30.0)
    values[:3] = np.nan
    with pytest.warns(UserWarning, match="3 calculated statistics were `NaN`"):
        out = C.drop_nan_stats(values)
    assert out.size == 27
    one = np.arange(5.0)
    one[0] = np.nan
    with pytest.warns(UserWarning, match="1 calculated statistic was `NaN`"):
        C.drop_nan_stats(one)


def test_visualize_omits_infinite_statistics_with_a_warning():
    values = np.arange(10.0)
    values[[0, 1]] = [np.inf, -np.inf]
    with pytest.warns(UserWarning, match="2 calculated statistics were infinite"):
        out = C.drop_nan_stats(values)
    assert out.size == 8
    values = np.arange(10.0)
    values[0] = np.inf
    with pytest.warns(UserWarning, match="1 calculated statistic was infinite"):
        C.drop_nan_stats(values)


def test_visualize_with_nothing_to_draw_is_a_clear_error():
    with pytest.raises(ValueError, match="nothing to visualize"):
        C.drop_nan_stats(np.array([np.nan, np.nan]))
    with pytest.raises(ValueError, match="nothing to visualize"):
        C.drop_nan_stats(np.array([]))
    with pytest.raises(ValueError, match="infinite; there is nothing"):
        C.drop_nan_stats(np.array([np.inf, -np.inf]))


def test_visualize_draws_with_nan_statistics_in_the_data():
    # specify() drops a NaN in the data (as R does), so a custom statistic makes
    # some replicates NaN.
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0, 4.0]})
    boot = (
        md.specify(data, response="y")
        .generate(reps=30, type="bootstrap", seed=3)
        .calculate(lambda y, x: float("nan") if y[0] == 1.0 else float(np.mean(y)))
    )
    assert np.isnan(boot.stats).any()
    with pytest.warns(UserWarning, match="`NaN`s have been omitted"):
        boot.visualize()


def test_group_of_size_one_is_a_clear_error():
    # R's t.test() stops too ("not enough 'x' observations").
    data = pl.DataFrame({"y": [1.0, 2, 3, 4], "g": ["x", "y", "y", "y"]})
    with pytest.raises(ValueError, match="at least 2 observations"):
        (
            md.specify(data, formula="y ~ g")
            .hypothesize(null="independence")
            .generate(reps=10, type="permute")
            .calculate(stat="diff in means", order=["x", "y"])
        )


def test_design_info_found_under_either_statsmodels_name():
    # statsmodels 0.14: model.data.design_info; 0.15: model.data.model_spec.
    # Without it, regression tables silently kept categorical terms first.
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    from moderndive.modeling import design_info

    ev = md.load_evals().to_pandas()
    fit = smf.ols("score ~ age + gender", data=ev).fit()
    assert design_info(fit) is not None
    table = md.get_regression_table(fit)
    assert table["term"].to_list() == ["intercept", "age", "gender-male"]
    # The array API has no design info at all.
    X = sm.add_constant(ev[["age"]].to_numpy())
    assert design_info(sm.OLS(ev["score"].to_numpy(), X).fit()) is None


def test_unknown_stat_is_named_with_or_without_an_explanatory_variable():
    # It said "requires an explanatory variable" when there was none.
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0], "g": ["a", "b", "a"]})
    for spec in (md.specify(data, response="y"), md.specify(data, formula="y ~ g")):
        with pytest.raises(ValueError, match="^Unknown stat 'foo'. Supported: "):
            spec.calculate("foo")


@pytest.mark.parametrize("level", [0, 1, 1.5])
def test_conf_level_is_checked_with_r_messages(level):
    # R infer's check_conf_level() for t_test() and t_stat(); prop.test()'s own
    # check for prop_test(). t_stat() ignored it before.
    nums = pl.DataFrame({"y": [1.0, 2.0, 4.0]})
    msg = "^The `conf_level` argument must be a number between 0 and 1.$"
    with pytest.raises(ValueError, match=msg):
        md.t_test(nums, response="y", conf_level=level)
    with pytest.raises(ValueError, match=msg):
        md.t_stat(nums, response="y", conf_level=level)
    cats = pl.DataFrame({"y": ["a", "b", "a", "a"]})
    with pytest.raises(ValueError, match="^'conf.level' must be a single number between 0 and 1$"):
        md.prop_test(cats, response="y", success="a", conf_level=level)


def test_point_null_on_p_draws_by_default():
    # R: hypothesize(null = "point", p = 0.5) |> generate(200) draws, so the null
    # distribution centers on 0.5 (R mean 0.4953); it was a bootstrap at 0.8.
    data = pl.DataFrame({"x": ["yes"] * 40 + ["no"] * 10})
    hyp = md.specify(data, response="x", success="yes").hypothesize("point", p=0.5)
    dist = hyp.generate(reps=500, seed=1).calculate("prop")
    assert dist.type == "draw"
    assert abs(dist.stats.mean() - 0.5) < 0.02
    mu_null = md.specify(pl.DataFrame({"y": [1.0, 2.0, 4.0]}), response="y").hypothesize(
        "point", mu=2.0
    )
    assert mu_null.generate(reps=5, seed=1).type == "bootstrap"


def test_default_permutation_shuffles_the_response_as_to_frame_shows():
    # R permutes the response by default; calculate() shuffled the explanatory,
    # so its numbers did not match the replicates that to_frame() shows.
    data = pl.DataFrame({"y": [1.0, 2.0, 3.0, 7.0, 9.0, 4.0], "g": ["a", "a", "a", "b", "b", "b"]})
    gen = md.specify(data, formula="y ~ g").hypothesize("independence").generate(5, seed=2)
    calc = gen.calculate("diff in means", order=("a", "b")).stats
    frame = gen.to_frame()
    by_hand = []
    for r in range(1, 6):
        rep = frame.filter(pl.col("replicate") == r)
        means = rep.group_by("g").agg(pl.col("y").mean()).sort("g")["y"].to_list()
        by_hand.append(means[0] - means[1])
    np.testing.assert_allclose(calc, by_hand, rtol=1e-12)


def test_view_takes_a_pandas_series_or_index():
    import pandas as pd

    from moderndive.view import _as_frame

    frame = _as_frame(pd.Series([1, 2], name="a"))
    assert frame.columns == ["a"] and frame["a"].to_list() == [1, 2]
    assert _as_frame(pd.Index([3, 4], name="b"))["b"].to_list() == [3, 4]
