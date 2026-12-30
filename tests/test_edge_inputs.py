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
    data = pl.DataFrame({"y": [1.0, float("nan"), 3.0, 4.0]})
    boot = md.specify(data, response="y").generate(reps=30, type="bootstrap").calculate(stat="mean")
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
