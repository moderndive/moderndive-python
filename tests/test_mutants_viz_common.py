"""Rules of the engine-independent plot data that mutation testing found unpinned.

Expected values follow R: ``infer``'s ``title_layer()`` and ``hist_area()``,
ggplot2's ``stat_bin()`` and ``resolution()``, and ``scales::zero_range()``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import moderndive as md
from moderndive.infer.core import Distribution, FitResult
from moderndive.infer.viz import _common as C

FIX = Path(__file__).parent / "fixtures" / "viz"
EPS = float(np.finfo(float).eps)


def _dist(values, stat="mean", null="point", dist_type="bootstrap", theory=None):
    data = pl.DataFrame({"replicate": range(1, len(values) + 1), "stat": values})
    return Distribution(data=data, stat=stat, null=null, type=dist_type, theory=theory)


def _bars(values, bins=15, method="simulation"):
    values = np.asarray(values, dtype=float)
    return C.compute_bars(values, bins, method)


# --- histogram bins ----------------------------------------------------------------
@pytest.mark.parametrize(
    ("lo", "hi", "want"),
    [
        (1e6, 1e6 + 1e-8, True),  # relative difference, not absolute
        (1e-10, 2e-10, False),
        (0.3, 0.1 + 0.2, True),
        (-1.0, 1.0, False),
        (1.0, 1.0 + 1000 * EPS, False),  # R: strictly below 1000 * eps
    ],
)
def test_zero_range_is_scales_zero_range(lo, hi, want):
    assert bool(C._zero_range(lo, hi)) is want


def test_bins_of_tiny_statistics_match_r():
    bars = _bars(np.linspace(1e-10, 2e-10, 20), bins=5)
    np.testing.assert_allclose(bars.xmin, [8.75e-11, 1.125e-10, 1.375e-10, 1.625e-10, 1.875e-10])
    assert bars.count.tolist() == [3, 5, 4, 5, 3]


def test_one_bin_spans_the_range_and_keeps_the_minimum():
    bars = _bars(range(5, 25), bins=1)
    assert (bars.xmin.tolist(), bars.xmax.tolist(), bars.count.tolist()) == ([5], [24], [20])


def test_bins_are_closed_on_the_right_within_rounding_fuzz():
    breaks = np.array([0.0, 1.0, 2.0, 3.0])
    # the first bin takes its own lower edge (fuzzed), later edges go left
    values = np.array([-1e-8, 0.0, 1.0, 2.0])
    assert C._bin_counts(values, breaks).tolist() == [3, 1, 0]
    # the fuzz is relative to the bin width, so it stays small for narrow bins
    assert C._bin_counts(np.array([0.001001]), breaks / 1000).tolist() == [0, 1, 0]


def test_bar_chart_below_ten_distinct_values_only():
    nine = _bars(np.repeat(np.arange(9), 2))
    assert not nine.outlined and len(nine.count) == 9
    np.testing.assert_allclose(nine.density, np.full(9, 1 / 9))
    assert _bars(np.repeat(np.arange(10), 2)).outlined


def test_two_distinct_values_get_bars_scaled_to_their_gap():
    bars = _bars([0.0, 0.25, 0.25])
    np.testing.assert_allclose(bars.xmax - bars.xmin, [0.225, 0.225])


def test_resolution_of_values_closer_than_rounding_is_one():
    assert C._resolution(np.array([1e-10, 2e-10])) == 1.0  # ggplot2::resolution()


# --- visualize() data --------------------------------------------------------------
def test_simulation_plot_of_a_theory_statistic_has_no_curve():
    viz = C.distribution_viz(
        _dist(np.linspace(-2, 2, 50), "t", theory=("t", 20.0, None)), 15, "simulation"
    )
    assert viz.panels[0].curve is None


@pytest.mark.parametrize("dist_type", ["permute", "draw", "simulate"])
def test_title_without_null_or_bootstrap_is_just_distribution(dist_type):
    viz = C.distribution_viz(
        _dist(np.arange(20.0), null=None, dist_type=dist_type), 15, "simulation"
    )
    assert viz.title == "Simulation-Based Distribution"


def test_r_titles_labels_and_drawing_defaults():
    boot = _dist(np.arange(20.0), null=None)
    viz = C.distribution_viz(boot, 15, "simulation")
    assert viz.title == "Simulation-Based Bootstrap Distribution"
    assert (viz.panels[0].xlab, viz.panels[0].ylab) == ("stat", "count")
    theo = C.theoretical_viz(md.assume("t", df=10))
    assert theo.title == "Theoretical t Null Distribution"
    assert (theo.panels[0].xlab, theo.panels[0].ylab) == ("t stat", "density")
    assert (C.PVAL_COLOR, C.PVAL_FILL) == ("#EE0000", "#FFC0CB")  # red2, pink
    assert (C.CI_COLOR, C.CI_FILL) == ("#66CDAA", "#40E0D0")  # mediumaquamarine, turquoise
    assert (C.HIST_FILL, C.HIST_LINE, C.DENS_COLOR) == ("#595959", "white", "black")
    assert (C.SHADE_ALPHA, C.SEGMENT_MM, C.THIN_MM) == (0.6, 2.0, 0.5)


@pytest.mark.parametrize(
    ("argument", "resolve"), [("engine", C.resolve_engine), ("method", C.resolve_method)]
)
def test_unknown_engine_and_method_name_the_choices(argument, resolve):
    with pytest.raises(ValueError, match=rf"{argument} must be one of .*got 'bokeh'"):
        resolve("bokeh")


# --- fit plots ---------------------------------------------------------------------
def test_fit_panels_keep_count_labels_and_shade_at_count_height_like_r():
    ref = json.loads((FIX / "r_viz_reference.json").read_text())
    fit = FitResult(data=pl.read_csv(FIX / "fit_null.csv"), null="independence", type="permute")
    viz = C.fit_viz(fit, 15)
    for panel, rp in zip(viz.panels, ref["fit_two_sided"]["panels"], strict=True):
        assert (panel.xlab, panel.ylab, panel.method) == (rp["x"], rp["y"], "simulation")
        area = next(layer for layer in rp["layers"] if layer["geom"] == "GeomArea")
        tail = C.tail_area(panel, ref["fit_meta"]["obs"][panel.term], "both")
        want = area["data"].get("y", [area["const"].get("y")] * area["n"])
        np.testing.assert_allclose(tail["y"].to_numpy(), want)


def test_fit_panel_with_few_values_is_a_bar_chart_and_bootstrap_titled():
    data = pl.DataFrame({"term": ["x"] * 12, "estimate": [1.0, 2.0, 3.0] * 4})
    viz = C.fit_viz(FitResult(data=data, type="bootstrap"), 15)
    assert not viz.panels[0].bars.outlined
    assert viz.title == "Simulation-Based Bootstrap Distributions"


# --- shading -----------------------------------------------------------------------
@pytest.mark.parametrize(("obs", "direction"), [(-6.0, "right"), (6.0, "left")])
def test_tail_past_the_drawn_curve_follows_the_density(obs, direction):
    panel = C.theoretical_viz(md.assume("t", df=10)).panels[0]
    tail = C.tail_area(panel, obs, direction)
    x, y = tail["x"].to_numpy(), tail["y"].to_numpy()
    outside = (x < panel.curve[0].min()) | (x > panel.curve[0].max())
    assert outside.any()
    np.testing.assert_allclose(y[outside], stats.t(10).pdf(x[outside]), rtol=1e-12)


@pytest.mark.parametrize(("edge", "direction"), [("xmin", "right"), ("xmax", "left")])
def test_statistic_on_a_bar_edge_is_not_repeated(edge, direction):
    # R keeps only grid points strictly past the observed statistic.
    viz = C.distribution_viz(_dist(np.linspace(0, 1, 60)), 15, "simulation")
    panel = viz.panels[0]
    tail = C.tail_area(panel, float(getattr(panel.bars, edge)[5]), direction)
    assert np.all(np.diff(tail["x"].to_numpy()) > 0)


def test_two_point_left_tail_still_runs_left_to_right():
    panel = C.distribution_viz(_dist(np.linspace(1000, 1001, 60)), 15, "simulation").panels[0]
    obs = float(panel.bars.xmin[0]) + 0.001
    tail = C.tail_area(panel, obs, "both")
    left = tail.filter(pl.col("dir") == "left")["x"].to_numpy()
    assert len(left) == 2 and left[1] >= left[0]


@pytest.mark.parametrize("theory", [C.Theory("F", 2.0, 30.0), C.Theory("Chisq", 4.0)])
def test_right_tail_warning_only_for_other_directions(theory):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for direction in (None, "right", "greater"):
            C.warn_right_tail(direction, theory)
    with pytest.warns(UserWarning, match="right-tailed"):
        C.warn_right_tail("left", theory)
