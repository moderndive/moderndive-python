"""The plots match what R infer and R moderndive draw.

R and Python simulate different random numbers, so these tests do not compare
two simulations. ``tools/make_viz_inputs.py`` wrote one fixed set of simulated
statistics per case to ``tests/fixtures/viz/``, and ``tools/viz_reference.R``
gave the same values to R and recorded what R draws in
``tests/fixtures/viz/r_viz_reference.json``: the bars, the shaded tail areas,
the theory curves, the titles and axis labels, the warnings and errors, and
the regression bands. Each test builds the same plot here and compares the
geometry, then checks that both engines draw that geometry.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest
from plotnine import ggplot

import moderndive as md
from moderndive import assume, shade_confidence_interval, shade_p_value, visualize
from moderndive.infer.core import Distribution, FitResult
from moderndive.infer.viz import _common as C
from moderndive.infer.viz import visualize_fit
from moderndive.plots import models as M

FIX = Path(__file__).parent / "fixtures" / "viz"
R = json.loads((FIX / "r_viz_reference.json").read_text())
TOL = 1e-8  # absolute; plus a relative 1e-10, as the reference keeps 12 significant digits


def _col(layer: dict, name: str) -> np.ndarray:
    if name in layer["data"]:
        return np.array([np.nan if v is None else v for v in layer["data"][name]], dtype=float)
    return np.full(layer["n"], layer["const"][name], dtype=float)


def _layer(case: dict, geom: str) -> dict:
    return next(layer for layer in case["layers"] if layer["geom"] == geom)


def _dist(file: str, stat: str, null, dist_type: str, theory) -> Distribution:
    return Distribution(
        data=pl.read_csv(FIX / file), stat=stat, null=null, type=dist_type, theory=theory
    )


MEAN = _dist("mean_null.csv", "mean", "point", "bootstrap", ("t", 99.0, None))
BOOT = _dist("mean_null.csv", "mean", None, "bootstrap", ("t", 99.0, None))
T = _dist("t_null.csv", "t", "independence", "permute", ("t", R["t_meta"]["df"], None))
CHISQ = _dist("chisq_null.csv", "Chisq", "independence", "permute", ("Chisq", 5.0, None))
F = _dist("f_null.csv", "F", "independence", "permute", ("F", 2.0, 460.0))
FEW = _dist("few_values.csv", "mean", "point", "bootstrap", ("t", 99.0, None))
T_OBS = R["t_meta"]["obs"]

# case, distribution, bins, method, observed statistic, direction
CASES = [
    ("mean_sim_default", MEAN, 15, "simulation", None, None),
    ("mean_two_sided", MEAN, 20, "simulation", 3.682, "two-sided"),
    ("mean_right", MEAN, 15, "simulation", 3.65, "right"),
    ("mean_left", MEAN, 15, "simulation", 3.55, "left"),
    ("mean_both_word", MEAN, 15, "simulation", 3.55, "both"),
    ("mean_far_two_sided", MEAN, 15, "simulation", 3.9, "two.sided"),
    ("mean_far_right", MEAN, 15, "simulation", 3.9, "right"),
    ("mean_no_direction", MEAN, 15, "simulation", 3.65, None),
    ("t_sim", T, 15, "simulation", None, None),
    ("t_both_two_sided", T, 15, "both", T_OBS, "two-sided"),
    ("t_theoretical_right", T, 15, "theoretical", T_OBS, "right"),
    ("t_theoretical_two_sided", T, 15, "theoretical", T_OBS, "two-sided"),
    ("chisq_both_right", CHISQ, 15, "both", 8.0, "right"),
    ("chisq_theoretical_left", CHISQ, 15, "theoretical", 8.0, "left"),
    ("f_both_right", F, 15, "both", 2.0, "right"),
    ("f_theoretical_right", F, 15, "theoretical", 2.0, "right"),
    ("boot_sim", BOOT, 15, "simulation", None, None),
    ("few_right", FEW, 15, "simulation", 0.625, "right"),
    ("few_two_sided", FEW, 15, "simulation", 0.375, "two-sided"),
]


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _plot(dist, bins, method, obs, direction, engine):
    def build():
        p = visualize(dist, bins=bins, method=method, engine=engine)
        if obs is not None:
            p = p + shade_p_value(obs, direction)
        return p

    return _quiet(build)


def _assert_close(mine, ref, what):
    mine = np.asarray(mine, dtype=float)
    assert mine.shape == ref.shape, f"{what}: {mine.shape} vs R {ref.shape}"
    assert np.all(np.abs(mine - ref) <= TOL + 1e-10 * np.abs(ref)), what


@pytest.mark.parametrize(("name", "dist", "bins", "method", "obs", "direction"), CASES)
def test_geometry_matches_r(name, dist, bins, method, obs, direction):
    ref = R[name]
    viz = _quiet(lambda: C.distribution_viz(dist, bins, method))
    panel = viz.panels[0]
    assert (viz.title, panel.xlab, panel.ylab) == (ref["title"], ref["x"], ref["y"])
    plot = _plot(dist, bins, method, obs, direction, "plotly")
    for layer in ref["layers"]:
        geom = layer["geom"]
        if geom == "GeomBar":
            heights = panel.bars.count if method == "simulation" else panel.bars.density
            _assert_close(panel.bars.xmin, _col(layer, "xmin"), "bar left edges")
            _assert_close(panel.bars.xmax, _col(layer, "xmax"), "bar right edges")
            _assert_close(heights, _col(layer, "y"), "bar heights")
            assert panel.bars.outlined == (layer["const"].get("colour") == "white")
        elif geom == "GeomPath":
            # R spans the curve over every layer's x range; the plot keeps it
            curve = next(t for t in plot.figure.data if t.name == "theory curve")
            _assert_close(curve.x, _col(layer, "x"), "curve x")
            _assert_close(curve.y, _col(layer, "y"), "curve y")
        elif geom == "GeomArea":
            tail = C.tail_area(panel, float(obs), C.norm_direction(direction))
            assert tail.height == layer["n"]
            if layer["n"]:
                _assert_close(tail["x"].to_numpy(), _col(layer, "x"), "tail x")
                _assert_close(tail["y"].to_numpy(), _col(layer, "y"), "tail y")
                dirs = layer["data"].get("dir") or [layer["const"]["dir"]] * layer["n"]
                assert tail["dir"].to_list() == dirs
                assert layer["const"]["fill"] == "pink" and layer["const"]["alpha"] == 0.6
        elif geom == "GeomSegment":
            assert _col(layer, "x")[0] == pytest.approx(obs)
            assert layer["const"]["colour"] == "red2" and layer["const"]["linewidth"] == 2
    if not any(layer["geom"] == "GeomArea" for layer in ref["layers"]) and obs is not None:
        assert direction is None or name == "mean_far_right"


@pytest.mark.parametrize(("name", "dist", "bins", "method", "obs", "direction"), CASES)
def test_both_engines_draw_the_r_geometry(name, dist, bins, method, obs, direction):
    ref = R[name]
    px = _plot(dist, bins, method, obs, direction, "plotly")
    gg = _plot(dist, bins, method, obs, direction, "plotnine")
    assert isinstance(px.figure, go.Figure) and isinstance(gg.figure, ggplot)
    assert px.figure.layout.title.text == ref["title"]
    assert px.figure.layout.xaxis.title.text == ref["x"]
    assert gg.figure.labels.title == ref["title"]
    bars = [t for t in px.figure.data if t.type == "bar"]
    if any(layer["geom"] == "GeomBar" for layer in ref["layers"]):
        layer = _layer(ref, "GeomBar")
        _assert_close(bars[0].y, _col(layer, "y"), "plotly bar heights")
        _assert_close(bars[0].width, _col(layer, "xmax") - _col(layer, "xmin"), "bar widths")
    else:
        assert bars == []
    tails = [t for t in px.figure.data if t.name == "p-value area"]
    if any(layer["geom"] == "GeomArea" and layer["n"] for layer in ref["layers"]):
        layer = _layer(ref, "GeomArea")
        _assert_close(np.concatenate([t.x for t in tails]), _col(layer, "x"), "plotly tail x")
        assert all(t.fillcolor == "rgba(255, 192, 203, 0.6)" for t in tails)
    else:
        assert tails == []
    lines = [s for s in px.figure.layout.shapes if s.type == "line"]
    assert [s.x0 for s in lines] == ([] if obs is None else [pytest.approx(obs)])
    assert all(s.line.color == C.PVAL_COLOR for s in lines)
    gg.figure.draw()  # plotnine renders it without error


def test_two_sided_mirror_point_matches_r():
    # The bug this release fixes: the mirror is the null value at the opposite
    # percentile, not minus the statistic (which put a line at -3.68 here).
    tail = C.tail_area(C.distribution_viz(MEAN, 20, "simulation").panels[0], 3.682, "both")
    left = tail.filter(pl.col("dir") == "left")["x"]
    assert 3.5 < left.max() < 3.55
    assert C.mirror_obs_stat(MEAN.data["stat"].to_numpy(), 3.682) == pytest.approx(3.51798)


def test_messages_warnings_and_errors_match_r():
    with pytest.warns(UserWarning) as record:
        with pytest.raises(ValueError) as err:
            visualize(MEAN, method="both")
    assert R["mean_method_both"]["error"].replace("\n", " ") in str(err.value)
    assert [str(w.message) for w in record] == [
        m.replace("\n", " ") for m in R["mean_method_both"]["warnings"]
    ]

    with pytest.warns(Warning) as record:
        visualize(MEAN, method="theoretical")
    got = [str(w.message) for w in record]
    want = R["mean_method_theoretical"]["messages"] + R["mean_method_theoretical"]["warnings"]
    assert sorted(got) == sorted(m.replace("\n", " ") for m in want)

    with pytest.warns(UserWarning, match="Chi-Square usually corresponds to right-tailed"):
        _quiet_build = visualize(CHISQ, method="simulation")
        _quiet_build + shade_p_value(8.0, "left")

    with pytest.raises(TypeError, match="`fill` must be a color string"):
        shade_p_value(3.65, "right", fill=None)
    assert "fill" in R["mean_no_fill"]["error"]


def test_confidence_interval_matches_r():
    ref = R["mean_ci"]
    rect = _layer(ref, "GeomRect")
    assert (rect["const"]["xmin"], rect["const"]["xmax"]) == (3.55, 3.65)
    assert rect["const"]["fill"] == "turquoise" and rect["const"]["alpha"] == 0.6
    seg = _layer(ref, "GeomSegment")
    assert seg["const"]["colour"] == "mediumaquamarine" and seg["const"]["linewidth"] == 2
    px = visualize(MEAN, bins=15) + shade_confidence_interval((3.55, 3.65))
    rects = [s for s in px.figure.layout.shapes if s.type == "rect"]
    assert [(r.x0, r.x1, r.fillcolor, r.opacity) for r in rects] == [(3.55, 3.65, C.CI_FILL, 0.6)]
    assert [s.x0 for s in px.figure.layout.shapes if s.type == "line"] == [3.55, 3.65]
    # fill=None: lines only, as in R
    assert [layer["geom"] for layer in R["mean_ci_no_fill"]["layers"]] == ["GeomBar", "GeomSegment"]
    for engine in ("plotly", "plotnine"):
        bare = visualize(MEAN, engine=engine) + shade_confidence_interval((3.55, 3.65), fill=None)
        if engine == "plotly":
            assert [s.type for s in bare.figure.layout.shapes] == ["line", "line"]
        else:
            bare.figure.draw()


def test_theory_curve_on_a_ci_widens_with_the_interval():
    ref = _layer(R["t_theoretical_ci"], "GeomPath")
    p = _quiet(lambda: visualize(T, method="theoretical") + shade_confidence_interval((-1, 1)))
    curve = next(t for t in p.figure.data if t.name == "theory curve")
    _assert_close(curve.x, _col(ref, "x"), "curve x")
    # a wider interval than the curve stretches the curve, as in R
    wide = _quiet(lambda: visualize(T, method="theoretical") + shade_confidence_interval((-5, 5)))
    wide_curve = next(t for t in wide.figure.data if t.name == "theory curve")
    assert (wide_curve.x[0], wide_curve.x[-1]) == (-5, 5)
    gg = _quiet(
        lambda: (
            visualize(T, method="theoretical", engine="plotnine")
            + shade_confidence_interval((-5, 5))
        )
    )
    gg.figure.draw()


def _fit():
    fit = FitResult(data=pl.read_csv(FIX / "fit_null.csv"), null="independence", type="permute")
    obs = R["fit_meta"]["obs"]
    obs_fit = FitResult(data=pl.DataFrame({"term": list(obs), "estimate": list(obs.values())}))
    return fit, obs_fit, pl.DataFrame(R["fit_meta"]["ci"])


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
def test_fit_panels_match_r(engine):
    fit, obs_fit, ci = _fit()
    ref = R["fit_two_sided"]
    p = visualize_fit(fit, bins=15, engine=engine) + shade_p_value(obs_fit, "two-sided")
    assert [panel.term for panel in p.viz.panels] == [panel["x"] for panel in ref["panels"]]
    assert p.viz.title == ref["title"]
    for panel, rp in zip(p.viz.panels, ref["panels"], strict=True):
        bars = _layer(rp, "GeomBar")
        _assert_close(panel.bars.xmin, _col(bars, "xmin"), "fit bar edges")
        _assert_close(panel.bars.count, _col(bars, "y"), "fit bar counts")
        area = _layer(rp, "GeomArea")
        tail = C.tail_area(panel, R["fit_meta"]["obs"][panel.term], "both")
        assert tail.height == area["n"]
        if area["n"]:
            _assert_close(tail["x"].to_numpy(), _col(area, "x"), "fit tail x")
    if engine == "plotly":
        titles = [p.figure.layout[f"xaxis{i if i > 1 else ''}"].title.text for i in (1, 2, 3)]
        assert titles == [panel["x"] for panel in ref["panels"]]
    else:
        p.figure.draw()
    ci_plot = visualize_fit(fit, bins=15, engine=engine) + shade_confidence_interval(ci)
    for panel, rp in zip(ci_plot.viz.panels, R["fit_ci"]["panels"], strict=True):
        rect = _layer(rp, "GeomRect")
        row = ci.filter(pl.col("term") == panel.term)
        assert rect["const"]["xmin"] == pytest.approx(row["lower_ci"][0], rel=1e-10)


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
def test_assume_plot_matches_r(engine):
    ref = R["assume_t_right"]
    p = assume("t", df=R["assume_meta"]["df"]).visualize(engine=engine) + shade_p_value(
        T_OBS, "right"
    )
    assert p.viz.title == ref["title"] and p.viz.panels[0].xlab == ref["x"]
    _assert_close(p.viz.panels[0].curve[0], _col(_layer(ref, "GeomPath"), "x"), "curve x")
    tail = C.tail_area(p.viz.panels[0], T_OBS, "right")
    _assert_close(tail["y"].to_numpy(), _col(_layer(ref, "GeomArea"), "y"), "tail y")
    if engine == "plotnine":
        p.figure.draw()


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("parallel_slopes_se", {}),
        ("parallel_slopes_level90_fullrange", {"level": 0.90, "n": 50, "fullrange": True}),
    ],
)
def test_parallel_slopes_bands_match_r(name, kwargs):
    evals = md.load_evals()
    pdf, levels = M._prepare(evals, ["score", "age", "ethnicity"], "ethnicity")
    bands = M._parallel_slopes_bands(pdf, "score", "age", "ethnicity", levels, **kwargs)
    layer = R[name]["layers"][0]
    groups = np.array([int(g) for g in layer["data"]["group"]])
    for i, lvl in enumerate(levels, start=1):
        part = bands[bands["ethnicity"] == lvl]
        sel = groups == i
        _assert_close(part["age"], _col(layer, "x")[sel], "band x")
        _assert_close(part["score"], _col(layer, "y")[sel], "fitted y")
        _assert_close(part["md_ymin"], _col(layer, "ymin")[sel], "band lower")
        _assert_close(part["md_ymax"], _col(layer, "ymax")[sel], "band upper")
    assert layer["const"]["fill"] == "#999999FF" and layer["const"]["alpha"] == 0.4


def test_gg_parallel_slopes_lines_span_each_group_like_r():
    evals = md.load_evals()
    layer = R["gg_parallel_slopes"]["layers"][0]
    fig = md.gg_parallel_slopes(evals, "score", "age", "ethnicity")
    lines = [t for t in fig.data if t.mode == "lines"]
    groups = np.array(layer["data"]["group"])
    for i, trace in enumerate(lines, start=1):
        xs = _col(layer, "x")[groups == i]
        assert (trace.x[0], trace.x[-1]) == (xs.min(), xs.max())
    # se=True adds R's gray band around each line, in both engines
    banded = md.gg_parallel_slopes(evals, "score", "age", "ethnicity", se=True)
    assert sum(t.fill == "toself" for t in banded.data) == 2
    md.gg_parallel_slopes(evals, "score", "age", "ethnicity", se=True, engine="plotnine").draw()


@pytest.mark.parametrize(
    ("name", "level"), [("categorical_model", 0.95), ("categorical_model_level90", 0.90)]
)
def test_categorical_model_matches_r(name, level):
    evals = md.load_evals()
    pdf, levels = M._prepare(evals, ["score", "rank"], "rank")
    fit = M._categorical_bands(pdf, "score", "rank", levels, level)
    layer = R[name]["layers"][0]
    groups = np.array(layer["data"]["group"])
    linetypes = np.array(layer["data"]["linetype"])
    for i in range(len(levels)):
        sel = groups == i + 1
        for col, mine in (("y", "md_y"), ("ymin", "md_ymin"), ("ymax", "md_ymax")):
            assert fit[mine].iloc[i] == pytest.approx(_col(layer, col)[sel][0], abs=TOL)
        xs = _col(layer, "x")[sel]
        assert (xs.min(), xs.max()) == (i + 0.5, i + 1.5)  # R positions levels at 1, 2, ...
        assert bool(fit["md_dashed"].iloc[i]) == (set(linetypes[sel]) == {2})
    fig = md.gg_categorical_model(evals, "score", "rank", level=level)
    dashes = [s.line.dash for s in fig.layout.shapes if s.type == "line"]
    assert dashes == ["solid", "dash", "dash"]
    assert sum(s.type == "rect" for s in fig.layout.shapes) == 3
    md.gg_categorical_model(evals, "score", "rank", engine="plotnine").draw()
    no_band = md.gg_categorical_model(evals, "score", "rank", se=False)
    assert all(s.type == "line" for s in no_band.layout.shapes)
    md.gg_categorical_model(evals, "score", "rank", se=False, engine="plotnine").draw()
