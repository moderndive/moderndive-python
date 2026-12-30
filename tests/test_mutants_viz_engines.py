"""The plotnine and plotly engines draw the same figure from the ``_common`` panels.

plotnine figures are read after ``ggplot._build()``, so the values checked are the
ones drawn (aesthetics, panel numbers, and groups), not the layer arguments.
"""

from __future__ import annotations

import copy
import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from moderndive import shade_confidence_interval, shade_p_value, visualize
from moderndive.infer.core import Distribution, FitResult
from moderndive.infer.viz import _common as C
from moderndive.infer.viz import _plotnine, visualize_fit

FIX = Path(__file__).parent / "fixtures" / "viz"
R = json.loads((FIX / "r_viz_reference.json").read_text())


def _dist(file, stat, theory):
    return Distribution(
        data=pl.read_csv(FIX / file), stat=stat, null="point", type="bootstrap", theory=theory
    )


MEAN = _dist("mean_null.csv", "mean", ("t", 99.0, None))
T = _dist("t_null.csv", "t", ("t", R["t_meta"]["df"], None))
FEW = _dist("few_values.csv", "mean", ("t", 99.0, None))  # drawn as a bar chart


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


def _built(plot):
    """``{geom name: drawn data}`` and the panel layout of a plotnine InferPlot."""
    gg = copy.deepcopy(plot.figure)
    _quiet(gg._build)
    layers = {type(layer.geom).__name__: layer.data for layer in gg.layers}
    return layers, gg.layout.layout


def _same(a, b):
    np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-12, atol=1e-12)


def _plotly_parts(fig):
    bars = [t for t in fig.data if t.type == "bar"]
    curves = [t for t in fig.data if t.name == "theory curve"]
    tails = [t for t in fig.data if t.name == "p-value area"]
    lines = [s for s in fig.layout.shapes if s.type == "line"]
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    return bars, curves, tails, lines, rects


@pytest.mark.parametrize(
    ("dist", "method", "obs"),
    [
        (MEAN, "simulation", 3.55),
        (FEW, "simulation", 0.375),
        (T, "both", R["t_meta"]["obs"]),
        # the two tails meet at x = 0, so stacking them would double the height
        (T, "theoretical", 0.0),
    ],
)
def test_engines_draw_the_same_single_panel(dist, method, obs):
    viz = _quiet(lambda: C.distribution_viz(dist, 15, method))
    panel = viz.panels[0]
    tail = C.tail_area(panel, obs, "both")
    dirs = tail["dir"].unique(maintain_order=True).to_list()
    assert dirs == ["left", "right"]
    plots = {}
    for engine in ("plotly", "plotnine"):
        plots[engine] = _quiet(
            lambda engine=engine: (
                visualize(dist, bins=15, method=method, engine=engine) + shade_p_value(obs, "both")
            )
        )
    bars, curves, tails, lines, _ = _plotly_parts(plots["plotly"].figure)
    layers, layout = _built(plots["plotnine"])
    assert len(layout) == 1

    fig = plots["plotly"].figure
    labels = plots["plotnine"].figure.labels
    assert (labels.x, labels.y, labels.title) == (panel.xlab, panel.ylab, viz.title)
    assert fig.layout.xaxis.title.text == panel.xlab
    assert fig.layout.yaxis.title.text == panel.ylab
    assert fig.layout.title.text == viz.title

    if panel.bars is None:
        assert bars == [] and "geom_rect" not in layers
    else:
        heights = panel.bars.count if method == "simulation" else panel.bars.density
        rect = layers["geom_rect"]
        _same(rect["xmin"], panel.bars.xmin)
        _same(rect["xmax"], panel.bars.xmax)
        _same(rect["ymin"], np.zeros(len(heights)))
        _same(rect["ymax"], heights)
        _same(bars[0].x, panel.bars.x)
        _same(bars[0].width, panel.bars.xmax - panel.bars.xmin)
        _same(bars[0].y, heights)
        assert bars[0].name == ("count" if method == "simulation" else "density")
    if panel.curve is None:
        assert curves == [] and "geom_path" not in layers
    else:
        cx, cy = panel.curve
        # a histogram tail ends on a bin edge, so the curve is redrawn out to it
        lo = min(cx.min(), obs, tail["x"].min())
        hi = max(cx.max(), obs, tail["x"].max())
        if (lo, hi) != (cx.min(), cx.max()):
            cx = np.linspace(lo, hi, 101)
            cy = panel.theory.dist().pdf(cx)
        for x, y in (
            (curves[0].x, curves[0].y),
            (layers["geom_path"]["x"], layers["geom_path"]["y"]),
        ):
            _same(x, cx)
            _same(y, cy)

    area = layers["geom_area"]
    assert area["group"].nunique() == 2
    for trace, (_, group), direction in zip(tails, area.groupby("group"), dirs, strict=True):
        part = tail.filter(pl.col("dir") == direction)
        for x, y in ((trace.x, trace.y), (group["x"], group["ymax"])):
            _same(x, part["x"])
            _same(y, part["y"])
        _same(group["ymin"], np.zeros(part.height))
        assert trace.fill == "tozeroy"

    segment = layers["geom_segment"]
    assert [s.x0 for s in lines] == [obs] == segment["x"].to_list() == segment["xend"].to_list()
    assert segment["y"].to_list() == [0] and segment["yend"].to_list() == [np.inf]


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
def test_interval_band_and_end_lines(engine):
    p = visualize(MEAN, bins=15, engine=engine) + shade_confidence_interval((3.55, 3.65))
    if engine == "plotly":
        *_, lines, rects = _plotly_parts(p.figure)
        assert [(r.x0, r.x1) for r in rects] == [(3.55, 3.65)]
        assert [s.x0 for s in lines] == [3.55, 3.65]
    else:
        layers, _ = _built(p)
        band = layers["geom_rect"]  # the band replaces the bars' entry
        assert band[["xmin", "xmax", "ymin", "ymax"]].values.tolist() == [[3.55, 3.65, 0, np.inf]]
        segment = layers["geom_segment"]
        assert segment["x"].to_list() == [3.55, 3.65] == segment["xend"].to_list()
        assert segment["y"].to_list() == [0, 0]


def _fit(n_terms):
    data = pl.read_csv(FIX / "fit_null.csv")
    terms = sorted(data["term"].unique().to_list())[:n_terms]
    fit = FitResult(
        data=data.filter(pl.col("term").is_in(terms)), null="independence", type="permute"
    )
    obs = {t: R["fit_meta"]["obs"][t] for t in terms}
    ci = pl.DataFrame(R["fit_meta"]["ci"]).filter(pl.col("term").is_in(terms))
    return fit, terms, obs, {r[0]: (r[1], r[2]) for r in ci.iter_rows()}, ci


@pytest.mark.parametrize("n", [2, 3])
def test_fit_plotnine_panels(n):
    fit, terms, obs, ends, ci = _fit(n)
    base = visualize_fit(fit, bins=15, engine="plotnine")
    viz = base.viz
    layers, layout = _built(base + shade_p_value(obs, "both"))
    # one column of panels in term order, each with its own axes
    assert layout["term"].to_list() == terms
    assert layout["ROW"].to_list() == list(range(1, n + 1))
    assert layout["COL"].to_list() == [1] * n
    assert layout["SCALE_X"].nunique() == n and layout["SCALE_Y"].nunique() == n
    labels = base.figure.labels
    assert (labels.x, labels.y, labels.title) == ("", "count", viz.title)

    ci_layers, _ = _built(base + shade_confidence_interval(ci))
    for i, panel in enumerate(viz.panels, start=1):

        def on(data, i=i):
            return data[data["PANEL"].astype(int) == i]

        bars = on(layers["geom_rect"])
        _same(bars["xmin"], panel.bars.xmin)
        _same(bars["ymax"], panel.bars.count)
        tail = C.tail_area(panel, obs[panel.term], "both")
        area = on(layers["geom_area"]) if "geom_area" in layers else []
        assert len(area) == tail.height
        if tail.height:
            _same(area["x"], tail["x"])
            _same(area["ymax"], tail["y"])
        assert on(layers["geom_segment"])["x"].to_list() == [obs[panel.term]]
        band = on(ci_layers["geom_rect"])
        assert band[["xmin", "xmax"]].values.tolist() == [list(ends[panel.term])]
        assert on(ci_layers["geom_segment"])["x"].to_list() == list(ends[panel.term])


@pytest.mark.parametrize("n", [2, 3])
def test_fit_plotly_panels(n):
    fit, terms, obs, ends, ci = _fit(n)
    base = visualize_fit(fit, bins=15)
    viz = base.viz
    fig = (base + shade_p_value(obs, "both")).figure
    bars, _, tails, lines, _ = _plotly_parts(fig)
    *_, ci_lines, rects = _plotly_parts((base + shade_confidence_interval(ci)).figure)
    assert len(bars) == len(lines) == len(rects) == n
    assert fig.layout.height == 250 * n + 100
    assert fig.layout.title.text == viz.title
    domains = []
    for i, panel in enumerate(viz.panels):
        ax = "" if i == 0 else str(i + 1)
        xaxis, yaxis = fig.layout[f"xaxis{ax}"], fig.layout[f"yaxis{ax}"]
        assert (xaxis.title.text, yaxis.title.text) == (panel.term, "count")
        domains.append(yaxis.domain)
        assert bars[i].yaxis == f"y{ax}"
        _same(bars[i].y, panel.bars.count)
        tail = C.tail_area(panel, obs[panel.term], "both")
        drawn = [x for t in tails if t.yaxis == f"y{ax}" for x in t.x]
        _same(drawn, tail["x"])
        assert (lines[i].x0, lines[i].xref) == (obs[panel.term], f"x{ax}")
        assert (rects[i].x0, rects[i].x1, rects[i].xref) == (*ends[panel.term], f"x{ax}")
        assert [s.x0 for s in ci_lines if s.xref == f"x{ax}"] == list(ends[panel.term])
    # stacked top to bottom with a gap of 0.3 / n between panels
    for upper, lower in zip(domains, domains[1:], strict=False):
        assert upper[0] - lower[1] == pytest.approx(0.3 / n)


def test_plotly_default_styles():
    base = visualize(T, bins=15, method="simulation")
    p = base + shade_p_value(1.0, "right")
    fig = p.figure
    bar, tail = fig.data
    assert bar.marker.color == C.HIST_FILL
    assert (bar.marker.line.color, bar.marker.line.width) == (C.HIST_LINE, C.THIN_PX)
    assert (tail.mode, tail.line.width, tail.hoverinfo) == ("lines", 0, "skip")
    assert tail.fillcolor == "rgba(255, 192, 203, 0.6)"
    (line,) = fig.layout.shapes
    assert (line.line.color, line.line.width) == (C.PVAL_COLOR, C.SEGMENT_PX)
    assert (fig.layout.showlegend, fig.layout.bargap, fig.layout.height) == (False, 0, None)
    assert fig.layout.template.layout.plot_bgcolor == "white"

    band, low, high = (base + shade_confidence_interval((-1, 1))).figure.layout.shapes
    assert (band.fillcolor, band.opacity, band.line.width) == (C.CI_FILL, C.SHADE_ALPHA, 0)
    for end in (low, high):
        assert (end.line.color, end.line.width) == (C.CI_COLOR, C.SEGMENT_PX)

    few = visualize(FEW).figure.data[0]  # a bar chart has no outlines
    assert few.marker.line.width == 0 and few.marker.color == C.HIST_FILL


def test_plotnine_default_styles():
    base = visualize(T, bins=15, engine="plotnine")
    layers, _ = _built(base + shade_p_value(1.0, "right"))

    def one(geom, *names):
        (values,) = layers[geom][list(names)].drop_duplicates().values.tolist()
        return values

    assert one("geom_rect", "fill", "color", "size") == [C.HIST_FILL, C.HIST_LINE, C.THIN_MM]
    assert one("geom_area", "fill", "alpha") == [C.PVAL_FILL, C.SHADE_ALPHA]
    assert one("geom_segment", "color", "size") == [C.PVAL_COLOR, C.SEGMENT_MM]

    layers, _ = _built(base + shade_confidence_interval((-1, 1)))
    assert one("geom_rect", "fill", "alpha") == [C.CI_FILL, C.SHADE_ALPHA]
    assert one("geom_segment", "color", "size") == [C.CI_COLOR, C.SEGMENT_MM]

    few = visualize(FEW, engine="plotnine")
    layers, _ = _built(few)
    assert one("geom_rect", "fill", "size") == [C.HIST_FILL, 0]
    assert layers["geom_rect"]["color"].isin([None, "none"]).all()

    layers, _ = _built(_quiet(lambda: visualize(T, method="theoretical", engine="plotnine")))
    assert one("geom_path", "color", "size") == [C.DENS_COLOR, C.THIN_MM]
    # every layer must also render
    _quiet((base + shade_p_value(1.0, "right")).figure.draw)


def test_plotnine_redrawn_curve_keeps_its_style_and_spans_the_interval():
    base = _quiet(
        lambda: visualize(T, bins=15, method="theoretical", engine="plotnine", dens_color="#123456")
    )
    before, _ = _built(base)
    wide, _ = _built(base + shade_confidence_interval((-5, 5)))
    curve = wide["geom_path"]
    assert (curve["x"].min(), curve["x"].max()) == (-5, 5)
    assert set(curve["color"]) == {"#123456"} and set(curve["size"]) == {C.THIN_MM}

    # set_curve returns a copy and leaves its input alone
    out = _plotnine.set_curve(base.figure, np.array([-9.0, 9.0]), np.array([0.1, 0.2]))
    assert out.layers[0].geom.data["x"].to_list() == [-9.0, 9.0]
    after, _ = _built(base)
    _same(after["geom_path"]["x"], before["geom_path"]["x"])
    # and the copy can be redrawn again
    again = _plotnine.set_curve(out, np.array([-7.0, 7.0]), np.array([0.3, 0.4]))
    assert again.layers[0].geom.data["x"].to_list() == [-7.0, 7.0]
