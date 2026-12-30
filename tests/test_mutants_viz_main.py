"""Gaps found by mutation testing in ``visualize``/``InferPlot``, ``View()``, the
dataset loaders, the Pyodide shims, and the messages.
"""

from __future__ import annotations

import base64
import importlib.util
import inspect
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
from matplotlib.colors import to_hex
from plotnine import aes, geom_point, ggplot, theme_bw

import moderndive as md
from moderndive import shade_confidence_interval, shade_p_value, view, visualize
from moderndive.infer.core import Distribution, FitResult
from moderndive.infer.viz import InferPlot, ShadeSpec, visualize_fit, visualize_theoretical

ENGINES = ("plotly", "plotnine")


def _dist(stat="mean", method_theory=("t", 99.0, None), n=200):
    values = np.random.default_rng(1).normal(0, 1, n)
    return Distribution(
        data=pl.DataFrame({"stat": values}),
        stat=stat,
        null="point",
        type="bootstrap",
        theory=method_theory,
    )


def _fit():
    rng = np.random.default_rng(2)
    return FitResult(
        data=pl.DataFrame(
            {
                "replicate": np.repeat(np.arange(100), 2),
                "term": ["intercept", "x"] * 100,
                "estimate": rng.normal(0, 1, 200),
            }
        ),
        null="independence",
        type="permute",
    )


OBS = {"intercept": 0.5, "x": -0.5}
CI = pl.DataFrame({"term": ["intercept", "x"], "lower_ci": [-1.0, -0.4], "upper_ci": [0.2, 0.9]})


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return f()


def _theoretical(engine="plotly"):
    """A theory-only plot of a t statistic, on which the curve can be redrawn."""
    return _quiet(lambda: visualize(_dist("t"), method="theoretical", engine=engine))


def _curve(plot):
    (trace,) = [t for t in plot.figure.data if t.name == "theory curve"]
    return np.asarray(trace.x, dtype=float)


def _vlines(fig):
    return [(s.x0, s.line.color, s.yref) for s in fig.layout.shapes if s.type == "line"]


def _areas(fig):
    return [t for t in fig.data if t.name == "p-value area"]


def _geoms(plot, name):
    return [layer.geom for layer in plot.gg.layers if type(layer.geom).__name__ == name]


# --- shade specs ----------------------------------------------------------------


def test_r_default_colors():
    # R: shade_p_value(color = "red2", fill = "pink"),
    #    shade_confidence_interval(color = "mediumaquamarine", fill = "turquoise")
    p = shade_p_value(1.0, "right")
    ci = shade_confidence_interval((0, 1))
    assert (p.color, p.fill, ci.color, ci.fill) == ("#EE0000", "#FFC0CB", "#66CDAA", "#40E0D0")


@pytest.mark.parametrize("endpoints", [(-1.0, 1.0), CI], ids=["pair", "per-term"])
def test_ci_color_reaches_the_lines(endpoints):
    spec = shade_confidence_interval(endpoints, color="#123456", fill="#654321")
    assert (spec.color, spec.fill) == ("#123456", "#654321")
    per_term = isinstance(endpoints, pl.DataFrame)
    make, dist = (visualize_fit, _fit()) if per_term else (visualize, _dist())
    plot = make(dist, 15) + spec
    assert {color for _, color, _ in _vlines(plot.figure)} == {"#123456"}
    (segments,) = _geoms(make(dist, 15, engine="plotnine") + spec, "geom_segment")
    assert to_hex(segments.aes_params["color"]) == "#123456"


def test_per_term_ci_uses_each_terms_own_two_ends():
    spec = shade_confidence_interval(CI)
    assert dict(spec.per_term) == {"intercept": (-1.0, 0.2), "x": (-0.4, 0.9)}
    plot = visualize_fit(_fit(), 15) + spec
    lines = sorted((yref.split()[0], x) for x, _, yref in _vlines(plot.figure))
    assert lines == [("y", -1.0), ("y", 0.2), ("y2", -0.4), ("y2", 0.9)]


def test_per_term_p_value_keeps_the_direction():
    spec = shade_p_value(OBS, "right")
    assert spec.direction == "right"
    plot = visualize_fit(_fit(), 15) + spec
    assert len(_areas(plot.figure)) == 2


def test_per_term_shading_stays_in_its_own_facet_plotnine():
    base = visualize_fit(_fit(), 15, engine="plotnine")
    (area,) = _geoms(base + shade_p_value(OBS, "right"), "geom_area")
    for term, obs in OBS.items():
        xs = area.data.loc[area.data["term"] == term, "x"]
        assert xs.min() == pytest.approx(obs)
    shaded = base + shade_confidence_interval(CI)
    bands = _geoms(shaded, "geom_rect")[-1].data
    assert dict(zip(bands["term"], bands["xmin"], strict=True)) == {"intercept": -1.0, "x": -0.4}


def test_one_by_one_obs_stat_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert shade_p_value(pl.DataFrame({"stat": [2.5]}), "right").obs_stat == 2.5
    for bad in (
        pl.DataFrame({"a": [2.5, 9.0]}),
        pl.DataFrame({"a": [2.5], "b": [9.0]}),
    ):
        with pytest.warns(UserWarning, match="first row and first column"):
            assert shade_p_value(bad, "right").obs_stat == 2.5


def test_error_messages_name_the_problem():
    with pytest.raises(TypeError, match="`color` must be a color string"):
        shade_confidence_interval((0, 1), color=3)
    with pytest.raises(TypeError, match="shade_pvalue must be a ShadeSpec or a dict"):
        visualize(_dist(), shade_pvalue=1.5)
    with pytest.raises(TypeError, match="Only a ShadeSpec"):
        visualize(_dist()) + 1
    with pytest.raises(TypeError, match="Per-term shading requires a faceted fit plot"):
        visualize(_dist()) + shade_p_value(OBS, "right")


# --- visualize() ------------------------------------------------------------------


def test_default_bins():
    # 20, a documented difference from R infer's 15 (doc/r-compatibility.md).
    for f in (visualize, visualize_fit):
        assert inspect.signature(f).parameters["bins"].default == 20
    assert len(visualize(_dist()).figure.data[0].x) == 20
    assert len(visualize_fit(_fit()).figure.data[0].x) == 20


@pytest.mark.parametrize("engine", ENGINES)
def test_visualize_of_a_fit_passes_every_argument_on(engine):
    plot = visualize(_fit(), 7, engine=engine, shade_pvalue=shade_p_value(OBS, "right"))
    assert plot.engine == engine
    assert [len(p.bars.count) for p in plot.viz.panels] == [7, 7]
    if engine == "plotly":
        assert len(_areas(plot.figure)) == 2
    else:
        assert len(_geoms(plot, "geom_area")) == 1
    ci = visualize(_fit(), 7, engine=engine, shade_ci=CI)
    if engine == "plotly":
        assert len(_vlines(ci.figure)) == 4
    else:
        assert len(_geoms(ci, "geom_segment")) == 1


def test_shade_ci_keyword():
    plot = visualize(_dist(), shade_ci=(-0.5, 0.25))
    assert sorted(x for x, _, _ in _vlines(plot.figure)) == [-0.5, 0.25]


def test_theoretical_curve_is_black():
    theo = md.specify(md.load_gss(), response="hours").assume("t")
    px = visualize_theoretical(theo)
    assert [t.line.color for t in px.figure.data] == ["black"]
    gg = visualize_theoretical(theo, engine="plotnine")
    (path,) = _geoms(gg, "geom_path")
    assert path.aes_params["color"] == "black"


# --- the x range and the theory curve --------------------------------------------


def test_extents_of_a_theory_plot_are_the_whole_curve():
    plot = _theoretical()
    x = _curve(plot)
    assert plot.extents == ((x[0], x[-1]),)
    inside_last_step = (x[-2] + x[-1]) / 2
    shaded = plot + shade_p_value(inside_last_step, None)
    assert _curve(shaded)[-1] == x[-1]


def test_a_second_layer_keeps_the_widened_range():
    plot = _theoretical() + shade_p_value(6.0, "right")
    assert plot.extents[0][1] == 6.0
    both = plot + shade_confidence_interval((-7.0, 0.0))
    assert both.extents == ((-7.0, 6.0),)
    x = _curve(both)
    assert (x.min(), x.max()) == (-7.0, 6.0)


def test_line_beyond_a_two_sided_area_still_widens_the_curve():
    # Far right of the bars: only the mirrored left tail has any width.
    base = _quiet(lambda: visualize(_dist("t"), 15, method="both"))
    plot = _quiet(lambda: base + shade_p_value(10.0, "two-sided"))
    assert _areas(plot.figure)
    assert plot.extents[0][1] == 10.0
    assert _curve(plot).max() == 10.0


def test_much_wider_range_keeps_the_first_curve_points():
    plot = _theoretical()
    first = _curve(plot)
    width = first[-1] - first[0]
    wide = plot + shade_p_value(first[0] + 2.5 * width, None)
    assert np.isin(first, _curve(wide)).all()


def test_plotnine_layer_then_shading():
    plot = visualize(_dist(), engine="plotnine")
    themed = plot + theme_bw()
    assert themed.extents == plot.extents
    assert _geoms(themed + shade_p_value(0.5, "right"), "geom_area")


# --- InferPlot plumbing -----------------------------------------------------------


class _Figure:
    """Records what InferPlot passes to the wrapped figure."""

    def _repr_mimebundle_(self, include=None, exclude=None):
        return {"include": include, "exclude": exclude}

    def save(self, path, **kwargs):
        return path, kwargs


def test_inferplot_delegates_display_and_save():
    plot = InferPlot(_Figure(), "plotnine")
    assert plot._repr_mimebundle_(include=["a"], exclude=["b"]) == {
        "include": ["a"],
        "exclude": ["b"],
    }
    assert plot.save("p.png", dpi=50) == ("p.png", {"dpi": 50})
    assert repr(plot) == repr(plot.figure)


def test_repr_html_is_none_when_the_figure_has_none():
    assert InferPlot(object(), "plotnine")._repr_html_() is None


def test_empty_spec_leaves_the_plot_unchanged():
    plot = visualize(_dist())
    for spec in (shade_p_value(None, "right"), shade_confidence_interval(None)):
        assert isinstance(spec, ShadeSpec)
        assert plot + spec is plot


# --- View() -----------------------------------------------------------------------


@pytest.fixture
def shown(monkeypatch):
    seen = {}
    monkeypatch.setattr(view, "_itables_available", lambda: True)
    monkeypatch.setattr(view, "_render_datatable", lambda f, title: seen.update(f=f, title=title))
    return seen


def test_view_shows_exactly_n_rows_whole(shown):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        view.View(pl.DataFrame({"i": range(5)}), n=5)
    assert shown["title"] is None


def test_view_samples_without_replacement(shown):
    view.View(pl.DataFrame({"i": range(101)}), n=100, seed=0, quiet=True)
    assert shown["f"]["i"].n_unique() == 100


def test_view_coerces_the_data_not_just_the_type(shown):
    view.View({"a": [1, 2], "b": [3, 4]})
    assert shown["f"].to_dict(as_series=False) == {"a": [1, 2], "b": [3, 4]}
    # Only a pandas DataFrame is left as it is, not any class with that name.
    lookalike = type("DataFrame", (dict,), {})(a=[1])
    view.View(lookalike)
    assert isinstance(shown["f"], pl.DataFrame)


def test_view_sampling_message(shown):
    with pytest.warns(md._messaging.ModernDiveMessage) as caught:
        view.View(pl.DataFrame({"i": range(6)}), n=5)
    assert str(caught[0].message) == (
        "Showing a random sample of 5 of 6 rows so the interactive table stays fast.\n"
        "  → Use full=True for all rows, n=<number> to resize the sample, "
        "seed=<number> to make it reproducible, or quiet=True to silence this message."
    )


def test_view_without_itables_message(monkeypatch):
    monkeypatch.setattr(view, "_itables_available", lambda: False)
    with pytest.warns(md._messaging.ModernDiveMessage) as caught:
        view.View(pl.DataFrame({"a": [1]}))
    assert str(caught[0].message) == (
        "itables isn't installed, so View() can't render an interactive table.\n"
        '  → Install it with: pip install "moderndive[view]".\n'
        "  → Returning the data frame so it still displays."
    )


@pytest.mark.parametrize(("spec", "expected"), [(None, False), (object(), True)])
def test_itables_available_follows_find_spec(monkeypatch, spec, expected):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: spec)
    assert view._itables_available() is expected


# --- dataset loaders --------------------------------------------------------------


def test_spotify_metal_deephouse_columns():
    df = md.load_spotify_metal_deephouse()
    columns = [
        "track_id",
        "track_genre",
        "artists",
        "track_name",
        "popularity",
        "popular_or_not",
    ]
    assert df.columns == columns
    source = md.load_spotify_by_genre().filter(pl.col("track_genre").is_in(["metal", "deep-house"]))
    assert df.equals(source.select(columns))


def test_unknown_dataset_message_lists_the_choices():
    with pytest.raises(ValueError, match="Unknown dataset 'nope'. Available: .*spotify_by_genre"):
        md.load_dataset("nope")


# --- Pyodide shims ----------------------------------------------------------------


@pytest.fixture
def shims(monkeypatch):
    """Apply the shims; monkeypatch puts the originals back afterwards."""
    monkeypatch.setattr(pl, "read_parquet", pl.read_parquet)
    monkeypatch.setattr(pl, "scan_parquet", pl.scan_parquet)
    monkeypatch.setattr(pl.DataFrame, "to_pandas", pl.DataFrame.to_pandas)
    monkeypatch.setattr(ggplot, "_repr_html_", None, raising=False)
    md._apply_pyodide_shims()


def test_shim_to_pandas_uses_plain_lists(shims, monkeypatch):
    # Pyodide's polars cannot export its arrays, so only Python lists may be used.
    def panic(self, *args, **kwargs):
        raise RuntimeError("no array export under Pyodide")

    monkeypatch.setattr(pl.Series, "__array__", panic)
    out = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_pandas()
    assert out.to_dict("list") == {"a": [1, 2], "b": ["x", "y"]}


def test_shim_ggplot_html_embeds_the_png(shims):
    plot = ggplot(pd.DataFrame({"a": [1, 2]}), aes("a", "a")) + geom_point()
    html = plot._repr_html_()
    payload = html.split("base64,", 1)[1].split('"', 1)[0]
    assert base64.b64decode(payload, validate=True).startswith(b"\x89PNG")


@pytest.mark.parametrize(
    ("bundle", "has_image"),
    [
        ({"image/png": "QUJD"}, True),
        (({"image/png": "QUJD"}, {}), True),
        ((None, {}), False),
    ],
)
def test_shim_ggplot_html_bundle_shapes(shims, monkeypatch, bundle, has_image):
    monkeypatch.setattr(ggplot, "_repr_mimebundle_", lambda self: bundle)
    html = ggplot()._repr_html_()
    if has_image:
        assert "base64,QUJD" in html
    else:
        assert html is None
