"""Dual-engine visualization tests (plotly default + plotnine), shading, save."""

from __future__ import annotations

import warnings

import matplotlib
import numpy as np

matplotlib.use("Agg")

import plotly.graph_objects as go
import pytest
from plotnine import ggplot

import moderndive as md
from moderndive import (
    get_confidence_interval,
    shade_confidence_interval,
    shade_p_value,
    specify,
    visualize,
)
from moderndive._messaging import ModernDiveMessage
from moderndive.infer.viz import InferPlot, ShadeSpec, visualize_fit


def _fit_obs_null_ci():
    sar = md.load_saratoga_houses()
    f = "price ~ living_area + bedrooms"
    obs = specify(sar, formula=f).fit()
    dist = specify(sar, formula=f).generate(reps=60, type="bootstrap", seed=1).fit()
    null = (
        specify(sar, formula=f)
        .hypothesize(null="independence")
        .generate(reps=60, type="permute", seed=1)
        .fit()
    )
    return obs, dist, null, dist.get_confidence_interval(level=0.95)


def _boot():
    almonds = md.load_almonds_sample_100()
    return (
        specify(almonds, response="weight")
        .generate(reps=200, type="bootstrap", seed=1)
        .calculate(stat="mean")
    )


def _null_diff():
    spotify = md.load_spotify_metal_deephouse()
    obs = specify(spotify, formula="popular_or_not ~ track_genre", success="popular").calculate(
        stat="diff in props", order=("metal", "deep-house")
    )
    null = (
        specify(spotify, formula="popular_or_not ~ track_genre", success="popular")
        .hypothesize(null="independence")
        .generate(reps=200, type="permute", seed=2)
        .calculate(stat="diff in props", order=("metal", "deep-house"))
    )
    return obs, null


def test_visualize_default_engine_is_plotly():
    p = visualize(_boot())
    assert isinstance(p, InferPlot) and p.engine == "plotly"
    assert isinstance(p.figure, go.Figure)


def test_visualize_plotnine_engine_returns_ggplot():
    p = visualize(_boot(), engine="plotnine")
    assert p.engine == "plotnine"
    assert isinstance(p.gg, ggplot)


def _t_null():
    evals = md.load_evals()
    return (
        specify(evals, formula="score ~ gender")
        .hypothesize(null="independence")
        .generate(reps=200, type="permute", seed=3)
        .calculate(stat="t", order=("male", "female"))
    )


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
@pytest.mark.parametrize("method", ["simulation", "theoretical", "both"])
def test_visualize_all_methods_both_engines(engine, method):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = visualize(_t_null(), engine=engine, method=method)
    assert isinstance(p, InferPlot)


def test_method_both_needs_a_standardized_statistic():
    # R infer stops: a mean and a t curve are on different scales
    with pytest.warns(UserWarning, match="conditions"):
        with pytest.raises(ValueError, match="standardized"):
            visualize(_boot(), method="both")


def test_method_theoretical_with_a_mean_warns_and_draws_the_t_curve():
    with pytest.warns(ModernDiveMessage, match="assume"):
        with pytest.warns(UserWarning, match="different scales"):
            p = visualize(_boot(), method="theoretical")
    assert p.figure.layout.title.text == "Theoretical t Bootstrap Distribution"
    assert p.figure.layout.xaxis.title.text == "t stat"


def test_theory_methods_need_a_theory_distribution():
    sar = md.load_saratoga_houses()
    slopes = (
        specify(sar, formula="price ~ living_area")
        .hypothesize(null="independence")
        .generate(reps=50, type="permute", seed=1)
        .calculate(stat="slope")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="no theory-based distribution"):
            visualize(slopes, method="theoretical")


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
@pytest.mark.parametrize("direction", ["right", "left", "two-sided"])
def test_shade_p_value_compose_both_engines(engine, direction):
    obs, null = _null_diff()
    # operator form
    p = visualize(null, bins=25, engine=engine) + shade_p_value(obs_stat=obs, direction=direction)
    assert isinstance(p, InferPlot)
    # keyword form
    p2 = visualize(
        null, bins=25, engine=engine, shade_pvalue={"obs_stat": float(obs), "direction": direction}
    )
    assert isinstance(p2, InferPlot)


@pytest.mark.parametrize("engine", ["plotly", "plotnine"])
def test_shade_confidence_interval_both_engines(engine):
    boot = _boot()
    ci = get_confidence_interval(boot, level=0.95, type="percentile")
    base = visualize(boot, engine=engine)
    # DataFrame endpoints (operator) + tuple endpoints (keyword), custom color
    shaded = base + shade_confidence_interval(endpoints=ci, color="green")
    assert isinstance(shaded, InferPlot)
    assert isinstance(visualize(boot, engine=engine, shade_ci=(0.5, 0.6)), InferPlot)


def test_plotnine_shade_adds_layers():
    boot = _boot()
    ci = get_confidence_interval(boot, level=0.95, type="percentile")
    base = visualize(boot, engine="plotnine")
    shaded = base + shade_confidence_interval(endpoints=ci)
    assert len(shaded.gg.layers) > len(base.gg.layers)


def test_plotnine_add_arbitrary_layer():
    from plotnine import labs

    p = visualize(_boot(), engine="plotnine") + labs(title="custom")
    assert isinstance(p.gg, ggplot)


def test_visualize_fit_both_engines():
    sar = md.load_saratoga_houses()
    boot = (
        specify(sar, formula="price ~ living_area")
        .generate(reps=50, type="bootstrap", seed=1)
        .fit()
    )
    assert isinstance(boot.visualize().figure, go.Figure)
    assert isinstance(boot.visualize(engine="plotnine").gg, ggplot)


def test_save_plotly_html_and_plotnine_png(tmp_path):
    boot = _boot()
    html = tmp_path / "p.html"
    visualize(boot, engine="plotly").save(html)
    assert html.exists() and html.stat().st_size > 0
    png = tmp_path / "p.png"
    visualize(boot, engine="plotnine").save(png, width=5, height=3, dpi=70, verbose=False)
    assert png.exists() and png.stat().st_size > 0


def test_invalid_engine_and_method():
    boot = _boot()
    with pytest.raises(ValueError):
        visualize(boot, engine="bogus")
    with pytest.raises(ValueError):
        visualize(boot, method="bogus")


def test_inferplot_errors_and_reprs():
    boot = _boot()
    # .gg unavailable on plotly engine
    with pytest.raises(AttributeError):
        _ = visualize(boot, engine="plotly").gg
    # adding a non-ShadeSpec to a plotly InferPlot is a TypeError
    with pytest.raises(TypeError):
        visualize(boot, engine="plotly") + 42
    # bad coercion of shade_pvalue keyword
    with pytest.raises(TypeError):
        visualize(boot, engine="plotly", shade_pvalue=42)
    # repr / _repr_html_ delegate to the figure
    p = visualize(boot, engine="plotly")
    assert isinstance(repr(p), str)
    assert isinstance(p._repr_html_(), str)


def test_repr_mimebundle_both_engines_and_fallbacks():
    boot = _boot()

    # plotnine ggplot delegates to its own mimebundle (the path that rendered
    # blank before this method existed, since _repr_html_ returns None for ggplot).
    # plotnine returns a (data, metadata) tuple with a real PNG payload.
    mb_gg = visualize(boot, engine="plotnine")._repr_mimebundle_()
    data_gg = mb_gg[0] if isinstance(mb_gg, tuple) else mb_gg
    assert isinstance(data_gg, dict) and "image/png" in data_gg
    # plotly Figure also exposes _repr_mimebundle_ and is delegated to (it may be an
    # empty bundle outside an active render context, but the call must succeed).
    mb_px = visualize(boot, engine="plotly")._repr_mimebundle_()
    assert isinstance(mb_px, (dict, tuple))

    # a figure with only _repr_html_ -> text/html fallback
    class HtmlOnly:
        def _repr_html_(self):
            return "<div>x</div>"

    assert InferPlot(HtmlOnly(), "plotly")._repr_mimebundle_() == {"text/html": "<div>x</div>"}

    # a figure with neither -> no output
    class Bare:
        pass

    assert InferPlot(Bare(), "plotly")._repr_mimebundle_() is None


def test_shade_spec_is_frozen_dataclass():
    spec = shade_p_value(obs_stat=1.0, direction="right")
    assert isinstance(spec, ShadeSpec) and spec.kind == "p_value"
    ci_spec = shade_confidence_interval((1.0, 2.0))
    assert ci_spec.kind == "confidence_interval" and ci_spec.lower == 1.0


def test_shade_spec_passthrough_via_keywords():
    boot = _boot()
    # passing ready-made ShadeSpecs to the keyword args hits the passthrough branch
    p = visualize(
        boot,
        engine="plotly",
        shade_pvalue=shade_p_value(obs_stat=float(boot.data["stat"].mean()), direction="right"),
        shade_ci=shade_confidence_interval((0.5, 0.6)),
    )
    assert isinstance(p, InferPlot)


def test_inferplot_show_plotnine():
    # show() delegates to the underlying figure (Agg backend → no window)
    visualize(_boot(), engine="plotnine").show()


def test_plotly_save_image_calls_write_image(monkeypatch, tmp_path):
    p = visualize(_boot(), engine="plotly")
    captured = {}
    monkeypatch.setattr(p.figure, "write_image", lambda path: captured.setdefault("path", path))
    p.save(tmp_path / "fig.png")
    assert captured["path"].endswith("fig.png")


def test_shade_p_value_invalid_direction_warns_and_draws_only_the_line():
    # R infer warns about an unknown direction and still draws the line.
    boot = _boot()
    base = visualize(boot, engine="plotly")
    with pytest.warns(UserWarning, match="`direction` should be one of"):
        p = base + shade_p_value(obs_stat=3.6, direction="sideways")
    assert len(p.figure.data) == len(base.figure.data)  # no tail area
    assert [s.x0 for s in p.figure.layout.shapes] == [3.6]


def test_shading_needs_a_visualize_plot():
    with pytest.raises(TypeError, match="visualize"):
        InferPlot(go.Figure(), "plotly") + shade_confidence_interval((1.0, 2.0))


# ---- per-facet shading for faceted regression-fit plots (both engines) ----


def _tail_traces(fig):
    return [t for t in fig.data if t.name == "p-value area"]


@pytest.mark.parametrize("direction", ["right", "left", "two-sided"])
def test_fit_per_facet_pvalue_plotly(direction):
    obs, _dist, null, _ci = _fit_obs_null_ci()
    p = visualize_fit(null, engine="plotly") + shade_p_value(obs_stat=obs, direction=direction)
    # R orders the panels by term name
    assert p.terms == ["bedrooms", "intercept", "living_area"]
    # one line per term; the tail areas are traces under the bars' outline
    assert len(p.figure.layout.shapes) == 3


def test_fit_per_facet_ci_plotly():
    _obs, dist, _null, ci = _fit_obs_null_ci()
    p = visualize_fit(dist, engine="plotly") + shade_confidence_interval(ci)
    # 3 terms x (1 vrect + 2 vlines) = 9 shapes
    assert len(p.figure.layout.shapes) == 9


def test_fit_per_facet_pvalue_plotnine():
    obs, _dist, null, _ci = _fit_obs_null_ci()
    base = visualize_fit(null, engine="plotnine")
    shaded = base + shade_p_value(obs_stat=obs, direction="two-sided")
    assert len(shaded.gg.layers) > len(base.gg.layers)
    assert isinstance(shaded.gg, ggplot)


def test_fit_per_facet_ci_plotnine_keyword():
    _obs, dist, _null, ci = _fit_obs_null_ci()
    # keyword form on FitResult.visualize, custom color
    g = dist.visualize(engine="plotnine", shade_ci=ci)
    base = visualize_fit(dist, engine="plotnine")
    assert len(g.gg.layers) > len(base.gg.layers)


def test_fit_shade_pvalue_keyword_dict_form():
    obs, _dist, null, _ci = _fit_obs_null_ci()
    p = null.visualize(engine="plotly", shade_pvalue={"obs_stat": obs, "direction": "right"})
    assert len(p.figure.layout.shapes) == 3


def test_visualize_passes_a_fit_to_visualize_fit():
    # R's visualize() draws a fit distribution as one panel per term
    _obs, dist, _null, _ci = _fit_obs_null_ci()
    p = visualize(dist)
    assert p.terms == ["bedrooms", "intercept", "living_area"]


def test_scalar_shade_on_a_fit_plot_shades_every_panel():
    _obs, dist, _null, _ci = _fit_obs_null_ci()
    p = visualize_fit(dist, engine="plotly") + shade_p_value(0.0, direction=None)
    assert len(p.figure.layout.shapes) == 3


def test_per_term_obs_accepts_table_and_dict():
    obs, _dist, _null, _ci = _fit_obs_null_ci()
    # term/estimate frame, term/stat frame, and dict all yield per-term specs
    spec_df = shade_p_value(obs.data, direction="right")
    spec_stat = shade_p_value(obs.data.rename({"estimate": "stat"}), direction="right")
    spec_dict = shade_p_value({"living_area": 90.0, "bedrooms": -7000.0}, direction="right")
    for spec in (spec_df, spec_stat, spec_dict):
        assert spec.per_term is not None and spec.obs_stat is None


def test_per_term_shade_on_nonfacet_raises():
    obs, _dist, _null, _ci = _fit_obs_null_ci()
    boot = _boot()
    with pytest.raises(TypeError):
        visualize(boot, engine="plotly") + shade_p_value(obs_stat=obs, direction="right")


def test_per_facet_skips_unknown_terms():
    import polars as pl

    _obs, dist, _null, ci = _fit_obs_null_ci()
    # add a term not present in the facets; it must be silently skipped (both engines)
    extra = pl.concat([ci, ci.head(1).with_columns(pl.lit("ghost").alias("term"))])
    p = visualize_fit(dist, engine="plotly") + shade_confidence_interval(extra)
    assert len(p.figure.layout.shapes) == 9  # ghost term ignored
    g = visualize_fit(dist, engine="plotnine") + shade_confidence_interval(extra)
    assert isinstance(g.gg, ggplot)
    # p-value path: a dict with a term not among the facets is skipped too
    obs_with_ghost = {"living_area": 90.0, "ghost": 1.0}
    pp = visualize_fit(dist, engine="plotly") + shade_p_value(obs_with_ghost, direction="right")
    assert len(pp.figure.layout.shapes) == 1  # only living_area: one line
    gp = visualize_fit(dist, engine="plotnine") + shade_p_value(obs_with_ghost, direction="right")
    assert isinstance(gp.gg, ggplot)


@pytest.mark.parametrize("direction", ["right", "left", "two-sided"])
@pytest.mark.parametrize("scale", [0.5, 5.0, -5.0])
def test_plotly_p_value_shade_is_on_the_tail_side(direction, scale):
    # The observed statistic inside the null distribution and far beyond it on
    # either side. The area is always on the tail side of the statistic (before
    # 0.3.1 a statistic beyond the data shaded the gap instead), and it covers
    # only bars, so a tail with no bars has no area.
    _, null = _null_diff()
    values = null.data["stat"].to_numpy()
    obs = float(abs(values).max()) * scale
    p = visualize(null, bins=25, engine="plotly") + shade_p_value(obs_stat=obs, direction=direction)
    xs = [x for t in _tail_traces(p.figure) for x in t.x]
    if direction == "right":
        assert all(x >= obs for x in xs)
    elif direction == "left":
        assert all(x <= obs for x in xs)
    else:
        from moderndive.infer.viz._common import mirror_obs_stat

        lo, hi = sorted((obs, mirror_obs_stat(values, obs)))
        # infer nudges the left area's last point by 1e-5 of its value
        assert all(x <= lo + 1e-5 * abs(lo) or x >= hi for x in xs)
    if (direction == "right" and scale == 5.0) or (direction == "left" and scale == -5.0):
        assert xs == []


# ---- edge cases of the R-matching geometry and arguments ----


def test_bin_breaks_edge_cases_match_ggplot2():
    from moderndive.infer.viz._common import bin_breaks

    # values from ggplot2 4.0.3: layer_data(ggplot(...) + geom_histogram(bins = b))
    assert bin_breaks(np.array([5.0, 5.0, 5.0]), 15) == pytest.approx([4.95, 5.05])
    assert bin_breaks(np.array([0.0, 1.0, 0.3]), 1) == pytest.approx([0.0, 1.0])
    assert bin_breaks(np.array([-2.0, 0.0, 3.0]), 6) == pytest.approx(
        [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
    )


def test_one_distinct_value_draws_one_bar():
    import polars as pl

    from moderndive.infer.core import Distribution

    same = Distribution(data=pl.DataFrame({"replicate": [1, 2, 3], "stat": [0.5] * 3}), stat="prop")
    bars = visualize(same).viz.panels[0].bars
    # ggplot2's resolution() is 1 for a single value, so the bar is 0.9 wide
    assert (bars.xmin[0], bars.xmax[0], bars.count[0]) == pytest.approx((0.05, 0.95, 3.0))


def test_theory_of_matches_r_set_params():
    from moderndive.infer.theoretical import theory_of

    evals, gss = md.load_evals(), md.load_gss()
    assert theory_of(evals, "score", None) == ("t", 462.0, None)
    assert theory_of(evals, "score", "rank") == ("F", 2.0, 460.0)
    # Welch df, as R's t.test(score ~ gender)$parameter gives it
    name, df, _ = theory_of(evals, "score", "gender")
    assert (name, df) == ("t", pytest.approx(398.70130965664, rel=1e-12))
    assert theory_of(evals, "gender", None) == ("z", None, None)
    assert theory_of(evals, "gender", "language") == ("z", None, None)
    assert theory_of(gss, "finrela", None) == ("Chisq", 5.0, None)
    assert theory_of(gss, "finrela", "sex") == ("Chisq", 5.0, None)
    assert theory_of(evals, "score", "age") is None  # numeric explanatory
    assert theory_of(evals, "score", "age + rank") is None  # several terms


def test_assume_theory_tuples():
    assert md.assume("F", df=(2, 10)).theory_tuple() == ("F", 2.0, 10.0)
    assert md.assume("Chisq", df=3).theory_tuple() == ("Chisq", 3.0, None)
    assert md.assume("z").theory_tuple() == ("z", None, None)
    with pytest.raises(ValueError, match="must be one of"):
        md.assume("beta").theory_tuple()
    for name, df in (("F", (2, 10)), ("Chisq", 3), ("z", None)):
        p = md.assume(name, df=df).visualize() + shade_p_value(1.5, "right")
        assert p.figure.layout.title.text.startswith("Theoretical ")


def test_shade_arguments_follow_r():
    import polars as pl

    boot = _boot()
    base = visualize(boot)
    # obs_stat=None or endpoints=None leaves the plot unchanged
    assert base + shade_p_value(None, "right") is base
    assert base + shade_confidence_interval(None) is base
    # a data frame: R uses its first value and warns unless it is 1 x 1
    assert shade_p_value(pl.DataFrame({"stat": [3.6]}), "right").obs_stat == 3.6
    with pytest.warns(UserWarning, match="first row and first column"):
        spec = shade_p_value(pl.DataFrame({"a": [3.6, 9.0], "b": [1.0, 2.0]}), "right")
    assert spec.obs_stat == 3.6
    with pytest.raises(TypeError, match="must be numeric"):
        shade_p_value("big", "right")
    with pytest.raises(TypeError, match="`color` must be a color string"):
        shade_p_value(3.6, "right", color=None)
    with pytest.raises(TypeError, match="`fill` must be a color string"):
        shade_confidence_interval((1, 2), fill=3)
    # endpoints: a 1 x 2 frame by position, or the first two of a longer vector
    ci = pl.DataFrame({"lo": [3.5], "hi": [3.7]})
    assert shade_confidence_interval(ci).lower == 3.5
    with pytest.raises(ValueError, match="1 x 2"):
        shade_confidence_interval(pl.concat([ci, ci]))
    with pytest.warns(UserWarning, match="first two entries"):
        spec = shade_confidence_interval([3.5, 3.7, 3.9])
    assert (spec.lower, spec.upper) == (3.5, 3.7)


def test_parallel_slopes_level_order_and_one_group():
    import polars as pl

    evals = md.load_evals()
    # an Enum keeps its own level order, as an R factor does
    ordered = evals.with_columns(
        pl.col("rank").cast(pl.Enum(["tenured", "tenure track", "teaching"]))
    )
    fig = md.gg_categorical_model(ordered, "score", "rank")
    assert list(fig.layout.xaxis.categoryarray) == ["tenured", "tenure track", "teaching"]
    one = evals.filter(pl.col("ethnicity") == "minority")
    with pytest.warns(UserWarning, match="Basic model is fitted"):
        md.gg_parallel_slopes(one, "score", "age", "ethnicity")


def test_parallel_slopes_points_and_line_share_a_color():
    # 0.3.1 colored the points in data order and the lines in sorted order, so
    # data that starts with "not minority" got blue points and a red line.
    evals = md.load_evals().sort("ethnicity", descending=True)
    fig = md.gg_parallel_slopes(evals, "score", "age", "ethnicity")
    points = {t.name: t.marker.color.upper() for t in fig.data if t.mode == "markers"}
    lines = {
        t.name.removesuffix(" fit"): t.line.color.upper() for t in fig.data if t.mode == "lines"
    }
    assert points == lines


# --- two-sided shading on a theory curve -----------------------------------


def _theory_panel(name, df=None, df2=None):
    from moderndive.infer.viz import _common as C

    th = C.Theory(name, df, df2)
    curve = C.theory_curve(th, "theoretical", None)
    return C, C.Panel(
        values=None, method="theoretical", bars=None, curve=curve, xlab="", ylab="", theory=th
    )


def _shaded_prob(area, dist):
    left = area.filter(area["dir"] == "left")["x"]
    right = area.filter(area["dir"] == "right")["x"]
    p = 0.0
    if left.len():
        p += float(dist.cdf(left.max()))
    if right.len():
        p += float(dist.sf(right.min()))
    return p


@pytest.mark.parametrize(
    ("name", "df", "df2", "obs"),
    [("Chisq", 4, None, 1.0), ("Chisq", 4, None, 12.0), ("F", 3, 20, 0.2), ("F", 3, 20, 4.0)],
)
def test_two_sided_theory_shading_matches_p_value(name, df, df2, obs):
    # R infer mirrors at -obs, which shades the wrong area on F and chi-square.
    C, panel = _theory_panel(name, df, df2)
    dist = panel.theory.dist()
    p = 2 * min(float(dist.cdf(obs)), float(dist.sf(obs)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        area = C.tail_area(panel, obs, "both")
    assert _shaded_prob(area, dist) == pytest.approx(p, rel=1e-3)


def test_two_sided_theory_shading_chisq_cutoffs():
    C, panel = _theory_panel("Chisq", 4)
    area = C.tail_area(panel, 1.0, "both")
    assert float(area.filter(area["dir"] == "right")["x"].min()) == pytest.approx(
        8.03778046, rel=1e-8
    )
    assert float(area.filter(area["dir"] == "left")["x"].max()) == pytest.approx(1.0, rel=1e-4)


def test_two_sided_theory_shading_symmetric_curves_keep_minus_obs():
    C, panel = _theory_panel("t", 10)
    assert C.theory_mirror(panel.theory, 2.0) == -2.0
    assert C.theory_mirror(C.Theory("z"), -1.5) == 1.5
    assert C.theory_mirror(None, 3.0) == -3.0


def test_two_sided_theory_shading_past_drawn_curve_is_empty():
    # A statistic deep in the lower tail: the drawn curve starts at it, so the
    # lower tail has no width, and its mirror lies past the 99.9% quantile.
    C, panel = _theory_panel("Chisq", 4)
    dist = panel.theory.dist()
    obs = float(dist.ppf(0.0001))
    area = C.tail_area(panel, obs, "both")
    assert area.height == 0
    # And from the upper side.
    hi = float(dist.isf(0.0001))
    area = C.tail_area(panel, hi, "both")
    assert area.height == 0


_EXTREME = [
    (name, df, q, direction)
    for name, df in [("z", None), ("t", 9), ("Chisq", 4), ("F", (5, 10))]
    for q in (1e-6, 1e-4, 0.9999, 0.999999)
    for direction in ("left", "right", "two-sided")
]


@pytest.mark.parametrize(("name", "df", "q", "direction"), _EXTREME)
def test_theory_shading_extreme_obs_follows_drawn_curve(name, df, q, direction):
    # Issue #24: shading must run left to right inside the drawn curve and
    # sit on it, also when the observed statistic widens the plot.
    th = md.assume(name, df=df) if df is not None else md.assume(name)
    dist = th._dist()
    obs = float(dist.ppf(q))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = th.visualize() + shade_p_value(obs_stat=obs, direction=direction)
    curve = next(t for t in p.figure.data if t.name == "theory curve")
    cx = np.asarray(curve.x)
    lo, hi = float(cx.min()), float(cx.max())
    assert lo <= obs <= hi
    tails = [t for t in p.figure.data if getattr(t, "fill", None) == "tozeroy"]
    for t in tails:
        x, y = np.asarray(t.x, dtype=float), np.asarray(t.y, dtype=float)
        assert np.all(np.diff(x) >= 0)
        assert x.min() >= lo - 1e-9 * max(1.0, abs(lo))
        assert x.max() <= hi + 1e-9 * max(1.0, abs(hi))
        cy = np.asarray(curve.y, dtype=float)
        # The tail sits on the curve as drawn (a polyline through its points).
        assert np.allclose(y, np.interp(x, cx, cy), rtol=0, atol=2e-3 * float(cy.max()))
    # A right tail from a statistic in the far lower tail covers the whole curve.
    if direction == "right" and q < 0.5:
        x = np.asarray(tails[0].x, dtype=float)
        assert x.min() == pytest.approx(lo) and x.max() == pytest.approx(hi)


@pytest.mark.parametrize(("name", "df"), [("t", 3), ("Chisq", 4), ("F", (5, 10))])
def test_theory_shading_narrow_tail_runs_left_to_right(name, df):
    # At the 99.9% point the mirror sits at the curve's left end: a tail
    # narrower than rounding error is empty, and any nudge keeps x in order.
    th = md.assume(name, df=df)
    obs = float(th._dist().ppf(0.999))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = th.visualize() + shade_p_value(obs_stat=obs, direction="two-sided")
    for t in [t for t in p.figure.data if getattr(t, "fill", None) == "tozeroy"]:
        assert np.all(np.diff(np.asarray(t.x, dtype=float)) >= 0)


def test_left_tail_nudge_stops_at_previous_point():
    from moderndive.infer.viz import _common as C

    th = C.Theory("Chisq", 4.0)
    curve = C.theory_curve(th, "theoretical", None)
    panel = C.Panel(
        values=None, method="theoretical", bars=None, curve=curve, xlab="", ylab="", theory=th
    )
    lo = float(curve[0].min())
    # A left border just past the curve's start: 1,001 points over a tiny width.
    obs = float(th.dist().isf(th.dist().cdf(lo * (1 + 1e-6))))
    area = C.tail_area(panel, obs, "both")
    left = area.filter(area["dir"] == "left")["x"].to_numpy()
    assert np.all(np.diff(left) >= 0)


def test_theory_shading_wide_range_keeps_the_peak():
    # t with 1 df: a statistic at the 1e-6 quantile widens the plot about
    # 1,000 times; the redrawn curve keeps its peak, and the tail sits on it.
    th = md.assume("t", df=1)
    obs = float(th._dist().ppf(1e-6))
    p = th.visualize() + shade_p_value(obs_stat=obs, direction="right")
    curve = next(t for t in p.figure.data if t.name == "theory curve")
    assert float(np.max(curve.y)) == pytest.approx(1 / np.pi, rel=1e-3)
