"""Pin what the model plots and ``pairplot`` draw (mutation-testing follow-up)."""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest
from plotnine import aes, ggplot

import moderndive as md
from moderndive.plots.models import _PALETTE

EVALS = md.load_evals()
GENDERS = ["female", "male"]
RANKS = sorted(EVALS["rank"].cast(pl.String).unique().to_list())
GRAY = "#999999"
BLUE = "#3366FF"
SMOOTH_PX = 72.27 / 25.4


def _ages(gender):
    return EVALS.filter(pl.col("gender").cast(pl.String) == gender)["age"]


def _band_limits(level):
    """Upper then reversed lower edge of each group's band, from plotnine."""
    ribbon = md.geom_parallel_slopes(EVALS, "score", "age", "gender", level=level)[0]
    return {g: part for g, part in ribbon.data.groupby("gender")}


def _is_white(fig):
    return fig.layout.template.layout.plot_bgcolor == "white"


# ------------------------------------------------------- gg_parallel_slopes


def test_parallel_slopes_plotly_points_lines_and_style():
    fig = md.gg_parallel_slopes(EVALS, "score", "age", "gender", alpha=0.3)
    points = [t for t in fig.data if t.mode == "markers"]
    lines = [t for t in fig.data if t.mode == "lines"]
    # no band by default
    assert len(fig.data) == 4 and not any(t.fill for t in fig.data)
    for i, (gender, pts, line) in enumerate(zip(GENDERS, points, lines, strict=True)):
        part = EVALS.filter(pl.col("gender").cast(pl.String) == gender)
        assert list(pts.x) == part["age"].to_list()
        assert list(pts.y) == part["score"].to_list()
        assert pts.marker.color == line.line.color == _PALETTE[i]
        assert pts.marker.opacity == 0.3
        assert line.line.width == pytest.approx(SMOOTH_PX)
        assert line.showlegend is False
    assert fig.layout.xaxis.title.text == "age"
    assert fig.layout.yaxis.title.text == "score"
    assert _is_white(fig)


@pytest.mark.parametrize("level", [None, 0.8])
def test_parallel_slopes_plotly_band_polygon(level):
    kwargs = {} if level is None else {"level": level}
    fig = md.gg_parallel_slopes(EVALS, "score", "age", "gender", se=True, **kwargs)
    bands = [t for t in fig.data if t.fill == "toself"]
    expected = _band_limits(level or 0.95)
    assert len(bands) == 2
    for gender, band in zip(GENDERS, bands, strict=True):
        part = expected[gender]
        x = part["age"].to_numpy()
        np.testing.assert_allclose(band.x, np.concatenate([x, x[::-1]]))
        np.testing.assert_allclose(
            band.y, np.concatenate([part["md_ymax"], part["md_ymin"].to_numpy()[::-1]])
        )
        assert band.fillcolor == "rgba(153, 153, 153, 0.4)"
        assert band.line.width == 0
        assert band.hoverinfo == "skip"
        assert band.showlegend is False


def test_parallel_slopes_plotnine_colors_points_and_honors_se_and_level():
    plain = md.gg_parallel_slopes(EVALS, "score", "age", "gender", engine="plotnine")
    assert plain.mapping["color"] == "gender"
    assert [type(layer.geom).__name__ for layer in plain.layers] == ["geom_point", "geom_line"]
    for kwargs, level in (({}, 0.95), ({"level": 0.8}, 0.8)):
        banded = md.gg_parallel_slopes(
            EVALS, "score", "age", "gender", se=True, engine="plotnine", **kwargs
        )
        ribbon = banded.layers[1]
        assert type(ribbon.geom).__name__ == "geom_ribbon"
        expected = _band_limits(level)
        for gender, part in ribbon._data.groupby("gender"):
            np.testing.assert_allclose(part["md_ymin"], expected[gender]["md_ymin"])


def test_two_groups_fit_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        md.gg_parallel_slopes(EVALS, "score", "age", "gender")


# ----------------------------------------------------- geom_parallel_slopes


def _layers(**kwargs):
    # A bare ggplot(), so the layers cannot borrow mappings or data from it.
    geoms = md.geom_parallel_slopes(EVALS, "score", "age", "gender", **kwargs)
    return (ggplot() + geoms).layers


def _mapping(layer):
    return {k: v for k, v in dict(layer.mapping).items() if v is not None}


def _assert_group_ranges(data, n=100):
    assert len(data) == 2 * n
    for gender in GENDERS:
        x = data.loc[data["gender"] == gender, "age"]
        assert len(x) == n
        assert (x.min(), x.max()) == (_ages(gender).min(), _ages(gender).max())


def test_geom_parallel_slopes_default_layers():
    ribbon, line = _layers()
    assert _mapping(ribbon) == {
        "x": "age",
        "ymin": "md_ymin",
        "ymax": "md_ymax",
        "group": "gender",
    }
    assert ribbon.inherit_aes is False
    assert ribbon.geom.aes_params == {"fill": GRAY, "alpha": 0.4}
    _assert_group_ranges(ribbon._data)
    assert np.isfinite(ribbon._data[["md_ymin", "md_ymax"]].to_numpy()).all()
    assert _mapping(line) == {"x": "age", "y": "score", "color": "gender"}
    assert line.geom.aes_params == {"size": 1.0}
    _assert_group_ranges(line._data)


def test_geom_parallel_slopes_fixed_color():
    (line,) = _layers(se=False, color="black")
    assert _mapping(line) == {"x": "age", "y": "score", "group": "gender"}
    assert line.geom.aes_params == {"color": "black", "size": 1.0}
    _assert_group_ranges(line._data)


def test_geom_parallel_slopes_n_fullrange_and_level():
    ribbon, line = _layers(n=7, fullrange=True)
    assert len(line._data) == 14
    for gender in GENDERS:
        x = line._data.loc[line._data["gender"] == gender, "age"]
        assert (x.min(), x.max()) == (EVALS["age"].min(), EVALS["age"].max())
    narrow = _layers(level=0.5)[0]._data
    wide = _layers()[0]._data
    assert ((narrow["md_ymax"] - narrow["md_ymin"]) < (wide["md_ymax"] - wide["md_ymin"])).all()


# ----------------------------------------------------- gg_categorical_model


def _rank_means():
    by_rank = EVALS.group_by(pl.col("rank").cast(pl.String)).agg(pl.col("score").mean())
    means = dict(by_rank.iter_rows())
    return [means[r] for r in RANKS]


def _rank_intervals(level=0.95):
    fig = md.gg_categorical_model(EVALS, "score", "rank", level=level)
    return [(s.y0, s.y1) for s in fig.layout.shapes if s.type == "rect"]


def test_categorical_plotly_points_shapes_and_style():
    fig = md.gg_categorical_model(EVALS, "score", "rank")
    (points,) = fig.data
    assert list(points.x) == EVALS["rank"].cast(pl.String).to_list()
    assert list(points.y) == EVALS["score"].to_list()
    assert points.marker.color == "black"
    rects = [s for s in fig.layout.shapes if s.type == "rect"]
    lines = [s for s in fig.layout.shapes if s.type == "line"]
    assert len(rects) == len(lines) == len(RANKS) == 3
    intervals = _rank_intervals(0.95)
    for i, (rect, line, mean) in enumerate(zip(rects, lines, _rank_means(), strict=True)):
        assert (rect.x0, rect.x1) == (line.x0, line.x1) == (i - 0.5, i + 0.5)
        assert line.y0 == line.y1 == pytest.approx(mean)
        assert (rect.y0, rect.y1) == intervals[i]
        assert rect.y0 < mean < rect.y1
        assert (rect.fillcolor, rect.opacity, rect.line.width) == (GRAY, 0.4, 0)
        assert line.line.color == BLUE
        assert line.line.width == pytest.approx(SMOOTH_PX)
        assert line.line.dash == ("solid" if i == 0 else "dash")
    assert _is_white(fig)


def test_categorical_plotnine_positions_linetypes_and_axis():
    p = md.gg_categorical_model(EVALS, "score", "rank", engine="plotnine")
    expected_pos = [RANKS.index(r) + 1 for r in EVALS["rank"].cast(pl.String).to_list()]
    assert p.data["md_pos"].tolist() == expected_pos
    _, rect, segment = p.layers
    assert rect.geom.aes_params == {"fill": GRAY, "alpha": 0.4}
    assert rect.inherit_aes is False
    assert segment.geom.aes_params == {"color": BLUE, "size": 1.0}
    assert segment.mapping["linetype"] == "md_linetype"
    assert segment._data["md_linetype"].tolist() == ["solid", "dashed", "dashed"]
    np.testing.assert_allclose(segment._data["md_y"], _rank_means())
    np.testing.assert_allclose(
        rect._data[["md_ymin", "md_ymax"]].to_numpy(), np.array(_rank_intervals(0.95))
    )
    (x_scale,) = [s for s in p.scales if "x" in s.aesthetics]
    assert x_scale.name == "rank"
    assert list(x_scale.breaks) == [1, 2, 3]
    assert list(x_scale.labels) == RANKS
    assert tuple(x_scale.expand) == (0, 0.6)


def test_categorical_default_level_is_95_percent():
    fig = md.gg_categorical_model(EVALS, "score", "rank")
    got = [(s.y0, s.y1) for s in fig.layout.shapes if s.type == "rect"]
    np.testing.assert_allclose(got, _rank_intervals(0.95))


# ------------------------------------------------------- plot_3d_regression

TOY = pl.DataFrame(
    {
        "x": [0.0, 1.0, 2.0, 3.0, 5.0],
        "y": [10.0, 14.0, 11.0, 18.0, 30.0],
        "z": [1.0 + 2 * a + 3 * b for a, b in [(0, 10), (1, 14), (2, 11), (3, 18), (5, 30)]],
        "s": list("abcde"),
    }
)


def test_3d_points_plane_and_labels():
    fig = md.plot_3d_regression(TOY, "z ~ x + y")
    points, plane = fig.data
    for axis in "xyz":
        assert list(points[axis]) == TOY[axis].to_list()
    assert (points.mode, points.marker.size, points.name) == ("markers", 4, "data")
    np.testing.assert_allclose(plane.x, np.linspace(0, 5, 25))
    np.testing.assert_allclose(plane.y, np.linspace(10, 30, 25))
    gx, gy = np.meshgrid(plane.x, plane.y)
    np.testing.assert_allclose(plane.z, 1 + 2 * gx + 3 * gy)
    assert (plane.opacity, plane.showscale, plane.name) == (0.6, False, "regression plane")
    scene = fig.layout.scene
    assert [scene[f"{a}axis"].title.text for a in "xyz"] == ["x", "y", "z"]
    assert _is_white(fig)


def test_3d_smallest_grid():
    assert len(md.plot_3d_regression(TOY, "z ~ x + y", n=2).data[1].x) == 2


@pytest.mark.parametrize(
    ("formula", "n", "hint"),
    [
        ("z ~ x + y", 1, "Try n=25"),
        ("z x y", 25, "exactly two predictors on the right"),
        ("z ~ x ~ y", 25, "Transform the columns"),
        ("log(z) ~ x + y", 25, "Transform the columns of `data` first"),
        ("z ~ x", 25, "Use a formula like"),
        ("z ~ x + q", 25, "Available columns: x, y, z, s"),
        ("z ~ x + s", 25, "see gg_categorical_model"),
    ],
)
def test_3d_errors_say_what_to_do(formula, n, hint):
    with pytest.raises(ValueError, match=hint):
        md.plot_3d_regression(TOY, formula, n=n)


# ----------------------------------------------------------------- pairplot

PAIRS = pl.DataFrame({"a": [1.0, 2, 3, 4, 5, 6], "b": [2.0, 1, 4, 3, 6, 5], "g": ["u", "v"] * 3})


def test_pairplot_plotly_hue_outside_columns():
    fig = md.pairplot(PAIRS, hue="g")
    assert [t.name for t in fig.data] == ["u", "v"]
    for trace in fig.data:
        assert [d.label for d in trace.dimensions] == ["a", "b"]
        assert trace.diagonal.visible is False
    assert _is_white(fig)


def test_pairplot_plotly_column_subset_and_hue_among_columns():
    (trace,) = md.pairplot(PAIRS, columns=["b"]).data
    assert [d.label for d in trace.dimensions] == ["b"]
    fig = md.pairplot(PAIRS, columns=["a", "g"], hue="g")
    assert [d.label for d in fig.data[0].dimensions] == ["a", "g"]


@pytest.mark.parametrize("hue", [None, "g", "b"])
def test_pairplot_seaborn_grid(hue):
    fig = md.pairplot(PAIRS, columns=["a", "b"], hue=hue, engine="seaborn")
    try:
        panels = [ax for ax in fig.axes if ax.get_subplotspec() is not None]
        # full 2x2 grid (plus twin axes for the diagonal histograms)
        cells = {(ax.get_position().x0, ax.get_position().y0) for ax in panels}
        assert len(cells) == 4
        assert any(ax.get_ylabel() == "b" for ax in panels)
        # both diagonal panels are histograms (bars), not KDE curves or scatter
        assert sum(bool(ax.patches) for ax in fig.axes) == 2
        assert bool(fig.legends) == (hue is not None)
    finally:
        plt.close(fig)


def test_bad_engine_messages():
    with pytest.raises(ValueError, match="engine must be 'plotly', 'plotnine', or 'seaborn'"):
        md.pairplot(PAIRS, engine="bogus")
    with pytest.raises(ValueError, match="engine must be 'plotly' or 'plotnine', got 'bogus'"):
        md.gg_parallel_slopes(EVALS, "score", "age", "gender", engine="bogus")


def test_plotnine_layers_can_join_a_user_plot():
    base = ggplot(EVALS.to_pandas(), aes("age", "score"))
    (base + md.geom_parallel_slopes(EVALS, "score", "age", "gender")).draw()
    plt.close("all")
