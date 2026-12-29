"""plotnine backend for infer visualization (engine="plotnine").

Draws the geometry that :mod:`._common` computes, as R ``infer`` draws it with
ggplot2: bars as rectangles from explicit bin edges, the theory curve as a
path, tail areas with ``geom_area``, and lines as segments from 0 to the top.
A fit plot stacks one panel per term with ``facet_wrap(ncol=1)``.
"""

from __future__ import annotations

import copy

import pandas as pd
from plotnine import (
    aes,
    facet_wrap,
    geom_area,
    geom_path,
    geom_rect,
    geom_segment,
    ggplot,
    labs,
    theme_light,
)

from . import _common as C

_INF = float("inf")
_CURVE_MARK = "md_theory_curve"


def _facets(viz: C.VizData) -> bool:
    return len(viz.panels) > 1


def _with_term(df: pd.DataFrame, term) -> pd.DataFrame:
    if term is not None:
        df["term"] = term
    return df


def render(viz: C.VizData, dens_color: str):
    """The base ggplot: bars and/or theory curve, labels, and (for a fit) facets."""
    bar_frames, curve_frames = [], []
    outlined = True
    for panel in viz.panels:
        if panel.bars is not None:
            b = panel.bars
            heights = b.density if panel.method == "both" else b.count
            bar_frames.append(
                _with_term(
                    pd.DataFrame({"xmin": b.xmin, "xmax": b.xmax, "ymax": heights}), panel.term
                )
            )
            outlined = b.outlined
        if panel.curve is not None:
            curve_frames.append(
                pd.DataFrame({"x": panel.curve[0], "y": panel.curve[1], _CURVE_MARK: True})
            )

    first = viz.panels[0]
    gg = ggplot()
    if bar_frames:
        gg += geom_rect(
            aes(xmin="xmin", xmax="xmax", ymax="ymax"),
            data=pd.concat(bar_frames, ignore_index=True),
            ymin=0,
            fill=C.HIST_FILL,
            color=C.HIST_LINE if outlined else None,
            size=C.THIN_MM if outlined else 0,
        )
    if curve_frames:
        gg += geom_path(aes(x="x", y="y"), data=curve_frames[0], color=dens_color, size=C.THIN_MM)
    if _facets(viz):
        gg += facet_wrap("term", ncol=1, scales="free")
        gg += labs(x="", y=first.ylab, title=viz.title)
    else:
        gg += labs(x=first.xlab, y=first.ylab, title=viz.title)
    return gg + theme_light()


def _segments(viz: C.VizData, shades, color: str):
    rows = [
        {"x": x, "y": 0.0, "yend": _INF, "term": shade.term}
        for shade in shades
        for x in shade.lines
    ]
    df = pd.DataFrame(rows)
    if not _facets(viz):
        df = df.drop(columns="term")
    return geom_segment(
        aes(x="x", xend="x", y="y", yend="yend"),
        data=df,
        color=color,
        size=C.SEGMENT_MM,
        inherit_aes=False,
    )


def add_pvalue(gg, viz: C.VizData, shades, color: str, fill: str):
    """``gg`` plus each panel's tail area and observed-statistic line."""
    layers = []
    tails = []
    for shade in shades:
        if shade.tail is not None and shade.tail.height:
            tails.append(_with_term(shade.tail.to_pandas(), shade.term if _facets(viz) else None))
    if tails:
        layers.append(
            geom_area(
                aes(x="x", y="y", group="dir"),
                data=pd.concat(tails, ignore_index=True),
                fill=fill,
                alpha=C.SHADE_ALPHA,
                position="identity",
                inherit_aes=False,
            )
        )
    layers.append(_segments(viz, shades, color))
    return gg + layers


def add_ci(gg, viz: C.VizData, shades, color: str, fill: str | None):
    """``gg`` plus each panel's interval band and end lines."""
    layers = []
    rects = [
        {"xmin": s.rect[0], "xmax": s.rect[1], "ymin": 0.0, "ymax": _INF, "term": s.term}
        for s in shades
        if s.rect is not None
    ]
    if rects:
        df = pd.DataFrame(rects)
        if not _facets(viz):
            df = df.drop(columns="term")
        layers.append(
            geom_rect(
                aes(xmin="xmin", xmax="xmax", ymin="ymin", ymax="ymax"),
                data=df,
                fill=fill,
                alpha=C.SHADE_ALPHA,
                inherit_aes=False,
            )
        )
    layers.append(_segments(viz, shades, color))
    return gg + layers


def set_curve(gg, x, y):
    """A copy of ``gg`` with the theory curve redrawn over a new x range."""
    from plotnine.layer import layer as Layer

    out = copy.deepcopy(gg)
    for i, old in enumerate(out.layers):
        data = old.geom.data
        if isinstance(data, pd.DataFrame) and _CURVE_MARK in data.columns:
            new = geom_path(
                aes(x="x", y="y"),
                data=pd.DataFrame({"x": x, "y": y, _CURVE_MARK: True}),
                **old.geom.aes_params,
            )
            out.layers[i] = Layer.from_geom(new)
    return out
