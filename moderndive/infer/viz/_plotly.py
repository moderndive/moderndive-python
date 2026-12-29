"""plotly backend for infer visualization (engine="plotly", the default).

Draws the geometry that :mod:`._common` computes: bars from explicit bin edges
(not plotly's own binning), the theory curve, the shaded tail areas, and the
lines and bands of the shading, in R ``infer``'s colors and line widths.
"""

from __future__ import annotations

from . import _common as C

_CURVE_NAME = "theory curve"


def _go():
    import plotly.graph_objects as go

    return go


def _rgba(color: str, alpha: float) -> str:
    """A CSS ``rgba()`` string: plotly applies a trace's ``opacity`` to its line,
    not to a ``fill``, so a translucent area needs the alpha in its color."""
    from matplotlib.colors import to_rgba

    r, g, b, _ = to_rgba(color)
    return f"rgba({round(r * 255)}, {round(g * 255)}, {round(b * 255)}, {alpha})"


def _bar_trace(bars, method: str):
    go = _go()
    heights = bars.density if method == "both" else bars.count
    line = {"color": C.HIST_LINE, "width": C.THIN_PX} if bars.outlined else {"width": 0}
    return go.Bar(
        x=bars.x,
        y=heights,
        width=bars.xmax - bars.xmin,
        marker={"color": C.HIST_FILL, "line": line},
        name="count" if method == "simulation" else "density",
    )


def render(viz: C.VizData, dens_color: str):
    """The base figure: one panel, or one stacked subplot per fit term."""
    go = _go()
    n = len(viz.panels)
    if n == 1:
        fig = go.Figure()
    else:
        from plotly.subplots import make_subplots

        fig = make_subplots(rows=n, cols=1, vertical_spacing=0.3 / n)
    for row, panel in enumerate(viz.panels, start=1):
        where = {} if n == 1 else {"row": row, "col": 1}
        if panel.bars is not None:
            fig.add_trace(_bar_trace(panel.bars, panel.method), **where)
        if panel.curve is not None:
            fig.add_trace(
                go.Scatter(
                    x=panel.curve[0],
                    y=panel.curve[1],
                    mode="lines",
                    line={"color": dens_color, "width": C.THIN_PX},
                    name=_CURVE_NAME,
                ),
                **where,
            )
        fig.update_xaxes(title_text=panel.xlab, **where)
        fig.update_yaxes(title_text=panel.ylab, **where)
    fig.update_layout(
        title=viz.title,
        template="plotly_white",
        bargap=0,
        showlegend=False,
        **({"height": 250 * n + 100} if n > 1 else {}),
    )
    return fig


def _where(viz: C.VizData, shade) -> dict:
    return {} if len(viz.panels) == 1 else {"row": shade.panel + 1, "col": 1}


def add_pvalue(fig, viz: C.VizData, shades, color: str, fill: str):
    """A copy of ``fig`` with each panel's tail area and observed-statistic line."""
    go = _go()
    out = go.Figure(fig)
    for shade in shades:
        where = _where(viz, shade)
        if shade.tail is not None and shade.tail.height:
            for direction in shade.tail["dir"].unique(maintain_order=True).to_list():
                part = shade.tail.filter(shade.tail["dir"] == direction)
                out.add_trace(
                    go.Scatter(
                        x=part["x"].to_numpy(),
                        y=part["y"].to_numpy(),
                        mode="lines",
                        line={"width": 0},
                        fill="tozeroy",
                        fillcolor=_rgba(fill, C.SHADE_ALPHA),
                        name="p-value area",
                        hoverinfo="skip",
                    ),
                    **where,
                )
        for x in shade.lines:
            out.add_vline(x=x, line={"color": color, "width": C.SEGMENT_PX}, **where)
    return out


def add_ci(fig, viz: C.VizData, shades, color: str, fill: str | None):
    """A copy of ``fig`` with each panel's interval band and end lines."""
    go = _go()
    out = go.Figure(fig)
    for shade in shades:
        where = _where(viz, shade)
        if shade.rect is not None:
            out.add_vrect(
                x0=shade.rect[0],
                x1=shade.rect[1],
                fillcolor=fill,
                opacity=C.SHADE_ALPHA,
                line_width=0,
                **where,
            )
        for x in shade.lines:
            out.add_vline(x=x, line={"color": color, "width": C.SEGMENT_PX}, **where)
    return out


def set_curve(fig, x, y):
    """Redraw the theory curve over a new x range (the figure is already a copy)."""
    for trace in fig.data:
        if trace.name == _CURVE_NAME:
            trace.x = x
            trace.y = y
    return fig
