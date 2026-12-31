"""Dual-engine visualization for the infer grammar (plotly default, plotnine optional).

Every plotting function takes ``engine="plotly"|"plotnine"`` and defaults to
``"plotly"`` (the book's default engine); pass ``engine="plotnine"`` to get the
grammar-of-graphics objects instead.

``visualize()`` returns an :class:`InferPlot` wrapper that composes with shading
via ``+`` for *both* engines::

    visualize(null_dist, bins=25) + shade_p_value(obs_diff, direction="right")
    visualize(boot_means) + shade_confidence_interval(endpoints=percentile_ci)

``shade_p_value()`` / ``shade_confidence_interval()`` return an engine-neutral
:class:`ShadeSpec`; ``InferPlot.__add__`` computes the shaded region and draws it
with the plot's engine. A keyword form is also supported::

    visualize(null_dist, shade_pvalue={"obs_stat": obs, "direction": "right"})
    visualize(boot_means, shade_ci=percentile_ci)

The plots follow R ``infer``: the same bins, the same shaded tail areas under the
bars or the theory curve, the same theory curves, titles, labels, and colors. The
geometry lives in :mod:`moderndive.infer.viz._common`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl

from ..._messaging import check_distribution, helpful_error
from . import _common as C

__all__ = [
    "InferPlot",
    "ShadeSpec",
    "visualize",
    "visualize_fit",
    "visualize_theoretical",
    "shade_p_value",
    "shade_confidence_interval",
]


@dataclass(frozen=True)
class ShadeSpec:
    """Engine-neutral description of a shading layer (p-value tail or CI).

    For a single-panel plot the scalar fields are used. For a faceted
    regression-fit plot (:func:`visualize_fit`), ``per_term`` holds one value per
    term so each facet is shaded independently — a tuple of ``(term, payload)``
    pairs where ``payload`` is the observed statistic (p-value) or a
    ``(lower, upper)`` pair (confidence interval). A spec with no statistic and
    no endpoints leaves the plot unchanged, as in R ``infer``.
    """

    kind: str  # "p_value" | "confidence_interval"
    obs_stat: float | None = None
    direction: str | None = None
    lower: float | None = None
    upper: float | None = None
    color: str | None = None
    fill: str | None = None
    per_term: tuple | None = None

    @property
    def is_empty(self) -> bool:
        if self.per_term is not None:
            return False
        if self.kind == "p_value":
            return self.obs_stat is None
        return self.lower is None


@dataclass(frozen=True)
class _Shade:
    """The shading of one panel, ready to draw."""

    panel: int
    term: str | None
    tail: pl.DataFrame | None = None  # x, y, dir: the p-value area
    rect: tuple | None = None  # (lower, upper): the interval band
    lines: tuple = ()  # x positions of the vertical lines


class InferPlot:
    """A plot plus its engine, composable with :class:`ShadeSpec` (and, for the
    plotnine engine, any plotnine layer) via ``+``.

    Access the wrapped figure with :attr:`figure`; for the plotnine engine, the
    raw ``ggplot`` is also available via :attr:`gg`.
    """

    def __init__(
        self,
        figure,
        engine: str,
        terms: list[str] | None = None,
        viz: C.VizData | None = None,
        extents: tuple | None = None,
    ):
        self.figure = figure
        self.engine = engine
        # Facet terms for a regression-fit plot (enables per-facet shading).
        self.terms = terms
        self.viz = viz
        # The x range of each panel's layers; a theory curve spans it (as in R).
        self.extents = extents

    def _with(self, figure, extents=None) -> InferPlot:
        return InferPlot(
            figure, self.engine, self.terms, self.viz, extents if extents else self.extents
        )

    def __add__(self, other):
        if isinstance(other, ShadeSpec):
            return self._shade(other)
        if self.engine == "plotnine":
            return self._with(self.figure + other)
        raise TypeError(
            "Only a ShadeSpec (from shade_p_value/shade_confidence_interval) can be "
            "added to a plotly InferPlot."
        )

    def _shade(self, spec: ShadeSpec) -> InferPlot:
        if spec.is_empty:
            return self
        if self.viz is None:
            raise TypeError("Shading needs a plot made by visualize() or visualize_fit().")
        if spec.per_term is not None and self.terms is None:
            raise TypeError(
                "Per-term shading requires a faceted fit plot from visualize_fit(); "
                "pass a per-term obs_stat/endpoints (a FitResult or a term-keyed table)."
            )
        per = dict(spec.per_term) if spec.per_term is not None else None
        shades = []
        for i, panel in enumerate(self.viz.panels):
            if per is not None:
                if panel.term not in per:
                    continue
                value = per[panel.term]
            else:
                value = spec.obs_stat if spec.kind == "p_value" else (spec.lower, spec.upper)
            if spec.kind == "p_value":
                shades.append(_pvalue_shade(i, panel, float(value), spec))
            else:
                lower, upper = value
                rect = None if spec.fill is None else (lower, upper)
                shades.append(_Shade(i, panel.term, rect=rect, lines=(lower, upper)))

        extents = list(self.extents)
        for shade in shades:
            xs = list(shade.lines)
            if shade.tail is not None and shade.tail.height:
                xs += [shade.tail["x"].min(), shade.tail["x"].max()]
            lo, hi = extents[shade.panel]
            extents[shade.panel] = (min([lo, *xs]), max([hi, *xs]))
        # As in R, a theory curve spans the panel's x range, so a wider range
        # redraws it.
        curves = {}
        for i, panel in enumerate(self.viz.panels):
            if panel.curve is not None and extents[i] != self.extents[i]:
                x = np.linspace(extents[i][0], extents[i][1], 101)
                cx = panel.curve[0]
                if extents[i][1] - extents[i][0] > 2 * (cx.max() - cx.min()):
                    # Over a much wider range, 101 points can skip the peak:
                    # keep the first curve's points too.
                    x = np.union1d(cx, x)
                curves[i] = (x, panel.theory.dist().pdf(x))
        # A tail on a redrawn theory curve takes its heights from that curve.
        shades = [
            _on_curve(s, curves[s.panel]) if _redrawn_theory(s, curves, self.viz) else s
            for s in shades
        ]

        engine = _engine(self.engine)
        if spec.kind == "p_value":
            figure = engine.add_pvalue(self.figure, self.viz, shades, spec.color, spec.fill)
        else:
            figure = engine.add_ci(self.figure, self.viz, shades, spec.color, spec.fill)
        for x, y in curves.values():
            figure = engine.set_curve(figure, x, y)
        return self._with(figure, tuple(extents))

    @property
    def gg(self):
        """The underlying plotnine ``ggplot`` (only when ``engine='plotnine'``)."""
        if self.engine != "plotnine":
            raise AttributeError("`.gg` is only available when engine='plotnine'.")
        return self.figure

    def show(self, **kwargs):
        """Display the figure (delegates to the underlying figure)."""
        return self.figure.show(**kwargs)

    def save(self, path, **kwargs):
        """Save the figure. plotnine forwards to ``ggplot.save``; plotly writes an
        HTML file for ``.html`` paths and a static image otherwise (the latter
        needs the optional ``kaleido`` dependency — install ``moderndive[image]``).
        """
        if self.engine == "plotnine":
            return self.figure.save(path, **kwargs)
        path_str = str(path)
        if path_str.endswith(".html"):
            return self.figure.write_html(path_str)
        return self.figure.write_image(path_str)

    def _repr_mimebundle_(self, include=None, exclude=None):
        """Rich display for Jupyter/Quarto across both engines.

        Both plotnine ``ggplot`` and plotly ``Figure`` expose
        ``_repr_mimebundle_``, so we delegate to it and the wrapped figure renders
        exactly as a bare figure would. We fall back to ``text/html`` and finally
        to no output. This is required because ``_repr_html_`` alone returns
        ``None`` for a ``ggplot`` — without this method, plotnine-engine
        ``InferPlot``s render blank in notebooks and Quarto.
        """
        fig = self.figure
        if hasattr(fig, "_repr_mimebundle_"):
            return fig._repr_mimebundle_(include=include, exclude=exclude)
        if hasattr(fig, "_repr_html_"):
            return {"text/html": fig._repr_html_()}
        return None

    def _repr_html_(self):
        fig = self.figure
        return fig._repr_html_() if hasattr(fig, "_repr_html_") else None

    def __repr__(self) -> str:
        return repr(self.figure)


def _redrawn_theory(shade: _Shade, curves: dict, viz: C.VizData) -> bool:
    return (
        shade.panel in curves
        and shade.tail is not None
        and shade.tail.height > 0
        and viz.panels[shade.panel].method == "theoretical"
    )


def _on_curve(shade: _Shade, curve: tuple) -> _Shade:
    x, y = curve
    tail = shade.tail.with_columns(pl.Series("y", np.interp(shade.tail["x"].to_numpy(), x, y)))
    return _Shade(shade.panel, shade.term, tail=tail, rect=shade.rect, lines=shade.lines)


def _pvalue_shade(i: int, panel: C.Panel, obs: float, spec: ShadeSpec) -> _Shade:
    """The tail area (if any) and the observed-statistic line of one panel."""
    tail = None
    if spec.direction is not None:
        direction = C.norm_direction(spec.direction)
        if direction is None:
            warnings.warn(
                '`direction` should be one of "less", "left", "greater", "right", '
                '"two-sided", "both", "two_sided", "two sided", or "two.sided".',
                UserWarning,
                stacklevel=4,
            )
        else:
            C.warn_right_tail(spec.direction, panel.theory)
            tail = C.tail_area(panel, obs, direction)
    return _Shade(i, panel.term, tail=tail, lines=(obs,))


def _engine(engine: str):
    if engine == "plotnine":
        from . import _plotnine as module
    else:
        from . import _plotly as module
    return module


def _coerce_pvalue_spec(value) -> ShadeSpec:
    if isinstance(value, ShadeSpec):
        return value
    if isinstance(value, dict):
        return shade_p_value(**value)
    raise TypeError("shade_pvalue must be a ShadeSpec or a dict of shade_p_value() kwargs.")


def _coerce_ci_spec(value) -> ShadeSpec:
    if isinstance(value, ShadeSpec):
        return value
    return shade_confidence_interval(value)


def _base_extents(viz: C.VizData) -> tuple:
    """The x range each panel's own layers cover: the simulated statistics when
    bars are drawn, else the theory curve."""
    out = []
    for panel in viz.panels:
        if panel.bars is not None:
            out.append((float(np.min(panel.values)), float(np.max(panel.values))))
        else:
            out.append((float(panel.curve[0][0]), float(panel.curve[0][-1])))
    return tuple(out)


def _finish(plot: InferPlot, shade_pvalue, shade_ci) -> InferPlot:
    if shade_pvalue is not None:
        plot = plot + _coerce_pvalue_spec(shade_pvalue)
    if shade_ci is not None:
        plot = plot + _coerce_ci_spec(shade_ci)
    return plot


def _check_bins(bins) -> None:
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError(
            helpful_error(
                f"`bins` must be a whole number, 1 or more, not {bins!r}.",
                "It is the number of bars in the histogram, for example bins=20.",
            )
        )


def visualize(
    distribution,
    bins: int = 20,
    *,
    engine: str = "plotly",
    method: str = "simulation",
    dens_color: str = C.DENS_COLOR,
    shade_pvalue=None,
    shade_ci=None,
    **kwargs,
) -> InferPlot:
    """Plot a simulated distribution, as an :class:`InferPlot`.

    ``method`` is ``"simulation"`` (the default: a histogram, or a bar chart when
    the statistic has fewer than 10 distinct values), ``"theoretical"`` (only the
    theory curve), or ``"both"`` (a density histogram with the theory curve).
    The theory curve is the one R ``infer`` uses for the specification: t (with
    Welch's degrees of freedom for two groups), z, F, or chi-square.
    ``"both"`` needs a standardized statistic (``"t"``, ``"z"``, ``"F"``, or
    ``"Chisq"``), as in R. ``dens_color`` sets the curve color.

    A regression fit distribution (from ``fit()``) is passed on to
    :func:`visualize_fit`. Pass ``shade_pvalue=``/``shade_ci=`` to shade in one
    call, or compose with ``+``.
    """
    check_distribution(distribution, "visualize")
    _check_bins(bins)
    engine = C.resolve_engine(engine)
    method = C.resolve_method(method)
    if "term" in distribution.data.columns:
        return visualize_fit(
            distribution, bins, engine=engine, shade_pvalue=shade_pvalue, shade_ci=shade_ci
        )
    viz = C.distribution_viz(distribution, bins, method)
    fig = _engine(engine).render(viz, dens_color)
    plot = InferPlot(fig, engine, None, viz, _base_extents(viz))
    return _finish(plot, shade_pvalue, shade_ci)


def visualize_fit(
    fit, bins: int = 20, *, engine: str = "plotly", shade_pvalue=None, shade_ci=None
) -> InferPlot:
    """Histograms of a regression fit distribution, one panel per term, stacked.

    As in R ``infer``, the panels are in term order (sorted) and each has its own
    axes. Pass ``shade_pvalue=``/``shade_ci=`` to shade each panel from per-term
    values (a ``FitResult`` of observed estimates, or a term-keyed CI/p-value
    table), or compose the same per-term :class:`ShadeSpec` with ``+``. A single
    number shades every panel.
    """
    engine = C.resolve_engine(engine)
    viz = C.fit_viz(fit, bins)
    terms = [p.term for p in viz.panels]
    fig = _engine(engine).render(viz, C.DENS_COLOR)
    plot = InferPlot(fig, engine, terms, viz, _base_extents(viz))
    return _finish(plot, shade_pvalue, shade_ci)


def visualize_theoretical(theoretical, bins: int = 100, *, engine: str = "plotly") -> InferPlot:
    """Density curve for a :class:`~moderndive.infer.TheoreticalDistribution`.

    Follows R ``visualize()`` of ``assume()`` output: the curve spans the 0.1% to
    99.9% quantiles, titled "Theoretical t Null Distribution" (or z, F,
    Chi-Square). ``bins`` is accepted for R parity and not used.
    """
    engine = C.resolve_engine(engine)
    viz = C.theoretical_viz(theoretical)
    fig = _engine(engine).render(viz, C.DENS_COLOR)
    return InferPlot(fig, engine, None, viz, _base_extents(viz))


def _per_term_obs(obs_stat) -> dict | None:
    """Extract a ``{term: observed}`` mapping for per-facet p-value shading.

    Accepts an observed ``FitResult`` (term/estimate), a term-keyed polars frame
    (``term`` + ``estimate`` or ``stat``), or a dict. Returns ``None`` for a scalar.
    """
    if isinstance(obs_stat, pl.DataFrame) and "term" in obs_stat.columns:
        valcol = "estimate" if "estimate" in obs_stat.columns else "stat"
        return {r["term"]: float(r[valcol]) for r in obs_stat.iter_rows(named=True)}
    data = getattr(obs_stat, "data", None)
    if isinstance(data, pl.DataFrame) and {"term", "estimate"} <= set(data.columns):
        return {r["term"]: float(r["estimate"]) for r in data.iter_rows(named=True)}
    if isinstance(obs_stat, dict):
        return {k: float(v) for k, v in obs_stat.items()}
    return None


def _per_term_ci(endpoints) -> dict | None:
    """Extract a ``{term: (lower, upper)}`` mapping for per-facet CI shading."""
    if isinstance(endpoints, pl.DataFrame) and "term" in endpoints.columns:
        values = endpoints.drop("term")
        return {
            term: (float(values[i, 0]), float(values[i, 1]))
            for i, term in enumerate(endpoints["term"].to_list())
        }
    return None


def _check_color(value, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"`{name}` must be a color string, not {value!r}.")


def _scalar_obs(obs_stat) -> float:
    """R ``check_obs_stat()``: a number, or the first value of a data frame."""
    if isinstance(obs_stat, pl.DataFrame):
        if obs_stat.shape != (1, 1):
            warnings.warn(
                "The first row and first column value of the given `obs_stat` will be used.",
                UserWarning,
                stacklevel=3,
            )
        obs_stat = obs_stat[0, 0]
    try:
        return float(obs_stat)
    except (TypeError, ValueError) as err:
        raise TypeError(f"`obs_stat` must be numeric, not {obs_stat!r}.") from err


def shade_p_value(
    obs_stat, direction: str | None, *, color: str = C.PVAL_COLOR, fill: str = C.PVAL_FILL
) -> ShadeSpec:
    """A p-value shading spec; add it to a ``visualize()`` plot with ``+``.

    As in R ``infer``, the shaded area follows the bars (or the theory curve)
    from the observed statistic outward, and a solid line marks the statistic.
    ``direction`` is one of ``"right"``/``"greater"``, ``"left"``/``"less"``, or
    ``"two-sided"`` (also ``"both"``, ``"two_sided"``, ``"two sided"``,
    ``"two.sided"``). A two-sided test also shades the other tail, from the
    null value at the opposite percentile of the simulated statistics.
    ``direction=None`` draws only the line; ``obs_stat=None`` leaves the plot
    unchanged. The defaults are R's colors: a ``"red2"`` line and a ``"pink"`` area.

    For a faceted :func:`visualize_fit` plot, pass a per-term ``obs_stat`` — an
    observed ``FitResult``, a ``term``-keyed frame, or a dict — to shade each facet.
    """
    _check_color(color, "color")
    _check_color(fill, "fill")
    if obs_stat is None:
        return ShadeSpec(kind="p_value", direction=direction, color=color, fill=fill)
    per = _per_term_obs(obs_stat)
    if per is not None:
        return ShadeSpec(
            kind="p_value",
            direction=direction,
            color=color,
            fill=fill,
            per_term=tuple(sorted(per.items())),
        )
    return ShadeSpec(
        kind="p_value", obs_stat=_scalar_obs(obs_stat), direction=direction, color=color, fill=fill
    )


def shade_confidence_interval(
    endpoints, color: str = C.CI_COLOR, fill: str | None = C.CI_FILL
) -> ShadeSpec:
    """A confidence-interval shading spec; add it to a ``visualize()`` plot with ``+``.

    ``endpoints`` is a 1 x 2 CI DataFrame (such as ``lower_ci``/``upper_ci``) or a
    ``(lower, upper)`` pair. As in R ``infer``, a band covers the interval and a
    line marks each end; the defaults are R's ``"turquoise"`` band and
    ``"mediumaquamarine"`` lines. ``fill=None`` draws only the lines, and
    ``endpoints=None`` leaves the plot unchanged. For a faceted
    :func:`visualize_fit` plot, pass a per-term CI table (with a ``term`` column)
    to shade each facet from its own interval.
    """
    _check_color(color, "color")
    if fill is not None:
        _check_color(fill, "fill")
    if endpoints is None:
        return ShadeSpec(kind="confidence_interval", color=color, fill=fill)
    per = _per_term_ci(endpoints)
    if per is not None:
        return ShadeSpec(
            kind="confidence_interval",
            color=color,
            fill=fill,
            per_term=tuple(sorted(per.items())),
        )
    if isinstance(endpoints, pl.DataFrame):
        if endpoints.shape != (1, 2):
            raise ValueError("Expecting `endpoints` to be a 1 x 2 data frame or 2 element vector.")
        lower, upper = float(endpoints[0, 0]), float(endpoints[0, 1])
    else:
        values = list(endpoints)
        if len(values) != 2:
            warnings.warn(
                "Expecting `endpoints` to be a 1 x 2 data frame or 2 element vector. "
                "Using the first two entries as the `endpoints`.",
                UserWarning,
                stacklevel=2,
            )
        lower, upper = float(values[0]), float(values[1])
    return ShadeSpec(kind="confidence_interval", lower=lower, upper=upper, color=color, fill=fill)
