"""Engine-agnostic geometry shared by the plotly and plotnine viz backends.

No plotly/plotnine imports live here. This module ports what R ``infer`` (and
the ggplot2 functions it calls) computes before anything is drawn: the
histogram bins, the bars for a statistic with few distinct values, the theory
curve, the shaded tail areas of a p-value, and the titles and axis labels. Both
backends draw from these values, so the two engines and R show the same shapes.
``tests/test_viz_r_parity.py`` checks them against R output.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ..._messaging import did_you_mean, helpful_error, inform

# --- R infer / ggplot2 defaults -------------------------------------------------
PVAL_COLOR = "#EE0000"  # "red2", the shade_p_value() line
PVAL_FILL = "#FFC0CB"  # "pink", the shade_p_value() area
CI_COLOR = "#66CDAA"  # "mediumaquamarine", the shade_confidence_interval() lines
CI_FILL = "#40E0D0"  # "turquoise", the shade_confidence_interval() band
HIST_FILL = "#595959"  # ggplot2 "grey35", the bar fill
HIST_LINE = "white"  # infer draws white bar outlines
DENS_COLOR = "black"  # visualize(dens_color=) default
SHADE_ALPHA = 0.6  # infer's alpha for the tail area and the interval band

# ggplot2 line widths are in millimeters; one R lwd unit is 1/96 inch, which is
# one CSS pixel in plotly. So a ggplot2 linewidth w is w * 72.27 / 25.4 pixels.
_PT = 72.27 / 25.4
SEGMENT_MM = 2.0  # infer's observed-statistic and interval lines
THIN_MM = 0.5  # bar outlines and the theory curve (ggplot2 default)
SEGMENT_PX = SEGMENT_MM * _PT
THIN_PX = THIN_MM * _PT

_INF = float("inf")
_ENGINES = ("plotly", "plotnine")
_METHODS = ("simulation", "theoretical", "both")
_DIRECTIONS = {
    "less": "left",
    "left": "left",
    "greater": "right",
    "right": "right",
    "two_sided": "both",
    "two-sided": "both",
    "two sided": "both",
    "two.sided": "both",
    "both": "both",
}
_STANDARDIZED = {"t", "z", "Chisq", "F"}
# R infer's short_theory_type(): the name in titles and axis labels.
_SHORT_NAMES = {"t": "t", "z": "z", "F": "F", "Chisq": "Chi-Square"}


def resolve_engine(engine: str) -> str:
    """Validate the plotting engine, returning it unchanged."""
    if engine not in _ENGINES:
        raise ValueError(
            helpful_error(
                f"engine must be one of {_ENGINES}, got {engine!r}",
                *did_you_mean(engine, _ENGINES),
            )
        )
    return engine


def resolve_method(method: str) -> str:
    """Validate the visualization method, returning it unchanged."""
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    return method


def norm_direction(direction: str | None) -> str | None:
    """``"left"``, ``"right"``, or ``"both"`` for a direction R infer accepts, else None."""
    return _DIRECTIONS.get(direction)


# --- histogram bins (ggplot2 stat_bin) ---------------------------------------------
def _zero_range(lo: float, hi: float) -> bool:
    """``scales::zero_range()``: the two ends are equal up to floating-point error."""
    if lo == hi:
        return True
    m = min(abs(lo), abs(hi))
    if m == 0:
        return False
    return abs((lo - hi) / m) < 1000 * np.finfo(float).eps


def bin_breaks(values: np.ndarray, bins: int) -> np.ndarray:
    """Bin edges as ggplot2's ``stat_bin(bins = bins)`` computes them.

    A port of ggplot2's ``bin_breaks_bins()`` and ``bin_breaks_width()``: the bin
    width is ``range / (bins - 1)`` and the first bin is centered on the minimum,
    so the minimum and maximum sit in the middle of the outer bins.
    """
    lo, hi = float(np.min(values)), float(np.max(values))
    boundary = None
    if _zero_range(lo, hi):
        width = 0.1
    elif bins == 1:
        width = hi - lo
        boundary = lo
    else:
        width = (hi - lo) / (bins - 1)
        boundary = lo - width / 2
        # ggplot2 also narrows the width when an end of the range falls on a
        # bin boundary. With the boundary half a width below the minimum, that
        # happens only when subtracting half a width is lost to rounding (values
        # near 2^53), where ggplot2 itself stops with "breaks are not unique".
    if boundary is None:
        boundary = width / 2
    shift = np.floor((lo - boundary) / width)
    origin = boundary + shift * width
    max_x = hi + (1 - 1e-08) * width
    # R's seq(origin, max_x, width): origin + k * width while it stays <= max_x,
    # and at least two edges.
    n = int(np.floor((max_x - origin) / width + 1e-10))
    return origin + np.arange(max(n, 1) + 1) * width


def _bin_counts(values: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    """Counts per bin, closed on the right, first bin closed on both sides (ggplot2)."""
    fuzz = 1e-08 * float(np.median(np.diff(breaks)))
    fuzzy = breaks + np.concatenate([[-fuzz], np.full(len(breaks) - 1, fuzz)])
    idx = np.searchsorted(fuzzy, values, side="left") - 1
    idx[values == fuzzy[0]] = 0
    keep = (idx >= 0) & (idx < len(breaks) - 1)
    return np.bincount(idx[keep], minlength=len(breaks) - 1).astype(float)


def _resolution(x: np.ndarray) -> float:
    """ggplot2's ``resolution(x, zero = FALSE)``: the smallest gap between values."""
    u = np.unique(x)
    if len(u) < 2:
        return 1.0
    d = np.diff(u)
    d = d[d > np.sqrt(np.finfo(float).eps)]
    return float(d.min()) if len(d) else 1.0


@dataclass(frozen=True)
class Bars:
    """The drawn bars of one panel: left and right edges and heights."""

    xmin: np.ndarray
    xmax: np.ndarray
    count: np.ndarray
    density: np.ndarray
    outlined: bool  # histogram bars have white outlines; geom_bar bars do not

    @property
    def x(self) -> np.ndarray:
        return (self.xmin + self.xmax) / 2


def compute_bars(values: np.ndarray, bins: int, method: str) -> Bars | None:
    """The bars R infer draws: none for ``"theoretical"``; a bar chart (``geom_bar``)
    when ``"simulation"`` has fewer than 10 distinct values; a histogram otherwise."""
    if method == "theoretical":
        return None
    values = np.asarray(values, dtype=float)
    if method == "simulation" and len(np.unique(values)) < 10:
        x, count = np.unique(values, return_counts=True)
        half = 0.9 * _resolution(values) / 2
        count = count.astype(float)
        return Bars(x - half, x + half, count, count / count.sum(), outlined=False)
    breaks = bin_breaks(values, bins)
    count = _bin_counts(values, breaks)
    width = np.diff(breaks)
    density = count / width / count.sum()
    return Bars(breaks[:-1], breaks[1:], count, density, outlined=True)


# --- theory curves -----------------------------------------------------------------
@dataclass(frozen=True)
class Theory:
    """A theory-based distribution: ``name`` is ``"t"``, ``"z"``, ``"F"``, or ``"Chisq"``."""

    name: str
    df: float | None = None
    df2: float | None = None

    @property
    def short(self) -> str:
        return _SHORT_NAMES[self.name]

    def dist(self):
        from scipy import stats

        if self.name == "t":
            return stats.t(df=self.df)
        if self.name == "z":
            return stats.norm()
        if self.name == "F":
            return stats.f(self.df, self.df2)
        return stats.chi2(df=self.df)


def theory_curve(theory: Theory, method: str, values: np.ndarray | None) -> tuple:
    """``(x, density)`` of the theory curve, as R infer's ``theory_curve()`` draws it.

    ``"theoretical"`` spans the 0.1% to 99.9% quantiles; ``"both"`` spans the
    simulated statistics. ggplot2's ``stat_function`` uses 101 points.
    """
    dist = theory.dist()
    if method == "theoretical":
        lo, hi = dist.ppf([0.001, 0.999])
    else:
        lo, hi = float(np.min(values)), float(np.max(values))
    x = np.linspace(lo, hi, 101)
    return x, dist.pdf(x)


# --- one panel of a visualize() plot -------------------------------------------------
@dataclass(frozen=True)
class Panel:
    """Everything needed to draw one panel and to shade it."""

    values: np.ndarray | None
    method: str
    bars: Bars | None
    curve: tuple | None  # (x, density) or None
    xlab: str
    ylab: str
    term: str | None = None
    theory: Theory | None = None


@dataclass(frozen=True)
class VizData:
    """The panels of a plot and its title (one panel unless it is a fit plot)."""

    panels: list[Panel] = field(default_factory=list)
    title: str = ""


def _distr_name(null, dist_type: str | None) -> str:
    if null is not None:
        return "Null Distribution"
    if dist_type == "bayesian bootstrap":
        return "Bayesian Bootstrap Distribution"
    return "Bootstrap Distribution" if dist_type == "bootstrap" else "Distribution"


def title_for(method: str, theory: Theory | None, null, dist_type, fitted: bool) -> str:
    """R infer's ``title_layer()``."""
    name = _distr_name(null, dist_type)
    plural = "s" if fitted else ""
    short = theory.short if theory is not None else "NA"
    if method == "simulation":
        return f"Simulation-Based {name}{plural}"
    if method == "theoretical":
        return f"Theoretical {short} {name}{plural}"
    return f"Simulation-Based and Theoretical {short} {name}s"


def _theory_from(theory_tuple) -> Theory | None:
    if theory_tuple is None:
        return None
    name, df, df2 = theory_tuple
    return Theory(name, df, df2)


def drop_nan_stats(values: np.ndarray) -> np.ndarray:
    """Leave ``NaN`` statistics out of a plot with R infer's warning."""
    missing = np.isnan(values)
    if missing.all():
        raise ValueError(
            "All calculated statistics were `NaN` (or there were none); there is nothing "
            "to visualize."
        )
    if missing.any():
        n = int(missing.sum())
        warnings.warn(
            f"{n} calculated statistic{' was' if n == 1 else 's were'} `NaN`. `NaN`s have been "
            "omitted from visualization.",
            UserWarning,
            stacklevel=4,
        )
    values = values[~missing]
    infinite = np.isinf(values)
    if infinite.all():
        raise ValueError("All calculated statistics were infinite; there is nothing to visualize.")
    if infinite.any():
        # ggplot2 drops non-finite values with its own warning in R.
        n = int(infinite.sum())
        warnings.warn(
            f"{n} calculated statistic{' was' if n == 1 else 's were'} infinite and "
            f"{'was' if n == 1 else 'were'} omitted from visualization.",
            UserWarning,
            stacklevel=4,
        )
    return values[~infinite]


def distribution_viz(distribution, bins: int, method: str) -> VizData:
    """Panels and title for ``visualize()`` of a simulated distribution.

    Raises and warns where R infer does: ``"theoretical"`` and ``"both"`` warn
    that the conditions are not checked; ``"both"`` needs a standardized
    statistic (t, z, F, or Chisq); ``"theoretical"`` with another statistic
    warns that it shows only the theory curve.
    """
    values = drop_nan_stats(np.asarray(distribution.data["stat"].to_numpy(), dtype=float))
    theory = _theory_from(getattr(distribution, "theory", None))
    if method != "simulation":
        if method == "theoretical":
            inform(
                'Rather than setting `method = "theoretical"` with a simulation-based null '
                "distribution, the preferred method for visualizing theory-based distributions "
                "with infer is now to pass the output of `assume()` as the first argument to "
                "`visualize()`."
            )
        warnings.warn(
            "Check to make sure the conditions have been met for the theoretical method. "
            "infer currently does not check these for you.",
            UserWarning,
            stacklevel=3,
        )
        if distribution.stat not in _STANDARDIZED:
            if method == "both":
                raise ValueError(
                    "Your `calculate`d statistic and the theoretical distribution are on "
                    "different scales. Use a standardized `stat` instead."
                )
            warnings.warn(
                "Your `calculate`d statistic and the theoretical distribution are on "
                "different scales. Displaying only the theoretical distribution.",
                UserWarning,
                stacklevel=3,
            )
        if theory is None:
            raise ValueError(
                "infer has no theory-based distribution for this specification "
                "(a numeric explanatory variable or several explanatory variables). "
                'Use method="simulation".'
            )
    bars = compute_bars(values, bins, method)
    curve = (
        None if theory is None or method == "simulation" else theory_curve(theory, method, values)
    )
    if method == "simulation":
        xlab, ylab = "stat", "count"
    else:
        xlab, ylab = f"{theory.short} stat", "density"
    panel = Panel(values, method, bars, curve, xlab, ylab, theory=theory)
    title = title_for(method, theory, distribution.null, distribution.type, fitted=False)
    return VizData([panel], title)


def fit_viz(fit, bins: int) -> VizData:
    """One panel per term, in R's order (terms sorted), for ``visualize_fit()``."""
    data = fit.data
    terms = sorted(data["term"].unique().to_list())
    panels = []
    for term in terms:
        values = drop_nan_stats(
            data.filter(pl.col("term") == term)["estimate"].to_numpy().astype(float)
        )
        bars = compute_bars(values, bins, "simulation")
        panels.append(Panel(values, "simulation", bars, None, term, "count", term=term))
    title = title_for("simulation", None, fit.null, fit.type, fitted=True)
    return VizData(panels, title)


def theoretical_viz(theoretical) -> VizData:
    """The single theory-curve panel for an ``assume()`` distribution."""
    theory = _theory_from(theoretical.theory_tuple())
    curve = theory_curve(theory, "theoretical", None)
    panel = Panel(
        None, "theoretical", None, curve, f"{theory.short} stat", "density", theory=theory
    )
    return VizData([panel], f"Theoretical {theory.short} Null Distribution")


# --- shaded tail areas (infer's hist_area / theor_area / two_tail_area) -----------------
def _hist_area(bars: Bars, obs: float, direction: str, yval: str) -> pl.DataFrame:
    heights = bars.count if yval == "count" else bars.density
    x_left = (1 - 1e-05) * bars.xmin + 1e-05 * bars.xmax
    x_right = 1e-05 * bars.xmin + (1 - 1e-05) * bars.xmax
    x = np.column_stack([x_left, x_right]).ravel()
    y = np.concatenate([[0.0], np.column_stack([heights, np.zeros_like(heights)]).ravel()])

    def curve(t: np.ndarray) -> np.ndarray:
        # pmax of R's stepfun(x, y, right = FALSE) and stepfun(x, y, right = TRUE).
        return np.maximum(
            y[np.searchsorted(x, t, side="right")], y[np.searchsorted(x, t, side="left")]
        )

    extra = bars.xmax if direction == "left" else bars.xmin
    grid = np.sort(np.concatenate([x, extra]))
    if direction == "left":
        grid = np.concatenate([grid[grid < obs], [obs]])
    else:
        grid = np.concatenate([[obs], grid[grid > obs]])
    if len(grid) == 1:
        return _empty_tail()
    return pl.DataFrame({"x": grid, "y": curve(grid), "dir": [direction] * len(grid)})


def _theor_area(
    curve: tuple,
    obs: float,
    direction: str,
    n_grid: int = 1001,
    *,
    domain: tuple | None = None,
    theory: Theory | None = None,
) -> pl.DataFrame:
    """The tail of a theory curve, clipped to the x range the curve is drawn on.

    R infer interpolates the first curve and runs the grid backward when the
    border lies past it, which shades a zero-height polygon. Here the grid
    always runs left to right inside ``domain`` (the drawn range, which
    ``visualize`` widens to include the observed statistic), the height past
    the first curve is the density itself, and a tail with no width inside the
    range is empty.
    """
    cx, cy = curve
    lo, hi = domain if domain is not None else (float(cx.min()), float(cx.max()))
    # A tail narrower than rounding error has no width.
    tiny = 1e-9 * max(abs(lo), abs(hi), 1.0)
    if direction == "left":
        if obs <= lo + tiny:
            return _empty_tail()
        grid = np.linspace(lo, min(obs, hi), n_grid)
    else:
        if obs >= hi - tiny:
            return _empty_tail()
        grid = np.linspace(max(obs, lo), hi, n_grid)
    # Inside the first curve, R's interpolation (so in-range plots match R);
    # past it, where visualize() redraws the curve, the density itself.
    order = np.argsort(cx)
    y = np.interp(grid, cx[order], cy[order], left=np.nan, right=np.nan)
    outside = np.isnan(y)
    if outside.any():
        y[outside] = theory.dist().pdf(grid[outside]) if theory is not None else 0.0
    return pl.DataFrame({"x": grid, "y": y, "dir": [direction] * n_grid})


def _empty_tail() -> pl.DataFrame:
    return pl.DataFrame(schema={"x": pl.Float64, "y": pl.Float64, "dir": pl.String})


def _one_tail(
    panel: Panel, obs: float, direction: str, domain: tuple | None = None
) -> pl.DataFrame:
    if panel.method == "theoretical":
        return _theor_area(panel.curve, obs, direction, domain=domain, theory=panel.theory)
    yval = "count" if panel.method == "simulation" else "density"
    return _hist_area(panel.bars, obs, direction, yval)


def mirror_obs_stat(values: np.ndarray, obs: float) -> float:
    """R infer's ``mirror_obs_stat()``: the null value at the opposite percentile."""
    percentile = float(np.mean(values <= obs))
    return float(np.quantile(values, 1 - percentile))


def theory_mirror(theory: Theory | None, obs: float) -> float:
    """The second border of a two-sided test on a theory curve.

    R infer uses ``-obs``, which is right only for the symmetric t and z
    curves. For F and chi-square this takes the point with the same tail
    probability on the other side, so the shaded area matches the p-value
    (an intentional difference from R infer 1.1.0).
    """
    if theory is None or theory.name in ("t", "z"):
        return -obs
    dist = theory.dist()
    lower = float(dist.cdf(obs))
    upper = float(dist.sf(obs))
    if lower <= upper:
        return float(dist.isf(lower))
    return float(dist.ppf(upper))


def tail_area(panel: Panel, obs: float, direction: str) -> pl.DataFrame:
    """The shaded p-value region of one panel: columns ``x``, ``y``, ``dir``.

    A port of R infer's ``one_tail_area()`` and ``two_tail_area()``. The area
    follows the bars (or the theory curve), from the observed statistic outward.
    A two-sided test also shades from a second border: the null value at the
    opposite percentile of the simulated statistics (``mirror_obs_stat()``), or
    the opposite quantile of a theory curve (:func:`theory_mirror`).
    """
    domain = None
    if panel.method == "theoretical" and panel.curve is not None:
        # The drawn curve spans its own range and the observed statistic.
        cx = panel.curve[0]
        domain = (min(float(cx.min()), obs), max(float(cx.max()), obs))
    if direction in ("left", "right"):
        return _one_tail(panel, obs, direction, domain)
    if panel.method == "theoretical":
        second = theory_mirror(panel.theory, obs)
    else:
        second = mirror_obs_stat(panel.values, obs)
    left = _one_tail(panel, min(obs, second), "left", domain)
    right = _one_tail(panel, max(obs, second), "right", domain)
    if left.height:
        # infer nudges the left area's last point so the two areas do not touch
        # (x - 1e-5 * x). On a very narrow tail that can pass the point before
        # it; stop there, so x keeps running left to right.
        xs = left["x"].to_numpy().copy()
        i = int(np.argmax(xs))
        nudged = xs[i] - 1e-05 * xs[i]
        if i > 0:
            nudged = max(nudged, xs[i - 1])
        xs[i] = nudged
        left = left.with_columns(pl.Series("x", xs))
    return pl.concat([left, right])


def warn_right_tail(direction: str | None, theory: Theory | None) -> None:
    """R infer warns when an F or chi-square plot is shaded other than on the right."""
    if direction is not None and direction not in ("greater", "right"):
        if theory is not None and theory.name in ("F", "Chisq"):
            warnings.warn(
                f"{theory.short} usually corresponds to right-tailed tests. Proceed with caution.",
                UserWarning,
                stacklevel=4,
            )
