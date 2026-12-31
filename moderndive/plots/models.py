"""Regression-model plotting helpers ported from the R ``moderndive`` package.

- :func:`gg_parallel_slopes`  ~ ``moderndive::gg_parallel_slopes`` (scatter + parallel lines)
- :func:`geom_parallel_slopes` ~ ``moderndive::geom_parallel_slopes`` (plotnine layer)
- :func:`gg_categorical_model` ~ ``moderndive::geom_categorical_model`` (categorical predictor)
- :func:`plot_3d_regression` ~ ``moderndive::plot_3d_regression`` (3D scatter + plane)

The non-plotly backend is plotnine. All functions accept polars or pandas frames.
``gg_*`` return a figure (plotly ``go.Figure`` or plotnine ``ggplot``);
``geom_parallel_slopes`` returns plotnine layers to add to a ``ggplot`` with ``+``.
"""

from __future__ import annotations

import re
import warnings

import polars as pl

from .._messaging import check_columns, check_data_frame, helpful_error, inform

# Qualitative palette (matches plotly's default) so plotnine/plotly look alike.
_PALETTE = [
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
]


def _resolve_engine(engine: str) -> str:
    if engine not in ("plotly", "plotnine"):
        raise ValueError(f"engine must be 'plotly' or 'plotnine', got {engine!r}")
    return engine


# ggplot2 geom_smooth() defaults, which R moderndive's model geoms use.
_BAND_FILL = "#999999"  # "grey60"
_BAND_ALPHA = 0.4
_SMOOTH_COLOR = "#3366FF"
_SMOOTH_MM = 1.0  # line width in millimeters (plotnine)
_SMOOTH_PX = _SMOOTH_MM * 72.27 / 25.4  # the same width in CSS pixels (plotly)


def _levels(df_column) -> list[str]:
    """Level order of a grouping column: R factor order (enum order, else sorted)."""
    dtype = df_column.dtype
    if isinstance(dtype, pl.Enum):
        return [str(v) for v in dtype.categories.to_list() if v in set(df_column.cast(pl.String))]
    return sorted(df_column.cast(pl.String).unique().to_list())


def _prepare(data, columns, categorical, fn_name="this plot", numeric=()):
    data = check_data_frame(data, fn_name)
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    for arg, col in zip(("response", "explanatory", "by"), columns, strict=False):
        if not isinstance(col, str):
            raise TypeError(
                helpful_error(
                    f"`{arg}` must be one column name as a string, not a {type(col).__name__}.",
                    f'For example {fn_name}(df, response="score", explanatory="age"...).',
                )
            )
    check_columns(df, columns)
    text = [c for c in numeric if not df.schema[c].is_numeric()]
    if text:
        raise ValueError(
            helpful_error(
                f"{fn_name}() needs numbers in {', '.join(f'`{c}`' for c in text)}, which "
                f"{'holds' if len(text) == 1 else 'hold'} text.",
                "The response (and, for parallel slopes, the explanatory variable) must be numeric; "
                "the grouping variable is the text one.",
            )
        )
    if df.schema[categorical].is_numeric():
        n_values = df[categorical].n_unique()
        if n_values > 10:
            inform(
                f"`{categorical}` is numeric with {n_values} values, so {fn_name}() treats "
                "each value as its own group.",
                "Group by a categorical column instead, or for two numeric explanatory "
                'variables use plot_3d_regression(df, "y ~ x1 + x2").',
            )
    df = df.select(columns).drop_nulls()
    levels = _levels(df[categorical])
    pdf = df.to_pandas()
    pdf[categorical] = pdf[categorical].astype(str)
    return pdf, levels


def _model_rhs(formula: str, response: str, explanatory: str) -> tuple[str, str]:
    """Turn a ggplot-style ``"y ~ f(x)"`` into patsy sides on the real columns."""
    if "~" not in formula:
        raise ValueError("formula must look like 'y ~ x', e.g. 'y ~ x + I(x**2)'")
    lhs, rhs = (side.strip() for side in formula.split("~", 1))
    lhs = re.sub(r"\by\b", f"Q('{response}')", lhs)
    rhs = re.sub(r"\bx\b", f"Q('{explanatory}')", rhs)
    return lhs, rhs


def _parallel_slopes_bands(
    pdf, response, explanatory, by, levels, *, level=0.95, n=100, fullrange=False, formula="y ~ x"
):
    """Fitted lines and confidence bands of ``response ~ explanatory + by``.

    A port of R moderndive's ``StatParallelSlopes``: one model with a common
    slope and one intercept per level of ``by``; each group's line runs over that
    group's own x range (or the whole x range with ``fullrange=True``) at ``n``
    points, with a ``level`` confidence band for the mean response. ``formula``
    is written in ``y`` and ``x`` as in ggplot2 (``"y ~ x + I(x**2)"`` for a
    curve); the grouping term is added to it, as R does.
    """
    import numpy as np
    import pandas as pd
    import statsmodels.formula.api as smf

    if len(levels) < 2:
        warnings.warn(
            "`geom_parallel_slopes()` didn't receive a grouping variable with more than one "
            "unique value. Make sure you supply one. Basic model is fitted.",
            UserWarning,
            stacklevel=3,
        )
    lhs, rhs = _model_rhs(formula, response, explanatory)
    if len(levels) >= 2:
        rhs = f"{rhs} + C(Q('{by}'))"
    model = smf.ols(f"{lhs} ~ {rhs}", data=pdf).fit()
    frames = []
    for lvl in levels:
        group = pdf[pdf[by] == lvl]
        source = pdf if fullrange else group
        lo, hi = float(source[explanatory].min()), float(source[explanatory].max())
        new = pd.DataFrame({explanatory: np.linspace(lo, hi, n), by: lvl})
        pred = model.get_prediction(new).summary_frame(alpha=1 - level)
        frames.append(
            pd.DataFrame(
                {
                    explanatory: new[explanatory].to_numpy(),
                    response: pred["mean"].to_numpy(),
                    "md_ymin": pred["mean_ci_lower"].to_numpy(),
                    "md_ymax": pred["mean_ci_upper"].to_numpy(),
                    by: lvl,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _band_trace(go, x, lower, upper):
    """A filled band between two curves (plotly)."""
    import numpy as np

    return go.Scatter(
        x=np.concatenate([x, x[::-1]]),
        y=np.concatenate([upper, lower[::-1]]),
        fill="toself",
        fillcolor=f"rgba(153, 153, 153, {_BAND_ALPHA})",
        line={"width": 0},
        hoverinfo="skip",
        showlegend=False,
    )


def gg_parallel_slopes(
    data,
    response: str | None = None,
    explanatory: str | None = None,
    by: str | None = None,
    *,
    alpha: float = 1.0,
    se: bool = False,
    level: float = 0.95,
    engine: str = "plotly",
    y: str | None = None,
    num_x: str | None = None,
    cat_x: str | None = None,
):
    """Scatterplot with a parallel-slopes regression model overlaid.

    Fits ``response ~ explanatory + by`` (one common slope, a separate intercept
    per level of ``by``) and draws one fitted line per group over that group's
    range of ``explanatory``, as R ``moderndive::gg_parallel_slopes()`` does.
    R's argument names also work: ``y`` (response), ``num_x`` (numeric
    explanatory), and ``cat_x`` (categorical explanatory).
    ``alpha`` sets the point transparency (0–1), useful when points overlap.
    ``se=True`` adds a ``level`` confidence band around each line, as R's
    ``geom_parallel_slopes()`` draws by default.
    """
    response, explanatory, by = _r_names(response, y, explanatory, num_x, by, cat_x)
    engine = _resolve_engine(engine)
    pdf, levels = _prepare(
        data, [response, explanatory, by], by, "gg_parallel_slopes", numeric=(response, explanatory)
    )
    bands = _parallel_slopes_bands(pdf, response, explanatory, by, levels, level=level)

    if engine == "plotly":
        import plotly.express as px
        import plotly.graph_objects as go

        fig = px.scatter(
            pdf,
            x=explanatory,
            y=response,
            color=by,
            opacity=alpha,
            category_orders={by: levels},
            color_discrete_sequence=_PALETTE,
        )
        for i, lvl in enumerate(levels):
            part = bands[bands[by] == lvl]
            x = part[explanatory].to_numpy()
            if se:
                fig.add_trace(
                    _band_trace(go, x, part["md_ymin"].to_numpy(), part["md_ymax"].to_numpy())
                )
            fig.add_scatter(
                x=x,
                y=part[response].to_numpy(),
                mode="lines",
                line={"color": _PALETTE[i % len(_PALETTE)], "width": _SMOOTH_PX},
                name=f"{lvl} fit",
                showlegend=False,
            )
        fig.update_layout(template="plotly_white")
        return fig

    from plotnine import aes, geom_point, ggplot, theme_light

    return (
        ggplot(pdf, aes(x=explanatory, y=response, color=by))
        + geom_point(alpha=alpha)
        + geom_parallel_slopes(pdf, response, explanatory, by, se=se, level=level)
        + theme_light()
    )


def _r_names(response, y, explanatory, num_x, by, cat_x):
    """Accept R's ``y``/``num_x``/``cat_x`` names for the three variables."""
    out = []
    for py_name, py_val, r_name, r_val in (
        ("response", response, "y", y),
        ("explanatory", explanatory, "num_x", num_x),
        ("by", by, "cat_x", cat_x),
    ):
        if py_val is not None and r_val is not None:
            raise TypeError(f"Pass {py_name}= or {r_name}=, not both.")
        if py_val is None and r_val is None:
            raise TypeError(f"Missing the {py_name}= (R: {r_name}=) variable.")
        out.append(py_val if py_val is not None else r_val)
    return tuple(out)


def geom_parallel_slopes(
    data,
    response: str,
    explanatory: str,
    by: str,
    color: str | None = None,
    *,
    se: bool = True,
    formula: str = "y ~ x",
    level: float = 0.95,
    n: int = 100,
    fullrange: bool = False,
):
    """plotnine layer(s) drawing the parallel-slopes fitted lines.

    Mirrors R ``moderndive::geom_parallel_slopes()``: one line per level of
    ``by`` over that group's x range (``fullrange=True`` for the whole range),
    evaluated at ``n`` points, with a ``level`` confidence band (``se=True``, the
    default, in R's gray). ``formula`` is written in ``y`` and ``x`` as in R
    (``"y ~ x + I(x**2)"`` draws parallel curves); the grouping term is added to
    it. Add to a ``ggplot`` with ``+`` (plotnine-only; for a plotly version call
    :func:`gg_parallel_slopes` with ``engine="plotly"``).
    """
    from plotnine import aes, geom_line, geom_ribbon

    pdf, levels = _prepare(
        data,
        [response, explanatory, by],
        by,
        "geom_parallel_slopes",
        numeric=(response, explanatory),
    )
    bands = _parallel_slopes_bands(
        pdf,
        response,
        explanatory,
        by,
        levels,
        level=level,
        n=n,
        fullrange=fullrange,
        formula=formula,
    )
    layers = []
    if se:
        layers.append(
            geom_ribbon(
                aes(x=explanatory, ymin="md_ymin", ymax="md_ymax", group=by),
                data=bands,
                fill=_BAND_FILL,
                alpha=_BAND_ALPHA,
                inherit_aes=False,
            )
        )
    if color is None:
        layers.append(
            geom_line(aes(x=explanatory, y=response, color=by), data=bands, size=_SMOOTH_MM)
        )
    else:
        layers.append(
            geom_line(
                aes(x=explanatory, y=response, group=by), data=bands, color=color, size=_SMOOTH_MM
            )
        )
    return layers


def _categorical_bands(pdf, response, explanatory, levels, level):
    """Each level's fitted mean and ``level`` confidence interval from
    ``response ~ explanatory`` (a port of R moderndive's ``StatCategoricalModel``)."""
    import pandas as pd
    import statsmodels.formula.api as smf

    model = smf.ols(f"Q('{response}') ~ C(Q('{explanatory}'))", data=pdf).fit()
    pred = model.get_prediction(pd.DataFrame({explanatory: levels})).summary_frame(alpha=1 - level)
    return pd.DataFrame(
        {
            "md_pos": range(1, len(levels) + 1),
            "md_y": pred["mean"].to_numpy(),
            "md_ymin": pred["mean_ci_lower"].to_numpy(),
            "md_ymax": pred["mean_ci_upper"].to_numpy(),
            "md_dashed": [i > 0 for i in range(len(levels))],
        }
    )


def gg_categorical_model(
    data,
    response: str,
    explanatory: str,
    *,
    se: bool = True,
    level: float = 0.95,
    engine: str = "plotly",
):
    """Regression with one categorical predictor (~ ``geom_categorical_model``).

    Fits ``response ~ explanatory``; each category's fitted value is its group
    mean. As in R ``moderndive::geom_categorical_model()``, the plot shows the
    data points and, over each category, a horizontal line at the fitted mean
    with a ``level`` confidence band (``se=True``). The first category's line
    is solid and the others are dashed, which marks the baseline level.
    """
    engine = _resolve_engine(engine)
    pdf, levels = _prepare(
        data, [response, explanatory], explanatory, "gg_categorical_model", numeric=(response,)
    )
    fit = _categorical_bands(pdf, response, explanatory, levels, level)

    if engine == "plotly":
        import plotly.express as px

        fig = px.scatter(
            pdf,
            x=explanatory,
            y=response,
            category_orders={explanatory: levels},
            color_discrete_sequence=["black"],
        )
        for i, row in enumerate(fit.itertuples()):
            if se:
                fig.add_shape(
                    type="rect",
                    x0=i - 0.5,
                    x1=i + 0.5,
                    y0=row.md_ymin,
                    y1=row.md_ymax,
                    fillcolor=_BAND_FILL,
                    opacity=_BAND_ALPHA,
                    line_width=0,
                )
            fig.add_shape(
                type="line",
                x0=i - 0.5,
                x1=i + 0.5,
                y0=row.md_y,
                y1=row.md_y,
                line={
                    "color": _SMOOTH_COLOR,
                    "width": _SMOOTH_PX,
                    "dash": "dash" if row.md_dashed else "solid",
                },
            )
        fig.update_layout(template="plotly_white")
        return fig

    from plotnine import (
        aes,
        geom_point,
        geom_rect,
        geom_segment,
        ggplot,
        scale_linetype_identity,
        scale_x_continuous,
        theme_light,
    )

    pdf["md_pos"] = pdf[explanatory].map({lvl: i + 1 for i, lvl in enumerate(levels)})
    fit["md_linetype"] = ["dashed" if d else "solid" for d in fit["md_dashed"]]
    gg = ggplot(pdf, aes(x="md_pos", y=response)) + geom_point()
    if se:
        gg += geom_rect(
            aes(xmin="md_pos - 0.5", xmax="md_pos + 0.5", ymin="md_ymin", ymax="md_ymax"),
            data=fit,
            fill=_BAND_FILL,
            alpha=_BAND_ALPHA,
            inherit_aes=False,
        )
    return (
        gg
        + geom_segment(
            aes(
                x="md_pos - 0.5", xend="md_pos + 0.5", y="md_y", yend="md_y", linetype="md_linetype"
            ),
            data=fit,
            color=_SMOOTH_COLOR,
            size=_SMOOTH_MM,
            inherit_aes=False,
        )
        + scale_linetype_identity()
        # A discrete axis in ggplot2 adds 0.6 of a category on each side.
        + scale_x_continuous(
            name=explanatory, breaks=list(range(1, len(levels) + 1)), labels=levels, expand=(0, 0.6)
        )
        + theme_light()
    )


# R-parity alias: R's helper is named geom_categorical_model(); expose both names.
geom_categorical_model = gg_categorical_model


_IDENTIFIER = re.compile(r"^[A-Za-z_]\w*$")


def plot_3d_regression(data, formula: str, n: int = 25):
    """Interactive 3D scatterplot with a fitted regression plane.

    Mirrors ``moderndive::plot_3d_regression``. Pass a formula ``z ~ x + y`` —
    one numeric outcome and exactly two numeric predictors — and get a plotly
    ``go.Figure`` with the data points and the fitted ``lm`` plane.

    In-formula transformations (e.g. ``log(z) ~ x + y``) are **not** supported,
    since the plane and the raw points would be on different scales; transform
    the columns of ``data`` first and pass plain names. ``n`` sets the plane's
    grid resolution per axis.
    """
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import statsmodels.formula.api as smf

    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    if not isinstance(n, int) or n < 2:
        raise ValueError(
            helpful_error(f"`n` must be an integer ≥ 2, got {n!r}.", "Try n=25 (the default).")
        )
    if "~" not in formula:
        raise ValueError(
            helpful_error(
                f"formula must look like 'z ~ x + y', got {formula!r}.",
                "Put the outcome on the left of ~ and exactly two predictors on the right.",
            )
        )
    lhs, rhs = (part.strip() for part in formula.split("~", 1))
    predictors = [v.strip() for v in rhs.split("+") if v.strip()]
    if not _IDENTIFIER.match(lhs) or not all(_IDENTIFIER.match(p) for p in predictors):
        raise ValueError(
            helpful_error(
                "plot_3d_regression() does not support in-formula transformations "
                "(e.g. 'log(z) ~ x + y').",
                "Transform the columns of `data` first, then pass plain names like 'z ~ x + y'.",
            )
        )
    if len(predictors) != 2:
        raise ValueError(
            helpful_error(
                f"The right-hand side must name exactly two predictors (got {len(predictors)}).",
                "Use a formula like 'z ~ x + y'.",
            )
        )
    missing = [c for c in [lhs, *predictors] if c not in df.columns]
    if missing:
        raise ValueError(
            helpful_error(
                f"Column(s) not found in the data: {', '.join(missing)}.",
                f"Available columns: {', '.join(df.columns)}.",
            )
        )
    for var in [lhs, *predictors]:
        if not df.schema[var].is_numeric():
            raise ValueError(
                helpful_error(
                    f"`{var}` must be numeric — a regression plane needs three continuous "
                    "variables.",
                    "For a categorical predictor, see gg_categorical_model().",
                )
            )

    x_var, y_var = predictors
    pdf = df.select(lhs, x_var, y_var).drop_nulls().to_pandas()
    model = smf.ols(f"{lhs} ~ {x_var} + {y_var}", data=pdf).fit()

    x_seq = np.linspace(pdf[x_var].min(), pdf[x_var].max(), n)
    y_seq = np.linspace(pdf[y_var].min(), pdf[y_var].max(), n)
    grid_x, grid_y = np.meshgrid(x_seq, y_seq)
    grid = pd.DataFrame({x_var: grid_x.ravel(), y_var: grid_y.ravel()})
    z_pred = np.asarray(model.predict(grid)).reshape(grid_x.shape)

    fig = go.Figure(
        go.Scatter3d(
            x=pdf[x_var],
            y=pdf[y_var],
            z=pdf[lhs],
            mode="markers",
            marker={"size": 4},
            name="data",
        )
    )
    fig.add_surface(
        x=x_seq, y=y_seq, z=z_pred, opacity=0.6, showscale=False, name="regression plane"
    )
    fig.update_layout(
        template="plotly_white",
        scene={"xaxis_title": x_var, "yaxis_title": y_var, "zaxis_title": lhs},
    )
    return fig
