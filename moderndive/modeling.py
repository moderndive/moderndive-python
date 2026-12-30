"""Regression + summary helpers mirroring the R ``moderndive`` package.

Built on ``statsmodels`` (which, unlike scikit-learn, reports standard errors,
test statistics, p-values, and confidence intervals — the inferential output the
book teaches). Both ``ols()`` (linear) and ``glm()`` (e.g. logistic) fitted
models are supported. Inputs may be polars or pandas frames; outputs are polars.

- :func:`get_regression_table`  ~ ``broom::tidy`` + CIs
- :func:`get_regression_points` ~ ``broom::augment`` (fitted values + residuals)
- :func:`get_regression_summaries` ~ ``broom::glance``
- :func:`tidy_summary`          ~ per-variable summary statistics
"""

from __future__ import annotations

import re

import numpy as np
import polars as pl

from ._messaging import helpful_error

__all__ = [
    "get_regression_table",
    "get_regression_points",
    "get_regression_summaries",
    "tidy_summary",
    "count_missing",
]


def _to_pandas(data):
    if isinstance(data, pl.DataFrame):
        return data.to_pandas()
    return data


def _check_model(model) -> None:
    """Beginner-friendly guard: ``model`` must be a fitted statsmodels result."""
    if not (hasattr(model, "params") and hasattr(model, "model")):
        raise TypeError(
            helpful_error(
                f"Expected a fitted statsmodels model, got {type(model).__name__}.",
                'Fit one first, e.g. smf.ols("y ~ x", data).fit() or smf.glm(...).fit().',
            )
        )


def _is_glm(model) -> bool:
    """A fitted statsmodels GLM result (logistic, Poisson, …) exposes ``family``."""
    return hasattr(model, "family")


def _clean_term(term: str, delim: str = "-") -> str:
    """Turn patsy term labels into the names R moderndive uses.

    R's ``get_regression_table()`` joins a factor's name and level with ``-``;
    R ``infer``'s ``fit()`` joins them with nothing (pass ``delim=""``). A
    logical predictor is not a factor in R, so it keeps R's ``TRUE`` suffix.

    Examples:
        ``Intercept`` / ``const``             -> ``intercept``
        ``income[T.Lower middle income]``     -> ``income-Lower middle income``
        ``life_exp:income[T.High income]``    -> ``life_exp:income-High income``
        ``C(income, levels=[...])[T.High income]`` -> ``income-High income``
        ``smoker[T.True]``                    -> ``smokerTRUE``
    """
    if term == "const":  # the constant column from sm.add_constant (array API)
        return "intercept"
    term = term.replace("Intercept", "intercept")
    # Drop any C(col, ...) wrapper down to just the column name.
    term = re.sub(r"C\(\s*([A-Za-z_]\w*)[^)]*\)", r"\1", term)
    term = term.replace("[T.True]", "TRUE")
    # Turn a categorical level marker [T.level] into "<delim>level".
    return re.sub(r"\[T\.(.*?)\]", lambda m: f"{delim}{m.group(1)}", term)


def design_info(model):
    """The patsy ``DesignInfo`` of a formula fit, or ``None``.

    statsmodels 0.14 keeps it at ``model.data.design_info``; 0.15 moved it to
    ``model.data.model_spec``. Without it, the terms would silently keep
    statsmodels' order (categorical terms first), unlike R.
    """
    data = model.model.data
    for name in ("design_info", "model_spec"):
        info = getattr(data, name, None)
        if info is not None and hasattr(info, "term_slices"):
            return info
    return None


def _r_column_order(model) -> list[int] | None:
    """Positions of the coefficients in R's order, or ``None`` to keep them.

    patsy puts terms with only categorical factors before numeric ones; R's
    ``terms()`` keeps the formula order, with main effects before two-way
    interactions and so on. The intercept stays first.
    """
    if not _has_formula_frame(model):
        return None
    design = design_info(model)
    if design is None:  # pragma: no cover - formula fits always carry it
        return None
    from patsy import ModelDesc

    rhs = ModelDesc.from_formula(model.model.formula).rhs_termlist
    position = {term: i for i, term in enumerate(rhs)}
    ordered = sorted(
        design.term_slices.items(),
        key=lambda kv: (len(kv[0].factors), position.get(kv[0], len(rhs))),
    )
    return [i for _, sl in ordered for i in range(sl.start, sl.stop)]


def _fmm_spline(x: np.ndarray, y: np.ndarray, n_out: int) -> tuple[np.ndarray, np.ndarray]:
    """R's ``spline(x, y, n = n_out)`` with its default ``method = "fmm"``.

    A port of ``fmm_spline()`` and ``spline_eval()`` in R's
    ``src/library/stats/src/splines.c`` (Forsythe, Malcolm and Moler: the end
    conditions match a cubic through the four end points). ``x`` must be
    strictly increasing.
    """
    n = x.size
    xout = np.linspace(x[0], x[-1], n_out)
    if n < 3:
        slope = (y[1] - y[0]) / (x[1] - x[0])
        return xout, y[0] + slope * (xout - x[0])
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    d[0] = x[1] - x[0]
    c[1] = (y[1] - y[0]) / d[0]
    for i in range(1, n - 1):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[0] = -d[0]
    b[n - 1] = -d[n - 2]
    c[0] = c[n - 1] = 0.0
    if n > 3:
        c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0])
        c[n - 1] = c[n - 2] / (x[n - 1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
        c[0] = c[0] * d[0] * d[0] / (x[3] - x[0])
        c[n - 1] = -c[n - 1] * d[n - 2] * d[n - 2] / (x[n - 1] - x[n - 4])
    for i in range(1, n):
        t = d[i - 1] / b[i - 1]
        b[i] = b[i] - t * d[i - 1]
        c[i] = c[i] - t * c[i - 1]
    c[n - 1] = c[n - 1] / b[n - 1]
    for i in range(n - 2, -1, -1):
        c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
    b[n - 1] = (y[n - 1] - y[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2.0 * c[n - 1])
    for i in range(n - 1):
        b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2.0 * c[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n - 1] = 3.0 * c[n - 1]
    d[n - 1] = d[n - 2]
    idx = np.clip(np.searchsorted(x, xout, side="right") - 1, 0, n - 1)
    dx = xout - x[idx]
    return xout, y[idx] + dx * (b[idx] + dx * (c[idx] + dx * d[idx]))


def _approx(x: np.ndarray, y: np.ndarray, xout: np.ndarray) -> np.ndarray:
    """R's ``approx(x, y, xout)``: linear, ties averaged, NA outside the range."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    ux, inv = np.unique(xs, return_inverse=True)
    uy = np.bincount(inv, weights=ys) / np.bincount(inv)
    out = np.interp(xout, ux, uy)
    out[(xout < ux[0]) | (xout > ux[-1])] = np.nan
    return out


def _profile_conf_int(model, level: float) -> np.ndarray:
    """Profile-likelihood intervals for a GLM, as R's ``confint()`` gives them.

    A port of R's ``stats:::profile.glm`` and ``stats:::confint.profile.glm``.
    For each coefficient, R steps away from the estimate in steps of
    ``zmax / 5`` standard errors (at most 9 steps a side, ``alpha = (1 - level)
    / 4``), refits the model with that coefficient fixed, and records the signed
    root of the deviance increase over the dispersion. It then fits R's "fmm"
    spline through those points and reads off where it crosses
    ``qnorm((1 ± level) / 2)`` by linear interpolation. Doing the same steps
    gives R's numbers, not only the exact crossing (they differ in the fifth
    decimal place).
    """
    from scipy.stats import chi2, f

    glm = model.model
    exog = np.asarray(glm.exog, dtype=float)
    endog = np.asarray(glm.endog, dtype=float)
    offset = getattr(glm, "offset", None)
    base_offset = np.zeros_like(endog) if offset is None else np.asarray(offset, dtype=float)
    weights = getattr(glm, "freq_weights", None)
    prior = np.ones_like(endog) if weights is None else np.asarray(weights, dtype=float)
    params = np.asarray(model.params, dtype=float)
    bse = np.asarray(model.bse, dtype=float)
    dev0 = float(model.deviance)
    dispersion = float(model.scale)
    n_obs, n_par = exog.shape
    alpha = (1 - level) / 4
    fam = glm.family
    if _fixed_dispersion(model):
        zmax = float(np.sqrt(chi2.ppf(1 - alpha, 1)))
    else:
        zmax = float(np.sqrt(f.ppf(1 - alpha, 1, n_obs - n_par)))
    step_size = zmax / 5
    a = (1 - level) / 2
    cutoff = np.array([_norm_ppf(a), _norm_ppf(1 - a)])
    out = np.full((n_par, 2), np.nan)
    for j in range(n_par):
        others = np.delete(exog, j, axis=1)
        zs = [0.0]
        bs = [params[j]]
        for sgn in (-1, 1):
            step, z = 0, 0.0
            # R starts each direction from the full fit's linear predictor and
            # each refit from the one before (`etastart = LP`), with glm.fit's
            # own iterations; near separation or an invalid region, another
            # start or another fitter stops elsewhere and gives other numbers.
            lp = exog @ params + base_offset
            while (step := step + 1) < 10 and abs(z) < zmax:
                bi = params[j] + sgn * step * step_size * bse[j]
                off = base_offset + bi * exog[:, j]
                if others.shape[1] == 0:
                    dev = float(fam.deviance(endog, fam.link.inverse(off), freq_weights=weights))
                else:
                    dev, lp = _r_glm_fit(others, endog, prior, off, fam, lp)
                z = sgn * np.sqrt(max((dev - dev0) / dispersion, 0.0))
                zs.append(z)
                bs.append(bi)
        order = np.argsort(zs, kind="stable")
        bvals, zvals = np.asarray(bs)[order], np.asarray(zs)[order]
        # spline() sorts by x and averages tied x values
        ux, inv = np.unique(bvals, return_inverse=True)
        uz = np.bincount(inv, weights=zvals) / np.bincount(inv)
        sx, sy = _fmm_spline(ux, uz, 3 * ux.size)
        out[j] = _approx(sy, sx, cutoff)
    return out


def _valid_eta_mu(fam, eta: np.ndarray, mu: np.ndarray) -> bool:
    """R's ``family$valideta(eta) && family$validmu(mu)``. An inverse link's
    invalid eta (0, or below 0 for 1/mu^2) gives a mu that is not finite or not
    above 0, so the checks on mu cover it."""
    import statsmodels.api as sm

    if not (np.all(np.isfinite(eta)) and np.all(np.isfinite(mu))):
        return False
    if isinstance(fam, sm.families.Binomial):
        return bool(np.all((mu > 0) & (mu < 1)))
    if isinstance(fam, sm.families.Gaussian):
        return True
    return bool(np.all(mu > 0))


_EPS = float(np.finfo(float).eps)


def _r_linkinv_mu_eta(link, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``linkinv(eta)`` and ``mu.eta(eta)`` as R computes them. R's logit link
    thresholds eta at -30 and 30 (C_logit_linkinv, C_logit_mu_eta), so mu stays
    inside (0, 1); statsmodels' gives exactly 1 past about 37."""
    import statsmodels.api as sm

    if isinstance(link, sm.families.links.Logit):
        big = np.abs(eta) > 30
        tmp = np.where(eta < -30, _EPS, np.where(eta > 30, 1 / _EPS, np.exp(np.clip(eta, -30, 30))))
        mu = tmp / (1 + tmp)
        e = np.exp(np.clip(eta, -30, 30))
        return mu, np.where(big, _EPS, e / (1 + e) ** 2)
    mu = link.inverse(eta)
    return mu, 1.0 / link.deriv(mu)


def _r_glm_fit(
    x: np.ndarray,
    y: np.ndarray,
    prior: np.ndarray,
    offset: np.ndarray,
    fam,
    etastart: np.ndarray,
    epsilon: float = 1e-8,
    maxit: int = 25,
) -> tuple[float, np.ndarray]:
    """The deviance and linear predictor of R's ``glm.fit()`` started at ``etastart``.

    A port of its iterations: weighted least squares on the working response,
    step-halving back toward the last coefficients when the deviance is not
    finite or eta or mu leaves the family's valid region, and R's stopping rule
    ``|dev - devold| / (|dev| + 0.1) < epsilon`` within ``maxit`` iterations
    (``glm.control()`` defaults). Used for profile intervals only.
    """
    link = fam.link
    eta = np.asarray(etastart, dtype=float)
    mu, mu_eta = _r_linkinv_mu_eta(link, eta)
    devold = float(fam.deviance(y, mu, freq_weights=prior))
    coefold = None
    coef = None
    for _ in range(maxit):
        good = (prior > 0) & (mu_eta != 0)
        z = (eta - offset)[good] + (y - mu)[good] / mu_eta[good]
        w = np.sqrt(prior[good] * mu_eta[good] ** 2 / fam.variance(mu[good]))
        start = np.linalg.lstsq(x[good] * w[:, None], z * w, rcond=None)[0]
        eta = x @ start + offset
        mu, mu_eta = _r_linkinv_mu_eta(link, eta)
        dev = float(fam.deviance(y, mu, freq_weights=prior))
        halvings = 0
        while not (np.isfinite(dev) and _valid_eta_mu(fam, eta, mu)):
            if coefold is None or halvings == maxit:
                raise ValueError(
                    "No valid set of coefficients was found for a profile interval "
                    "(R: 'no valid set of coefficients has been found')."
                )
            halvings += 1
            start = (start + coefold) / 2
            eta = x @ start + offset
            mu, mu_eta = _r_linkinv_mu_eta(link, eta)
            dev = float(fam.deviance(y, mu, freq_weights=prior))
        if abs(dev - devold) / (abs(dev) + 0.1) < epsilon:
            coef = start
            break
        devold = dev
        coef = coefold = start
    return dev, x @ coef + offset


def _fixed_dispersion(model) -> bool:
    """Whether the GLM family fixes the dispersion at 1, as R's ``summary.glm``."""
    import statsmodels.api as sm

    fam = model.model.family
    return isinstance(
        fam, (sm.families.Binomial, sm.families.Poisson, sm.families.NegativeBinomial)
    )


def _norm_ppf(q: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(q))


def _term_names(model) -> list[str]:
    """Coefficient names for the table. Works for formula/pandas (``params`` is a
    Series with an index) and array-API numpy fits (``params`` is a bare array,
    so fall back to ``exog_names``)."""
    index = getattr(model.params, "index", None)
    return list(index) if index is not None else list(model.model.exog_names)


def _has_formula_frame(model) -> bool:
    """Whether the model carries the original data + formula (the formula API).

    True for ``smf.ols("y ~ x", data).fit()``; False for an array-API fit like
    ``sm.OLS(y, X).fit()``, which exposes only the design matrix.
    """
    frame = getattr(getattr(model.model, "data", None), "frame", None)
    return frame is not None and getattr(model.model, "formula", None) is not None


def _clean_name(expr: str) -> str:
    """Sanitize a transformed term into a tidy column name.

    ``np.log(mpg)`` -> ``log_mpg``; ``np.sqrt(price)`` -> ``sqrt_price``.
    """
    expr = expr.replace("np.", "")
    return re.sub(r"[^0-9A-Za-z]+", "_", expr).strip("_").lower()


def _outcome_info(model) -> tuple[str, str, bool]:
    """Resolve the outcome's tidy column name (and whether the LHS is transformed).

    An untransformed LHS like ``mpg`` keeps its name; a transformed LHS like
    ``np.log(mpg)`` becomes ``log_mpg`` (with ``log_mpg_hat`` for fitted values).
    """
    endog = model.model.endog_names
    if endog in model.model.data.frame.columns:
        return endog, f"{endog}_hat", False
    name = _clean_name(endog)
    return name, f"{name}_hat", True


def _predictor_vars(model) -> list[str]:
    """Original predictor variable names from the RHS, in formula order.

    For ``y ~ poly(hp, 2) + wt`` this returns ``["hp", "wt"]`` — the original
    columns, never the patsy basis/transform columns.
    """
    frame_cols = list(model.model.data.frame.columns)
    rhs = model.model.formula.split("~", 1)[1]
    ordered: list[str] = []
    for token in re.findall(r"[A-Za-z_]\w*", rhs):
        if token in frame_cols and token not in ordered:
            ordered.append(token)
    return ordered


def _intercept_only_term(term: str) -> str:
    """Map only the intercept term to ``intercept``; leave everything else raw."""
    return "intercept" if term in ("Intercept", "const") else term


def get_regression_table(
    model,
    digits: int = 3,
    conf_level: float = 0.95,
    exponentiate: bool = False,
    default_categorical_levels: bool = False,
) -> pl.DataFrame:
    """Tidy regression table: term, estimate, std_error, statistic, p_value, lower/upper_ci.

    ``model`` is a fitted ``statsmodels`` results object — either OLS
    (``smf.ols("y ~ x", data).fit()``) or GLM (``smf.glm(...).fit()``).

    For GLMs with a log or logit link, pass ``exponentiate=True`` to report the
    coefficient estimate and its confidence interval as rate / odds ratios
    (``std_error``, ``statistic``, and ``p_value`` stay on the model's link scale,
    matching ``broom::tidy``). GLM intervals are profile-likelihood intervals,
    as R's ``confint()`` gives them; OLS intervals use the t distribution.

    As in R, terms follow the formula order (main effects first, then
    interactions), and categorical-predictor terms join the variable and level
    with ``-`` (e.g. ``income[T.High income]`` → ``income-High income``). Pass
    ``default_categorical_levels=True`` to keep the raw statsmodels term names.
    """
    _check_model(model)
    if _is_glm(model):
        conf = _profile_conf_int(model, conf_level)
    else:
        conf = np.asarray(model.conf_int(alpha=1 - conf_level), dtype=float)
    estimate = np.asarray(model.params, dtype=float)
    lower, upper = conf[:, 0], conf[:, 1]
    if exponentiate:
        estimate, lower, upper = np.exp(estimate), np.exp(lower), np.exp(upper)
    name_fn = _intercept_only_term if default_categorical_levels else _clean_term
    p_value = np.asarray(model.pvalues, dtype=float)
    if _is_glm(model) and not _fixed_dispersion(model):
        # R's summary.glm uses a t test on the residual df when the dispersion
        # is estimated (gaussian, Gamma, inverse gaussian, quasi families).
        from scipy.stats import t as t_dist

        p_value = 2 * t_dist.sf(np.abs(np.asarray(model.tvalues, dtype=float)), model.df_resid)
    table = pl.DataFrame(
        {
            "term": [name_fn(t) for t in _term_names(model)],
            "estimate": estimate,
            "std_error": np.asarray(model.bse, dtype=float),
            "statistic": np.asarray(model.tvalues, dtype=float),
            "p_value": p_value,
            "lower_ci": lower,
            "upper_ci": upper,
        }
    )
    order = _r_column_order(model)
    if order is not None:
        table = table[order]
    numeric = [c for c in table.columns if c != "term"]
    return table.with_columns(pl.col(numeric).round(digits))


def get_regression_points(
    model, digits: int = 3, *, newdata=None, ID: str | None = None
) -> pl.DataFrame:
    """Fitted values + residuals per observation (~ ``broom::augment``).

    Columns: ``ID``, the outcome, each original predictor, ``<outcome>_hat``,
    ``residual``. In-formula transformations are handled gracefully: a
    transformed outcome (``np.log(mpg)``) is shown on the model's scale under a
    sanitized name (``log_mpg`` / ``log_mpg_hat``), and transformed predictors
    (``poly()``, ``scale()``, ``I()``) are shown as their original columns rather
    than leaking basis matrices. For GLMs, fitted values and residuals are on the
    response scale (e.g. probabilities for logistic regression).

    Pass ``newdata`` (a polars/pandas frame) to apply the model to new
    observations: predictions are returned, plus a ``residual`` if the outcome is
    present in ``newdata``. ``ID`` names a column to use as the identifier (placed
    first); without it, ``ID`` is ``1..n``.
    """
    _check_model(model)
    if newdata is not None:
        return _points_newdata(model, newdata, digits, ID)

    name, name_hat, out = (
        _points_columns_formula(model)
        if _has_formula_frame(model)
        else _points_columns_array(model)
    )
    fitted = np.asarray(model.fittedvalues, dtype=float)
    if _is_glm(model):
        residual = np.asarray(model.resid_response, dtype=float)
    else:
        residual = np.asarray(out[name], dtype=float) - fitted
    out[name_hat] = fitted
    out["residual"] = residual

    if ID is not None:
        out = {ID: _id_values(model, ID), **out}
    df = pl.DataFrame(out).drop_nulls()
    if ID is None:
        df = df.with_row_index("ID", offset=1).with_columns(pl.col("ID").cast(pl.Int64))
        df = df.select("ID", *[c for c in df.columns if c != "ID"])
    float_cols = [c for c, dt in df.schema.items() if dt.is_float()]
    return df.with_columns(pl.col(float_cols).round(digits))


def _id_values(model, ID: str):
    """Pull the ID column from the model's source frame (formula API only)."""
    if not _has_formula_frame(model):
        raise TypeError(
            helpful_error(
                f"ID={ID!r} needs a formula-API model so the source data is available.",
                'Refit with smf.ols("y ~ x", data).fit(), or pass newdata=.',
            )
        )
    frame = model.model.data.frame
    if ID not in frame.columns:
        raise ValueError(
            helpful_error(
                f"ID column {ID!r} is not in the model's data.",
                f"Available columns: {', '.join(map(str, frame.columns))}.",
            )
        )
    return np.asarray(frame[ID])


def _points_newdata(model, newdata, digits: int, ID: str | None) -> pl.DataFrame:
    """Apply ``model`` to ``newdata``: predictions (+ residual if outcome present)."""
    nd = _to_pandas(newdata)
    name, name_hat, _ = _outcome_info(model)
    pvars = _predictor_vars(model)
    missing = [c for c in pvars if c not in nd.columns]
    if missing:
        raise ValueError(
            helpful_error(
                f"newdata is missing predictor column(s): {', '.join(missing)}.",
                f"newdata has: {', '.join(map(str, nd.columns))}.",
            )
        )
    fitted = np.asarray(model.predict(nd), dtype=float)

    out = {}
    if ID is not None:
        if ID not in nd.columns:
            raise ValueError(
                helpful_error(
                    f"ID column {ID!r} is not in newdata.",
                    f"newdata has: {', '.join(map(str, nd.columns))}.",
                )
            )
        out[ID] = np.asarray(nd[ID])
    has_outcome = name in nd.columns
    if has_outcome:
        out[name] = np.asarray(nd[name])
    for predictor in pvars:
        out[predictor] = np.asarray(nd[predictor])
    out[name_hat] = fitted
    if has_outcome:
        out["residual"] = np.asarray(out[name], dtype=float) - fitted

    df = pl.DataFrame(out).drop_nulls()
    if ID is None:
        df = df.with_row_index("ID", offset=1).with_columns(pl.col("ID").cast(pl.Int64))
        df = df.select("ID", *[c for c in df.columns if c != "ID"])
    float_cols = [c for c, dt in df.schema.items() if dt.is_float()]
    return df.with_columns(pl.col(float_cols).round(digits))


def _points_columns_formula(model):
    """Outcome + original predictor columns for a formula-API model (transform-aware)."""
    frame = _to_pandas(model.model.data.frame)
    name, name_hat, transformed = _outcome_info(model)
    outcome_vals = (
        np.asarray(model.model.endog, dtype=float) if transformed else np.asarray(frame[name])
    )
    out = {name: outcome_vals}
    for predictor in _predictor_vars(model):
        out[predictor] = np.asarray(frame[predictor])
    return name, name_hat, out


def _points_columns_array(model):
    """Outcome + predictor columns for an array-API model (e.g. ``sm.OLS(y, X)``).

    There are no in-formula transforms here, so each non-constant design-matrix
    column is a predictor and the outcome is the endog array.
    """
    name = model.model.endog_names or "y"
    out = {name: np.asarray(model.model.endog, dtype=float)}
    exog = np.asarray(model.model.exog, dtype=float)
    for j, raw in enumerate(model.model.exog_names):
        if raw in ("const", "Intercept"):
            continue
        out[raw] = exog[:, j]
    return name, f"{name}_hat", out


def get_regression_summaries(model, digits: int = 3) -> pl.DataFrame:
    """Model-fit summaries as a tidy 1-row frame (~ ``broom::glance``).

    For an **OLS** model: ``r_squared``, ``adj_r_squared``, ``mse``, ``rmse``,
    ``sigma``, ``statistic`` (overall F), ``p_value``, ``df``, ``nobs``.

    For a **GLM** (no R² applies), in R's order: ``mse``, ``rmse``,
    ``null_deviance``, ``df_null``, ``log_lik``, ``aic``, ``bic``, ``deviance``,
    ``df_residual``, ``nobs``. ``mse``/``rmse`` use response-scale residuals.

    ``mse`` is the mean squared residual using ``n`` in the denominator (so
    ``rmse = sqrt(mse)``); for OLS ``sigma`` is the residual standard error
    using ``n - p`` — matching the R package. As in R, ``digits`` rounds every
    column except ``mse`` and ``rmse``.
    """
    _check_model(model)
    nobs = int(model.nobs)

    if _is_glm(model):
        res = np.asarray(model.resid_response, dtype=float)
        mse = float(np.mean(res**2))
        table = pl.DataFrame(
            {
                "mse": [mse],
                "rmse": [float(np.sqrt(mse))],
                "null_deviance": [float(model.null_deviance)],
                "df_null": [nobs - 1],
                "log_lik": [float(model.llf)],
                "aic": [float(model.aic)],
                "bic": [float(model.bic_llf)],
                "deviance": [float(model.deviance)],
                "df_residual": [int(model.df_resid)],
                "nobs": [nobs],
            }
        )
    else:
        mse = float(model.ssr) / nobs
        table = pl.DataFrame(
            {
                "r_squared": [float(model.rsquared)],
                "adj_r_squared": [float(model.rsquared_adj)],
                "mse": [mse],
                "rmse": [float(np.sqrt(mse))],
                "sigma": [float(np.sqrt(model.mse_resid))],
                "statistic": [float(model.fvalue)],
                "p_value": [float(model.f_pvalue)],
                "df": [int(model.df_model)],
                "nobs": [nobs],
            }
        )
    float_cols = [c for c, dt in table.schema.items() if dt.is_float() and c not in ("mse", "rmse")]
    return table.with_columns(pl.col(float_cols).round(digits))


def _summary_type(dtype) -> str | None:
    """R ``tidy_summary()``'s ``type`` for a column, or ``None`` to leave it out."""
    if dtype.is_numeric():
        return "numeric"
    if isinstance(dtype, pl.Enum | pl.Categorical):
        return "factor"
    if dtype == pl.Utf8:
        return "character"
    if dtype == pl.Boolean:
        return "logical"
    return None  # dates and other types: R leaves them out


def _level_counts(series: pl.Series) -> list[tuple[str | None, int]]:
    """Counts per level in R's ``dplyr::count()`` order (factor order, then NA)."""
    counts = series.value_counts()
    name = series.name
    lookup = {row[name]: row["count"] for row in counts.iter_rows(named=True)}
    if isinstance(series.dtype, pl.Enum):
        levels = list(series.dtype.categories)
        keys = [lv for lv in levels if lv in lookup]
    else:
        keys = sorted(k for k in lookup if k is not None)
    if None in lookup:
        keys.append(None)
    return [
        (None if k is None else str(k).upper() if isinstance(k, bool) else str(k), lookup[k])
        for k in keys
    ]


def tidy_summary(
    data,
    columns: list[str] | None = None,
    digits: int | None = None,
    interpolation: str = "linear",
) -> pl.DataFrame:
    """Per-variable summary statistics for the selected columns.

    Mirrors R ``moderndive::tidy_summary()``: columns ``column, n, group, type,
    min, Q1, mean, median, Q3, max, sd``. Numeric columns come first, one row
    each, with the five-number summary, mean, and sd. Then each categorical
    column (``type`` ``"factor"`` for an Enum or Categorical, ``"character"``
    for text, ``"logical"`` for booleans) gives one row per level, with the
    level in ``group`` and its count in ``n``. Columns of other types, such as
    dates, are left out, as in R.

    The quartiles use R's ``quantile()`` type 7 (``interpolation="linear"``);
    pass any other polars quantile method to change that. ``digits`` rounds the
    numeric results; the default ``None`` leaves them unrounded, as R does.
    Missing values are dropped before the numeric summaries are computed
    (in R, pass ``na.rm = TRUE`` for that).
    """
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    if df.height == 0:
        raise ValueError("The input `data` must have at least one row.")
    columns = columns or df.columns

    def _r(x: float) -> float:
        return x if digits is None else round(x, digits)

    numeric_rows, categorical_rows = [], []
    for col in columns:
        series = df[col]
        kind = _summary_type(series.dtype)
        if kind is None:
            continue
        empty = {k: None for k in ("min", "Q1", "mean", "median", "Q3", "max", "sd")}
        if kind == "numeric":
            s = series.drop_nulls().cast(pl.Float64)
            if s.len() == 0:
                # R stops too (quantile() of only missing values).
                raise ValueError(f"Column `{col}` has only missing values, so it has no summary.")
            sd = s.std()  # None for one value: R's sd() gives NA
            numeric_rows.append(
                {
                    "column": col,
                    "n": int(s.len()),
                    "group": None,
                    "type": kind,
                    "min": _r(float(s.min())),
                    "Q1": _r(float(s.quantile(0.25, interpolation=interpolation))),
                    "mean": _r(float(s.mean())),
                    "median": _r(float(s.median())),
                    "Q3": _r(float(s.quantile(0.75, interpolation=interpolation))),
                    "max": _r(float(s.max())),
                    "sd": None if sd is None else _r(float(sd)),
                }
            )
            continue
        for level, count in _level_counts(series):
            categorical_rows.append(
                {"column": col, "n": count, "group": level, "type": kind, **empty}
            )
    rows = numeric_rows + categorical_rows

    schema = {
        "column": pl.Utf8,
        "n": pl.Int64,
        "group": pl.Utf8,
        "type": pl.Utf8,
        "min": pl.Float64,
        "Q1": pl.Float64,
        "mean": pl.Float64,
        "median": pl.Float64,
        "Q3": pl.Float64,
        "max": pl.Float64,
        "sd": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def count_missing(data, columns: list[str] | None = None) -> pl.DataFrame:
    """Count missing (``null``) values in each column.

    A beginner-friendly alternative to ``df.select(pl.all().is_null().sum())``:
    it returns a tidy two-column data frame with one row per column
    (``column``, ``n_missing``), sorted from most to fewest missing values so the
    columns needing attention surface first.

    Parameters
    ----------
    data:
        A polars (or pandas) data frame.
    columns:
        Optional list of column names to check; defaults to every column.
    """
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    columns = columns or df.columns
    return pl.DataFrame(
        {
            "column": columns,
            "n_missing": [int(df[col].null_count()) for col in columns],
        },
        schema={"column": pl.Utf8, "n_missing": pl.Int64},
    ).sort("n_missing", descending=True)
