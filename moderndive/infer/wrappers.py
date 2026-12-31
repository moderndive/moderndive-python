"""Tidy theory-based test wrappers, mirroring R ``infer``.

``t_test()``, ``prop_test()``, ``chisq_test()`` and the statistic-only
``t_stat()`` / ``chisq_stat()``. Each accepts a polars DataFrame plus either a
``formula="y ~ x"`` or ``response=``/``explanatory=`` columns, and returns a
small polars DataFrame of results (built on :mod:`scipy.stats`). The columns,
their order, and the ``alternative`` labels follow R ``infer``.
"""

from __future__ import annotations

import warnings

import numpy as np
import polars as pl

from .._messaging import check_columns, check_data_frame, helpful_error, inform, looks_like_percent
from .core import _levels, _parse_formula

_GREATER = {"greater", "right"}
_LESS = {"less", "left"}
_TWO = {"two-sided", "two_sided", "two sided", "two.sided"}


def _resolve(formula, response, explanatory):
    if formula is not None:
        return _parse_formula(formula)
    return response, explanatory


def _frame(data, fn_name: str = "this test") -> pl.DataFrame:
    data = check_data_frame(data, fn_name)
    return data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)


def _prepare(fn_name: str, data, formula, response, explanatory):
    """The data as polars plus the response and explanatory names, checked:
    a data frame, a response given, and every name a column (with hints)."""
    data = _frame(data, fn_name)
    if formula is not None and not isinstance(formula, str):
        raise TypeError(
            helpful_error(
                f"`formula` must be a string, not a {type(formula).__name__}.",
                'Put quotes around it: formula="score ~ gender".',
            )
        )
    resp, expl = _resolve(formula, response, explanatory)
    if resp is None:
        raise ValueError(
            helpful_error(
                f"{fn_name}() needs a `response` or a `formula`.",
                f'For example {fn_name}(df, response="score") or {fn_name}(df, formula="score ~ gender").',
            )
        )
    check_columns(data, [c for c in (resp, expl) if c is not None])
    return data, resp, expl


def _check_number(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(
            helpful_error(
                f"`{name}` must be a number, not a {type(value).__name__} ({value!r}).",
                f'Leave out the quotes: {name}=4, not {name}="4".',
            )
        )


def _alternative(alternative: str) -> tuple[str, str]:
    """``(label, scipy_name)``: R reports a two-sided test as ``"two.sided"``."""
    if alternative in _TWO:
        return "two.sided", "two-sided"
    if alternative in _GREATER:
        return "greater", "greater"
    if alternative in _LESS:
        return "less", "less"
    raise ValueError(
        helpful_error(
            'alternative must be "two-sided", "greater", or "less"',
            f'It was {alternative!r}. Match the alternative hypothesis: "greater" for a mean above mu.',
        )
    )


def _warn_small_expected(expected) -> None:
    """R's ``prop.test``/``chisq.test`` warning when an expected count is below 5."""
    if np.any(np.asarray(expected, dtype=float) < 5):
        warnings.warn("Chi-squared approximation may be incorrect", UserWarning, stacklevel=3)


def _default_order(sub: pl.DataFrame, expl: str, order):
    """R infer's ``check_order(in_calculate = FALSE)`` for the test wrappers."""
    levels = _levels(sub[expl])
    if order is None:
        if len(levels) != 2:
            raise ValueError(
                helpful_error(
                    f"{expl!r} needs exactly two levels for this test; it has {len(levels)}.",
                    f'Keep two groups first, for example df.filter(pl.col("{expl}").is_in([...]))'
                    ", or pass order=(level1, level2).",
                )
            )
        a, b = str(levels[0]), str(levels[1])
        warnings.warn(
            "The statistic is based on a difference or ratio; by default, for "
            f'difference-based statistics, the explanatory variable is subtracted in the order "{a}" - '
            f'"{b}", or divided in the order "{a}" / "{b}" for ratio-based statistics. To '
            f'specify this order yourself, supply `order=("{a}", "{b}")`.',
            UserWarning,
            stacklevel=3,
        )
        return levels[0], levels[1]
    order = tuple(order)
    if len(order) != 2:
        raise ValueError(
            helpful_error(
                "`order` is expecting only two entries.",
                f'Name both groups, first minus second: order=("{levels[0]}", "{levels[-1]}").',
            )
        )
    for level in order:
        if level not in levels:
            shown = ", ".join(repr(lv) for lv in levels[:10])
            raise ValueError(
                helpful_error(
                    f"{level} is not a level of the explanatory variable.",
                    f"The levels of `{expl}` are {shown}; capital letters count.",
                )
            )
    return order


def t_test(
    data: pl.DataFrame,
    *,
    formula: str | None = None,
    response: str | None = None,
    explanatory: str | None = None,
    order: tuple[object, object] | None = None,
    alternative: str = "two-sided",
    mu: float = 0.0,
    conf_int: bool = True,
    conf_level: float = 0.95,
) -> pl.DataFrame:
    """One-sample or two-sample (Welch) t-test, tidy output, as R ``infer::t_test()``.

    Columns: ``statistic``, ``t_df``, ``p_value``, ``alternative``,
    ``estimate``, and with ``conf_int=True`` the ``lower_ci``/``upper_ci`` of a
    ``conf_level`` interval (one-sided for a one-sided ``alternative``, as in R).
    For two samples, ``estimate`` is the difference in means in ``order``; with
    no ``order`` the explanatory variable's level order is used, with R's
    warning.
    """
    from scipy import stats

    _check_conf_level(conf_level)
    label, alt = _alternative(alternative)
    _check_number(mu, "mu")
    data, resp, expl = _prepare("t_test", data, formula, response, explanatory)
    if not data.schema[resp].is_numeric():
        raise ValueError(
            helpful_error(
                f"t_test() needs a numeric response, and `{resp}` holds text.",
                'Put the numeric variable on the left of ~: formula="score ~ gender".',
                f"For a proportion of `{resp}`, use prop_test().",
            )
        )
    if expl is None:
        x = data[resp].drop_nulls().to_numpy().astype(float)
        if x.size < 2:
            raise ValueError("not enough 'x' observations")  # R's t.test() error
        res = stats.ttest_1samp(x, popmean=mu, alternative=alt)
        estimate = float(x.mean())
    else:
        sub = data.select(resp, expl).drop_nulls()
        g1, g2 = _default_order(sub, expl, order)
        a = sub.filter(pl.col(expl) == g1)[resp].to_numpy().astype(float)
        b = sub.filter(pl.col(expl) == g2)[resp].to_numpy().astype(float)
        for values, which in ((a, "x"), (b, "y")):
            if values.size < 2:
                raise ValueError(f"not enough '{which}' observations")  # R's t.test() error
        # R's two-sample t.test tests the difference in means against `mu`.
        res = stats.ttest_ind(a - mu, b, equal_var=False, alternative=alt)
        estimate = float(a.mean() - b.mean())
    out = {
        "statistic": [float(res.statistic)],
        "t_df": [float(res.df)],
        "p_value": [float(res.pvalue)],
        "alternative": [label],
        "estimate": [estimate],
    }
    if conf_int:
        ci = res.confidence_interval(conf_level)
        shift = mu if expl is not None else 0.0
        out["lower_ci"] = [float(ci.low) + shift]
        out["upper_ci"] = [float(ci.high) + shift]
    return pl.DataFrame(out)


def _check_conf_level(conf_level) -> None:
    """R infer's ``check_conf_level()``."""
    if not (np.isscalar(conf_level) and 0 < conf_level < 1):
        raise ValueError("The `conf_level` argument must be a number between 0 and 1.")


def t_stat(data: pl.DataFrame, **kwargs) -> float:
    """The t statistic only (see :func:`t_test`)."""
    if "conf_level" in kwargs:  # R checks it here too, though t_stat() has no interval
        _check_conf_level(kwargs.pop("conf_level"))
    kwargs.pop("conf_int", None)
    return float(t_test(data, **kwargs)["statistic"][0])


def _wilson_cc(x: int, n: int, conf_level: float, correct: bool, alt: str) -> tuple[float, float]:
    """R ``prop.test``'s interval for one proportion (Wilson score, with Yates'
    correction when ``correct``); one-sided for a one-sided ``alt``."""
    from scipy import stats

    one_sided = alt != "two-sided"
    z = float(stats.norm.ppf(conf_level if one_sided else (1 + conf_level) / 2))
    phat = x / n
    # R: YATES <- min(0.5, abs(x - n * p)) with the null p = 0.5 (the interval is
    # reported only when no `p` is given)
    yates = min(0.5, abs(x - n * 0.5)) if correct else 0.0
    z2 = z**2

    def bound(sign: int) -> float:
        cc = yates * sign
        p_c = phat + cc / n
        if (sign < 0 and p_c <= 0) or (sign > 0 and p_c >= 1):
            return 0.0 if sign < 0 else 1.0
        centre = p_c + z2 / (2 * n)
        half = z * np.sqrt(p_c * (1 - p_c) / n + z2 / (4 * n**2))
        return float((centre + sign * half) / (1 + z2 / n))

    lower, upper = bound(-1), bound(1)
    if alt == "greater":
        return lower, 1.0
    if alt == "less":
        return 0.0, upper
    return lower, upper


def prop_test(
    data: pl.DataFrame,
    *,
    formula: str | None = None,
    response: str | None = None,
    explanatory: str | None = None,
    success: object | None = None,
    order: tuple[object, object] | None = None,
    p: float | None = None,
    alternative: str = "two-sided",
    z: bool = False,
    correct: bool | None = None,
    conf_int: bool = True,
    conf_level: float = 0.95,
) -> pl.DataFrame:
    """Tidy proportion test, mirroring R ``infer::prop_test()`` (R's ``prop.test``).

    - **One proportion:** chi-square test of ``p`` (``0.5`` if not given, with
      R's message).
    - **Two proportions:** difference in ``order`` (the explanatory variable's
      level order if not given, with R's warning).
    - **Three or more groups:** chi-square test that the proportions are equal
      (``order`` is ignored, with R's warning).

    Reports the chi-square ``statistic`` and ``chisq_df`` by default; ``z=True``
    gives the signed z statistic instead (and turns off the continuity
    correction, as in R). ``correct`` is Yates' correction, on by default. As in
    R, the ``lower_ci``/``upper_ci`` columns appear only for one or two groups,
    with ``conf_int=True``, and with no ``p``. ``success`` defaults to the
    response's first level.
    """
    from scipy import stats

    if not (np.isscalar(conf_level) and 0 < conf_level < 1):
        raise ValueError("'conf.level' must be a single number between 0 and 1")  # R prop.test
    data, resp, expl = _prepare("prop_test", data, formula, response, explanatory)
    if p is not None:
        _check_number(p, "p")
        if not 0 < p < 1:
            hint = (
                f"A percentage goes in as a proportion: p={p / 100:g}."
                if looks_like_percent(p)
                else "For example p=0.5."
            )
            raise ValueError(helpful_error(f"elements of 'p' must be in (0,1); got {p}.", hint))
    correct = False if z else (True if correct is None else correct)
    label, alt = _alternative(alternative)
    cols = [resp] if expl is None else [resp, expl]
    sub = data.select(cols).drop_nulls()
    for col, role in ((resp, "response"), (expl, "explanatory")):
        if col is not None and sub.schema[col].is_numeric():
            raise ValueError(
                helpful_error(
                    f"The {role} variable of `{col}` is not appropriate since the {role} "
                    "variable is expected to be categorical.",
                    f"`{col}` holds numbers: for a mean or a difference in means, use t_test().",
                )
            )
    resp_levels = _levels(sub[resp])
    if len(resp_levels) < 2:
        # R: stats::prop.test() stops with "table 'x' should have 2 entries".
        raise ValueError(
            f"The response variable `{resp}` has only one level in the data; "
            "prop_test() needs two (R: table 'x' should have 2 entries)."
        )
    if len(resp_levels) > 2:
        raise ValueError("This test is not defined for response variables with more than 2 levels.")
    if success is None:
        success = resp_levels[0]
    elif success not in resp_levels:
        raise ValueError(
            helpful_error(
                f"{success} is not a valid level of {resp}.",
                f"The values of `{resp}` are {', '.join(repr(lv) for lv in resp_levels)}; "
                "capital letters count.",
            )
        )

    if expl is not None and len(_levels(sub[expl])) >= 3:
        if order is not None:
            warnings.warn(
                "The `order` argument will be ignored as it is not well-defined for "
                "explanatory variables with more than 2 levels.",
                UserWarning,
                stacklevel=2,
            )
        groups = _levels(sub[expl])
        table = np.array(
            [
                [
                    int((sub.filter(pl.col(expl) == g)[resp] == success).sum()),
                    int((sub.filter(pl.col(expl) == g)[resp] != success).sum()),
                ]
                for g in groups
            ]
        )
        chi2, pval, dof, expected = stats.chi2_contingency(table, correction=False)
        _warn_small_expected(expected)
        return pl.DataFrame(
            {"statistic": [float(chi2)], "chisq_df": [float(dof)], "p_value": [float(pval)]}
        )

    if expl is None:
        if p is None:
            inform(
                "No `p` argument was hypothesized, so the test will assume a null "
                "hypothesis `p = .5`."
            )
        col = sub[resp]
        n = col.len()
        x = int((col == success).sum())
        phat = x / n
        p0 = 0.5 if p is None else p
        diff = phat - p0
        cc = min(0.5 / n, abs(diff)) if correct else 0.0
        zstat = np.sign(diff) * (abs(diff) - cc) / np.sqrt(p0 * (1 - p0) / n)
        _warn_small_expected([n * p0, n * (1 - p0)])
        ci_bounds = _wilson_cc(x, n, conf_level, correct, alt)
    else:
        g1, g2 = _default_order(sub, expl, order)
        a = sub.filter(pl.col(expl) == g1)[resp]
        b = sub.filter(pl.col(expl) == g2)[resp]
        xa, xb = int((a == success).sum()), int((b == success).sum())
        na, nb = a.len(), b.len()
        pa, pb = xa / na, xb / nb
        diff = pa - pb
        ppool = (xa + xb) / (na + nb)
        cc = min(0.5 * (1 / na + 1 / nb), abs(diff)) if correct else 0.0
        zstat = np.sign(diff) * (abs(diff) - cc) / np.sqrt(ppool * (1 - ppool) * (1 / na + 1 / nb))
        _warn_small_expected([na * ppool, na * (1 - ppool), nb * ppool, nb * (1 - ppool)])
        se_est = np.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        yates = cc  # R: YATES * sum(1/n), with YATES = min(0.5, |DELTA| / sum(1/n))
        if alt == "two-sided":
            crit = float(stats.norm.ppf((1 + conf_level) / 2))
            ci_bounds = (
                max(diff - crit * se_est - yates, -1.0),
                min(diff + crit * se_est + yates, 1.0),
            )
        else:
            crit = float(stats.norm.ppf(conf_level))
            if alt == "greater":
                ci_bounds = (max(diff - crit * se_est - yates, -1.0), 1.0)
            else:
                ci_bounds = (-1.0, min(diff + crit * se_est + yates, 1.0))

    if alt == "greater":
        pval = float(stats.norm.sf(zstat))
    elif alt == "less":
        pval = float(stats.norm.cdf(zstat))
    else:
        pval = float(2 * stats.norm.sf(abs(zstat)))

    out = {"statistic": [float(zstat) if z else float(zstat**2)]}
    if not z:
        out["chisq_df"] = [1.0]
    out["p_value"] = [pval]
    out["alternative"] = [label]
    if conf_int and p is None:
        out["lower_ci"] = [float(ci_bounds[0])]
        out["upper_ci"] = [float(ci_bounds[1])]
    return pl.DataFrame(out)


def chisq_test(
    data: pl.DataFrame,
    *,
    formula: str | None = None,
    response: str | None = None,
    explanatory: str | None = None,
    p: dict | None = None,
    correct: bool = True,
) -> pl.DataFrame:
    """Tidy chi-squared test, as R ``infer::chisq_test()`` (R's ``chisq.test``).

    With an explanatory variable, this is a **test of independence**. With only a
    response and a ``p={level: probability, ...}`` mapping, it is a **goodness-of-fit**
    test against those hypothesized proportions. Returns ``statistic``,
    ``chisq_df``, ``p_value``.

    ``correct`` applies Yates' continuity correction to a 2x2 table, on by
    default as in R's ``chisq.test``; it never affects larger tables or the
    goodness-of-fit case. Levels with no observations are left out. (R keeps
    them in the table, which makes the statistic ``NaN``.)
    """
    from scipy import stats

    data, resp, expl = _prepare("chisq_test", data, formula, response, explanatory)
    cols = [resp] if expl is None else [resp, expl]
    sub = data.select(cols).drop_nulls()
    for col, role in ((resp, "response"), (expl, "explanatory")):
        if col is not None and sub.schema[col].is_numeric():
            raise ValueError(
                helpful_error(
                    f"The {role} variable of `{col}` is not appropriate since the {role} "
                    "variable is expected to be categorical.",
                    f"`{col}` holds numbers: for a mean or a difference in means, use t_test().",
                )
            )
    if expl is None:
        if p is None:
            raise ValueError(
                "chisq_test needs either an explanatory variable (test of independence) "
                "or p={level: probability, ...} (goodness-of-fit)."
            )
        counts = sub[resp].value_counts()
        observed = {row[resp]: row["count"] for row in counts.iter_rows(named=True)}
        total = sum(observed.values())
        levels = list(p.keys())
        f_obs = [observed.get(lvl, 0) for lvl in levels]
        f_exp = [total * p[lvl] for lvl in levels]
        _warn_small_expected(f_exp)
        chi2, pval = stats.chisquare(f_obs, f_exp)
        return pl.DataFrame(
            {
                "statistic": [float(chi2)],
                "chisq_df": [float(len(levels) - 1)],
                "p_value": [float(pval)],
            }
        )
    r_levels, c_levels = _levels(sub[resp]), _levels(sub[expl])
    table = np.array(
        [[int(((sub[resp] == r) & (sub[expl] == c)).sum()) for c in c_levels] for r in r_levels]
    )
    chi2, pval, dof, expected = stats.chi2_contingency(table, correction=correct)
    _warn_small_expected(expected)
    return pl.DataFrame(
        {"statistic": [float(chi2)], "chisq_df": [float(dof)], "p_value": [float(pval)]}
    )


def chisq_stat(data: pl.DataFrame, **kwargs) -> float:
    """The chi-squared statistic only (see :func:`chisq_test`)."""
    return float(chisq_test(data, **kwargs)["statistic"][0])
