"""Theory-based distributions for the infer grammar (``assume()``).

Mirrors R ``infer::assume()``: set a theoretical sampling distribution (``t``,
``z``, ``F``, ``Chisq``) that can be visualized and used to compute a p-value
or a confidence interval without simulation.

As in R, ``assume()`` follows ``specify()`` or ``hypothesize()``, checks that
the distribution fits the variables, and takes the degrees of freedom from the
data when ``df`` is not given. ``assume("t", df=10)`` with no specification
also works, for drawing or using a named distribution on its own.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from .._messaging import inform
from .pvalue import normalize_direction

_NAMES = {"t": "t", "z": "z", "f": "F", "chisq": "Chisq"}
_DESC = {"t": "A T", "z": "A Z", "F": "An F", "Chisq": "A Chi-squared"}
_N_DF = {"t": 1, "z": 0, "F": 2, "Chisq": 1}


def _canonical(distribution: str) -> str:
    name = _NAMES.get(str(distribution).lower())
    if name is None:
        raise ValueError('The distribution argument must be one of "Chisq", "F", "t", or "z".')
    return name


@dataclass(frozen=True)
class TheoreticalDistribution:
    """A named theoretical distribution (from :func:`assume`)."""

    distribution: str
    df: object | None = None  # scalar for t/Chisq; (df1, df2) for F
    spec: Any = None  # the Specification it was assumed for, if any

    @property
    def name(self) -> str:
        return _canonical(self.distribution)

    def _dist(self):
        from scipy import stats

        name = self.name
        if name == "t":
            return stats.t(df=self.df)
        if name == "z":
            return stats.norm()
        if name == "F":
            df1, df2 = self.df
            return stats.f(df1, df2)
        return stats.chi2(df=self.df)

    def theory_tuple(self) -> tuple:
        """``(name, df, df2)`` in the form :func:`theory_of` returns."""
        name = self.name
        if name == "t":
            return ("t", float(self.df), None)
        if name == "z":
            return ("z", None, None)
        if name == "F":
            df1, df2 = self.df
            return ("F", float(df1), float(df2))
        return ("Chisq", float(self.df), None)

    def __repr__(self) -> str:
        if self.df is None:
            tail = ""
        elif isinstance(self.df, tuple | list):
            tail = " with " + " and ".join(f"{d:g}" for d in self.df) + " degrees of freedom"
        else:
            tail = f" with {float(self.df):g} degrees of freedom"
        return f"{_DESC[self.name]} distribution{tail}."

    def get_p_value(self, obs_stat, direction: str) -> pl.DataFrame:
        """Theory-based p-value for a (standardized) observed statistic.

        As in R ``infer``, ``direction`` sets the tail for every distribution,
        F and chi-square included: ``"left"`` is the lower tail, ``"right"`` the
        upper tail, and ``"two-sided"`` twice the smaller of the two.
        """
        dist = self._dist()
        obs = float(obs_stat)
        d = normalize_direction(direction)
        if d == "right":
            p = float(dist.sf(obs))
        elif d == "left":
            p = float(dist.cdf(obs))
        else:
            # R infer computes min(cdf, 1 - cdf) * 2, which returns 0 when the
            # CDF rounds to 1 far in the upper tail. sf() keeps that tail exact.
            # Capped at 1: when both tails are 0.5, rounding can give 1 + 2e-16.
            # np.minimum keeps a NaN statistic NaN (min(1.0, nan) would give 1.0).
            p = float(np.minimum(1.0, 2 * min(float(dist.cdf(obs)), float(dist.sf(obs)))))
        return pl.DataFrame({"p_value": [p]})

    def get_confidence_interval(
        self, level: float = 0.95, type: str = "se", *, point_estimate=None
    ) -> pl.DataFrame:
        """Theory-based interval: ``point_estimate ± multiplier × SE``.

        Mirrors R ``infer``: ``point_estimate`` must be the observed statistic
        from ``calculate()``/``observe()`` (it carries the standard error), the
        statistic must be a mean or difference in means for ``t``, or a
        proportion or difference in proportions for ``z``, and ``type`` can only
        be ``"se"``.
        """
        from scipy import stats

        if not 0 < level < 1:
            raise ValueError("The value of `level` must be between 0 and 1, non-inclusive.")
        if type != "se":
            raise ValueError(
                'The only `type` option for theory-based confidence intervals is `type = "se"`.'
            )
        se = getattr(point_estimate, "se", None)
        stat = getattr(point_estimate, "stat", None)
        if stat is None:
            raise ValueError(
                "For theoretical confidence intervals, the `point_estimate` argument must be "
                "the output of `calculate()` or `observe()`."
            )
        if stat not in ("mean", "prop", "diff in means", "diff in props") or se is None:
            raise ValueError(
                'The only allowable statistics for theoretical confidence intervals are "mean", '
                '"prop", "diff in means", and "diff in props".'
            )
        name = self.name
        if (name == "t" and stat not in ("mean", "diff in means")) or (
            name == "z" and stat not in ("prop", "diff in props")
        ):
            raise ValueError(
                f"Confidence intervals using a `{self.distribution}` distribution for "
                f"`stat = {stat}` are not implemented."
            )
        q = (1 + level) / 2
        mult = float(stats.t.ppf(q, df=self.df)) if name == "t" else float(stats.norm.ppf(q))
        est = float(point_estimate)
        return pl.DataFrame({"lower_ci": [est - mult * se], "upper_ci": [est + mult * se]})

    def visualize(self, bins: int = 100, *, engine: str = "plotly"):
        """Plot the theoretical density curve (plotly by default; engine="plotnine")."""
        from .viz import visualize_theoretical

        return visualize_theoretical(self, bins=bins, engine=engine)

    # infer-parity aliases.
    def get_pvalue(self, obs_stat, direction: str) -> pl.DataFrame:
        return self.get_p_value(obs_stat, direction)

    def get_ci(self, level: float = 0.95, type: str = "se", *, point_estimate=None):
        return self.get_confidence_interval(level, type, point_estimate=point_estimate)

    def visualise(self, bins: int = 100, *, engine: str = "plotly"):
        return self.visualize(bins=bins, engine=engine)


def _theory_type(data: pl.DataFrame, response: str, explanatory: str | None) -> str | None:
    """R ``infer``'s ``theory_type`` for the variables (see :func:`theory_of`)."""
    if explanatory is not None and explanatory not in data.columns:
        return None
    cols = [response] if explanatory is None else [response, explanatory]
    df = data.select(cols).drop_nulls()
    resp_num = df.schema[response].is_numeric()
    if explanatory is None:
        if resp_num:
            return "One sample t"
        return "One sample prop z" if df[response].n_unique() == 2 else "Chi-square Goodness of Fit"
    if df.schema[explanatory].is_numeric():
        return None
    k = df[explanatory].n_unique()
    if resp_num:
        return "Two sample t" if k == 2 else "ANOVA"
    r = df[response].n_unique()
    return "Two sample props z" if r == 2 and k == 2 else "Chi-square test of indep"


def theory_of(data: pl.DataFrame, response: str, explanatory: str | None) -> tuple | None:
    """The theory-based distribution R ``infer`` pairs with a specification.

    Mirrors the internal ``set_params()`` of R ``infer``, which picks the
    distribution from the variable types, not from the statistic:

    - numeric response alone: one-sample t, ``df = n - 1``
    - two-level categorical response alone: z
    - categorical response alone with more levels: chi-square goodness of fit,
      ``df = levels - 1``
    - numeric response, two-level explanatory: two-sample t with Welch's df
    - numeric response, explanatory with more levels: ANOVA F, ``(k - 1, n - k)``
    - two-level response and two-level explanatory: z
    - other categorical pairs: chi-square test of independence, ``(r - 1)(c - 1)``

    Returns ``(name, df, df2)`` with ``name`` one of ``"t"``, ``"z"``, ``"F"``,
    ``"Chisq"``, or ``None`` when infer has no usable theory-based distribution
    (a numeric explanatory variable, or a multi-term formula).
    """
    kind = _theory_type(data, response, explanatory)
    if kind is None:
        return None
    cols = [response] if explanatory is None else [response, explanatory]
    df = data.select(cols).drop_nulls()
    if kind == "One sample t":
        return ("t", float(df.height - 1), None)
    if kind in ("One sample prop z", "Two sample props z"):
        return ("z", None, None)
    if kind == "Chi-square Goodness of Fit":
        return ("Chisq", float(df[response].n_unique() - 1), None)
    k = df[explanatory].n_unique()
    if kind == "Two sample t":
        return ("t", _welch_df(df, response, explanatory), None)
    if kind == "ANOVA":
        return ("F", float(k - 1), float(df.height - k))
    r = df[response].n_unique()
    return ("Chisq", float((r - 1) * (k - 1)), None)


def _welch_df(df: pl.DataFrame, response: str, explanatory: str) -> float:
    groups = df.partition_by(explanatory, maintain_order=True)
    if any(g[response].drop_nulls().len() < 2 for g in groups):
        # R's t.test() stops here too ("not enough 'x' observations").
        raise ValueError(
            "Each group needs at least 2 observations for the theory-based t distribution."
        )
    v = [g[response].var() / g.height for g in groups]
    n = [g.height for g in groups]
    return float(sum(v) ** 2 / sum(vi**2 / (ni - 1) for vi, ni in zip(v, n, strict=True)))


def _acceptable_dfs(data, response, explanatory, kind, theory) -> list[float]:
    """The ``df`` values R ``infer`` accepts without a message (``acceptable_dfs``)."""
    if kind == "Two sample t":
        df = data.select(response, explanatory).drop_nulls()
        counts = df[explanatory].value_counts()["count"].to_list()
        return [theory[1], float(df.height - 2), float(min(counts) - 1), float(df.height - 2)]
    return [d for d in theory[1:] if d is not None]


def _var_desc(series: pl.Series) -> str:
    if series.dtype.is_numeric():
        return "numeric"
    n = series.drop_nulls().n_unique()
    return "categorical (2 level)" if n == 2 else "categorical (>2 level)"


def assume(*args, distribution: str | None = None, df: object | None = None):
    """Set a theoretical distribution (``"t"``, ``"z"``, ``"F"``, ``"Chisq"``).

    Two forms:

    - ``assume(spec, "t")`` or ``spec.assume("t")``, where ``spec`` comes from
      ``specify()`` or ``hypothesize()``, as in R. The distribution must fit
      the variables, and ``df`` defaults to the value R ``infer`` uses (Welch's
      df for two-sample t, ``n - 1`` for one-sample t, and so on).
    - ``assume("t", df=10)``: a named distribution with no data. ``df`` is a
      scalar for ``t``/``Chisq``, a ``(df1, df2)`` tuple for ``F``, and unused
      for ``z``.
    """
    if len(args) == 2:
        x, distribution = args
    elif len(args) == 1 and isinstance(args[0], str):
        x, distribution = None, args[0]
    elif len(args) == 1:
        x = args[0]
    else:
        raise TypeError("assume() takes a specification and/or a distribution name")
    if distribution is None:
        raise TypeError("assume() needs a `distribution`")
    name = _canonical(distribution)
    if df is not None and not isinstance(df, int | float | tuple | list | np.number):
        raise TypeError(
            "`assume()` expects the `df` argument to be a numeric value or a tuple of two."
        )
    n_df = len(df) if isinstance(df, tuple | list) else (0 if df is None else 1)
    if df is not None and n_df != _N_DF[name]:
        raise ValueError(
            f"{_DESC[name]} distribution requires {_N_DF[name]} degrees of freedom "
            f"argument(s), but {n_df} were supplied."
        )
    if x is None:
        return TheoreticalDistribution(distribution=distribution, df=df)

    spec = getattr(x, "spec", x)  # a Hypothesis carries its Specification
    data, response, explanatory = spec.data, spec.response, spec.explanatory
    if isinstance(data, pl.DataFrame) is False:
        data = pl.from_pandas(data)
    kind = _theory_type(data, response, explanatory)
    allowed = {
        "F": ("ANOVA",),
        "Chisq": ("Chi-square test of indep", "Chi-square Goodness of Fit"),
        "t": ("One sample t", "Two sample t"),
        "z": ("One sample prop z", "Two sample props z"),
    }[name]
    if kind not in allowed:
        resp_desc = _var_desc(data[response])
        if explanatory is not None and explanatory in data.columns:
            tail = f"a {_var_desc(data[explanatory])} explanatory variable ({explanatory})."
        else:
            tail = "no explanatory variable."
        raise ValueError(
            f'The supplied distribution "{distribution}" is not well-defined for a '
            f"{resp_desc} response variable ({response}) and {tail}"
        )
    theory = theory_of(data, response, explanatory)
    if df is None:
        df = tuple(theory[1:]) if name == "F" else theory[1]
    else:
        given = list(df) if isinstance(df, tuple | list) else [df]
        ok = {round(d) for d in _acceptable_dfs(data, response, explanatory, kind, theory)}
        if not all(round(g) in ok for g in given):
            inform(
                "The supplied `df` argument does not match its expected value.",
                "If this is unexpected, check your calculation for `df` "
                "or supply df=None to assume().",
            )
    return TheoreticalDistribution(distribution=distribution, df=df, spec=spec)
