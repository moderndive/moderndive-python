"""Theory-based distributions for the infer grammar (``assume()``).

Mirrors R ``infer::assume()``: set a theoretical sampling distribution (``t``,
``z``, ``F``, ``Chisq``) that can be visualized and used to compute a p-value
without simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

_RIGHT = {"right", "greater"}
_LEFT = {"left", "less"}
_BOTH = {"two-sided", "two_sided", "both", "two sided"}
_SYMMETRIC = {"t", "z"}


@dataclass(frozen=True)
class TheoreticalDistribution:
    """A named theoretical distribution (from :func:`assume`)."""

    distribution: str
    df: object | None = None  # scalar for t/Chisq; (df1, df2) for F

    def _dist(self):
        from scipy import stats

        name = self.distribution.lower()
        if name in ("t", "two-sample t"):
            return stats.t(df=self.df)
        if name == "z":
            return stats.norm()
        if name == "f":
            df1, df2 = self.df
            return stats.f(df1, df2)
        if name in ("chisq", "chi-squared", "chi-square"):
            return stats.chi2(df=self.df)
        raise ValueError(f"unknown theoretical distribution {self.distribution!r}")

    def theory_tuple(self) -> tuple:
        """``(name, df, df2)`` in the form :func:`theory_of` returns."""
        name = self.distribution.lower()
        if name in ("t", "two-sample t"):
            return ("t", float(self.df), None)
        if name == "z":
            return ("z", None, None)
        if name == "f":
            df1, df2 = self.df
            return ("F", float(df1), float(df2))
        if name in ("chisq", "chi-squared", "chi-square"):
            return ("Chisq", float(self.df), None)
        raise ValueError(f"unknown theoretical distribution {self.distribution!r}")

    def get_p_value(self, obs_stat, direction: str) -> pl.DataFrame:
        """Theory-based p-value for a (standardized) observed statistic."""
        dist = self._dist()
        obs = float(obs_stat)
        d = direction.lower()
        name = self.distribution.lower()
        if name in ("f", "chisq", "chi-squared", "chi-square"):
            p = float(dist.sf(obs))  # these tests are inherently one-sided (right)
        elif d in _RIGHT:
            p = float(dist.sf(obs))
        elif d in _LEFT:
            p = float(dist.cdf(obs))
        elif d in _BOTH:
            p = float(2 * min(dist.cdf(obs), dist.sf(obs)))
        else:
            raise ValueError("direction must be right/greater, left/less, or two-sided")
        return pl.DataFrame({"p_value": [min(p, 1.0)]})

    def visualize(self, bins: int = 100, *, engine: str = "plotly"):
        """Plot the theoretical density curve (plotly by default; engine="plotnine")."""
        from .viz import visualize_theoretical

        return visualize_theoretical(self, bins=bins, engine=engine)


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
    if explanatory is not None and explanatory not in data.columns:
        return None
    cols = [response] if explanatory is None else [response, explanatory]
    df = data.select(cols).drop_nulls()
    resp_num = df.schema[response].is_numeric()
    if explanatory is None:
        if resp_num:
            return ("t", float(df.height - 1), None)
        levels = df[response].n_unique()
        if levels == 2:
            return ("z", None, None)
        return ("Chisq", float(levels - 1), None)
    if df.schema[explanatory].is_numeric():
        return None
    k = df[explanatory].n_unique()
    if resp_num:
        if k == 2:
            groups = df.partition_by(explanatory, maintain_order=True)
            v = [g[response].var() / g.height for g in groups]
            n = [g.height for g in groups]
            welch = sum(v) ** 2 / sum(vi**2 / (ni - 1) for vi, ni in zip(v, n, strict=True))
            return ("t", float(welch), None)
        return ("F", float(k - 1), float(df.height - k))
    r = df[response].n_unique()
    if r == 2 and k == 2:
        return ("z", None, None)
    return ("Chisq", float((r - 1) * (k - 1)), None)


def assume(distribution: str, df: object | None = None) -> TheoreticalDistribution:
    """Set a theoretical distribution (``"t"``, ``"z"``, ``"F"``, ``"Chisq"``).

    ``df`` is the degrees of freedom: a scalar for ``t``/``Chisq``, a
    ``(df1, df2)`` tuple for ``F``, and unused for ``z``.
    """
    return TheoreticalDistribution(distribution=distribution, df=df)
