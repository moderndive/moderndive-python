"""Bayesian posteriors: exact ones with a closed form, and posteriors on a grid.

Neither R ``moderndive`` nor R ``infer`` has these. They follow the grid method
that the book teaches: list candidate values, give each a prior weight, multiply
by the likelihood, and scale the products to add up to 1.

- :func:`beta_posterior`: a share (proportion) with a beta prior, exact.
- :func:`normal_posterior`: a mean with a normal prior and a known (or
  plugged-in) scatter, exact.
- :func:`posterior_grid`: any posterior on a grid of candidate values, in one
  or more parameters.

Each result gives ``credible_interval()``, ``prob_above()``, ``prob_below()``,
and ``mean()``. A Bayesian bootstrap is ``generate(type="bayesian bootstrap")``
in the infer grammar.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy import stats as _st

from ._messaging import helpful_error

__all__ = [
    "GridPosterior",
    "Posterior",
    "beta_posterior",
    "normal_posterior",
    "posterior_grid",
]


def _check_level(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError("The value of `level` must be between 0 and 1, non-inclusive.")
    return float(level)


def _interval_frame(lower: float, upper: float) -> pl.DataFrame:
    return pl.DataFrame({"lower_ci": [float(lower)], "upper_ci": [float(upper)]})


# --- exact posteriors --------------------------------------------------------


@dataclass(frozen=True)
class Posterior:
    """An exact posterior: ``family`` is ``"beta"`` or ``"normal"``."""

    family: str
    params: dict = field(default_factory=dict)

    @property
    def distribution(self):
        """The posterior as a frozen ``scipy.stats`` distribution."""
        if self.family == "beta":
            return _st.beta(self.params["a"], self.params["b"])
        return _st.norm(self.params["mean"], self.params["sd"])

    def mean(self) -> float:
        return float(self.distribution.mean())

    def sd(self) -> float:
        return float(self.distribution.std())

    def credible_interval(self, level: float = 0.95) -> pl.DataFrame:
        """The equal-tailed credible interval: ``(1 - level) / 2`` of the
        posterior probability lies below ``lower_ci`` and the same above ``upper_ci``."""
        tail = (1 - _check_level(level)) / 2
        lower, upper = self.distribution.ppf([tail, 1 - tail])
        return _interval_frame(lower, upper)

    def prob_above(self, value: float) -> float:
        """The posterior probability that the parameter is above ``value``."""
        return float(self.distribution.sf(value))

    def prob_below(self, value: float) -> float:
        """The posterior probability that the parameter is below ``value``."""
        return float(self.distribution.cdf(value))

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"family": [self.family]} | {k: [v] for k, v in self.params.items()})

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v:.6g}" for k, v in self.params.items())
        return f"Posterior({self.family}: {args})"


def beta_posterior(successes: float, failures: float, prior: tuple = (1, 1)) -> Posterior:
    """The exact posterior of a share after ``successes`` and ``failures``.

    With a ``Beta(a, b)`` prior (``prior=(a, b)``; the default ``(1, 1)`` is
    flat), the posterior is ``Beta(a + successes, b + failures)``. A grid with a
    flat prior on the share gives nearly the same answer, and gets closer as the
    grid gets finer.
    """
    try:
        a0, b0 = (float(v) for v in prior)
    except (TypeError, ValueError):
        raise TypeError(
            helpful_error(
                f"`prior` must be two numbers (a, b) for a Beta(a, b) prior, not {prior!r}.",
                "For example prior=(1, 1) (flat) or prior=(2, 8).",
            )
        ) from None
    if not (a0 > 0 and b0 > 0):
        raise ValueError("Both values of `prior` must be greater than 0.")
    if not (successes >= 0 and failures >= 0):
        raise ValueError("`successes` and `failures` must be 0 or more.")
    return Posterior("beta", {"a": a0 + float(successes), "b": b0 + float(failures)})


def normal_posterior(
    values, *, prior_mean: float, prior_sd: float, sigma: float | None = None
) -> Posterior:
    """The exact posterior of a mean, with a normal prior and a fixed scatter.

    The data are taken as normal with standard deviation ``sigma``. The prior on
    the mean is ``Normal(prior_mean, prior_sd)``; ``prior_sd=np.inf`` is flat.
    The posterior is normal, with

    - precision ``1 / prior_sd**2 + n / sigma**2``,
    - mean ``(prior_mean / prior_sd**2 + n * xbar / sigma**2) / precision``.

    With ``sigma=None`` the sample standard deviation is used as if it were
    known. That makes the interval a little too narrow for small samples.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = x.size
    if sigma is None:
        if n < 2:
            raise ValueError("`sigma=None` needs at least 2 values to estimate the scatter.")
        sigma = float(np.std(x, ddof=1))
    if n == 0:
        raise ValueError("`values` has no values that are not missing.")
    if not (sigma > 0 and prior_sd > 0):
        raise ValueError("`sigma` and `prior_sd` must be greater than 0.")
    prior_precision = 1.0 / float(prior_sd) ** 2
    data_precision = n / float(sigma) ** 2
    precision = prior_precision + data_precision
    mean = (prior_precision * float(prior_mean) + data_precision * float(x.mean())) / precision
    return Posterior("normal", {"mean": float(mean), "sd": float(1.0 / np.sqrt(precision))})


# --- posteriors on a grid ----------------------------------------------------


def _weights(arg, columns: list[np.ndarray], n: int, name: str) -> np.ndarray:
    values = np.asarray(arg(*columns) if callable(arg) else arg, dtype=float)
    try:
        return np.broadcast_to(values, (n,)).copy()
    except ValueError:
        raise ValueError(
            f"`{name}` must have one value for each of the {n} candidates, not {values.size}"
        ) from None


@dataclass(frozen=True)
class GridPosterior:
    """A posterior on a grid: one row for each candidate (or combination of
    candidates), with its ``prior``, ``likelihood``, and ``posterior`` weight."""

    data: pl.DataFrame
    params: tuple[str, ...]

    def _one(self, param: str | None) -> GridPosterior:
        if param is None:
            if len(self.params) != 1:
                raise ValueError(f"Name one parameter with `param=`: one of {list(self.params)}")
            return self
        return self.marginal(param)

    def marginal(self, param: str) -> GridPosterior:
        """The posterior of one parameter: the weights of the other parameters
        added up for each of its candidate values."""
        if param not in self.params:
            raise ValueError(f"{param!r} is not a parameter of this grid: {list(self.params)}")
        if self.params == (param,):
            return self
        data = (
            self.data.group_by(param)
            .agg(pl.col("prior").sum(), pl.col("posterior").sum())
            .sort(param)
        )
        return GridPosterior(data=data, params=(param,))

    @property
    def _values(self) -> np.ndarray:
        return self.data[self.params[0]].to_numpy().astype(float)

    @property
    def _posterior(self) -> np.ndarray:
        return self.data["posterior"].to_numpy()

    def credible_interval(self, level: float = 0.95, *, param: str | None = None) -> pl.DataFrame:
        """The candidates where the running total of the posterior weight first
        reaches ``(1 - level) / 2`` and ``1 - (1 - level) / 2``."""
        tail = (1 - _check_level(level)) / 2
        one = self._one(param)
        running = np.cumsum(one._posterior)
        last = running.size - 1
        lower = one._values[min(int(np.searchsorted(running, tail, side="left")), last)]
        upper = one._values[min(int(np.searchsorted(running, 1 - tail, side="left")), last)]
        return _interval_frame(lower, upper)

    def prob_above(self, value: float, *, param: str | None = None) -> float:
        """The posterior weight of the candidates above ``value``."""
        one = self._one(param)
        return float(one._posterior[one._values > value].sum())

    def prob_below(self, value: float, *, param: str | None = None) -> float:
        """The posterior weight of the candidates below ``value``."""
        one = self._one(param)
        return float(one._posterior[one._values < value].sum())

    def mean(self, *, param: str | None = None) -> float:
        one = self._one(param)
        return float(np.sum(one._values * one._posterior))

    def edge_weight(self) -> float:
        """The posterior weight on the edge of the grid (the smallest or largest
        candidate of any parameter). A large value means that the grid is too
        narrow: the posterior goes on past its ends."""
        edge = pl.lit(False)
        for p in self.params:
            edge = edge | (pl.col(p) == pl.col(p).min()) | (pl.col(p) == pl.col(p).max())
        return float(self.data.filter(edge)["posterior"].sum())

    def __len__(self) -> int:
        return self.data.height

    def _repr_html_(self) -> str:
        return self.data._repr_html_()

    def __repr__(self) -> str:
        return f"GridPosterior(params={list(self.params)}, candidates={self.data.height})"


def posterior_grid(
    candidates,
    likelihood: Callable | np.ndarray | None = None,
    *,
    prior: Callable | np.ndarray | None = None,
    log_likelihood: Callable | np.ndarray | None = None,
) -> GridPosterior:
    """A posterior on a grid of candidate values: prior times likelihood, scaled.

    ``candidates`` is one of

    - a 1-D array of candidate values (the column is named ``candidate``),
    - a dict of named 1-D ladders, such as ``{"slope": ..., "intercept": ...}``:
      the grid holds every combination,
    - a polars DataFrame with one row for each grid point.

    Give ``likelihood`` or ``log_likelihood`` (better when the likelihoods are
    too small for the computer to store): an array with one value for each grid
    point, or a function that takes the candidate columns, in order, as NumPy
    arrays. ``prior`` works the same way; ``None`` is flat (the same weight for
    every grid point). The posterior is ``prior * likelihood``, scaled to add
    up to 1.
    """
    if isinstance(candidates, pl.DataFrame):
        grid = candidates
    elif isinstance(candidates, Mapping):
        names = list(candidates)
        ladders = [np.asarray(candidates[k]).ravel() for k in names]
        rows = list(itertools.product(*ladders))
        grid = pl.DataFrame({k: [r[i] for r in rows] for i, k in enumerate(names)}, strict=False)
    else:
        grid = pl.DataFrame({"candidate": np.asarray(candidates).ravel()})
    params = tuple(grid.columns)
    if grid.height == 0:
        raise ValueError("`candidates` has no values.")
    for reserved in ("prior", "likelihood", "posterior"):
        if reserved in params:
            raise ValueError(f"A candidate column cannot be named {reserved!r}.")
    if (likelihood is None) == (log_likelihood is None):
        raise ValueError("Give exactly one of `likelihood` and `log_likelihood`.")
    n = grid.height
    columns = [grid[c].to_numpy() for c in params]
    if likelihood is not None:
        lik = _weights(likelihood, columns, n, "likelihood")
    else:
        log_lik = _weights(log_likelihood, columns, n, "log_likelihood")
        if np.isnan(log_lik).any() or np.isposinf(log_lik).any():
            raise ValueError("`log_likelihood` must not be NaN or infinite above.")
        # Subtract the largest value first: the scaling at the end removes it.
        lik = np.exp(log_lik - log_lik.max())
    pri = np.ones(n) if prior is None else _weights(prior, columns, n, "prior")
    for name, w in (("likelihood", lik), ("prior", pri)):
        if np.isnan(w).any() or (w < 0).any() or np.isinf(w).any():
            raise ValueError(f"`{name}` must be finite and 0 or more for every candidate.")
    product = pri * lik
    total = product.sum()
    if total <= 0:
        raise ValueError("Every candidate has a weight of 0: the posterior is not defined.")
    data = grid.with_columns(
        pl.Series("prior", pri / pri.sum()),
        pl.Series("likelihood", lik),
        pl.Series("posterior", product / total),
    )
    return GridPosterior(data=data, params=params)
