"""p-values from a simulated null distribution."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .._messaging import check_distribution, did_you_mean, helpful_error

if TYPE_CHECKING:
    from .core import Distribution

# Direction aliases accepted by R infer (its norm_direction()).
_RIGHT = {"right", "greater"}
_LEFT = {"left", "less"}
_BOTH = {"two-sided", "two_sided", "two sided", "two.sided", "both"}

_ZERO_P = (
    "Please be cautious in reporting a p-value of 0. This result is an approximation "
    "based on the number of `reps` chosen in the `generate()` step.\n"
    "  → See the get_p_value() documentation for more information."
)


def normalize_direction(direction: str) -> str:
    """Map an infer direction alias to ``"left"``, ``"right"``, or ``"both"``."""
    d = str(direction).lower()
    if d in _RIGHT:
        return "right"
    if d in _LEFT:
        return "left"
    if d in _BOTH:
        return "both"
    raise ValueError(
        helpful_error(
            "The provided value for `direction` is not appropriate. Possible values are "
            '"less", "greater", "two-sided", "left", "right", "both", "two_sided", '
            '"two sided", or "two.sided".',
            *did_you_mean(direction, ["less", "greater", "two-sided", "left", "right", "both"]),
        )
    )


def _as_float(obs_stat) -> float:
    if isinstance(obs_stat, str) or not (
        isinstance(obs_stat, (int, float, np.number)) or hasattr(obs_stat, "__float__")
    ):
        raise TypeError(
            helpful_error(
                f"`obs_stat` must be a number or the result of calculate(), "
                f"not a {type(obs_stat).__name__} ({obs_stat!r}).",
                'Pass the observed statistic itself: obs_stat=obs, where obs = specify(...).calculate(stat="mean").',
            )
        )
    return float(obs_stat)


def _simulation_p_value(stats: np.ndarray, obs: float, direction: str) -> float:
    """R infer's ``simulation_based_p_value()`` for one statistic."""
    nans = int(np.isnan(stats).sum())
    if nans == stats.size:
        raise ValueError("All calculated statistics were `NaN`.")
    if nans:
        stats_were = "statistic was" if nans == 1 else "statistics were"
        raise ValueError(
            f"{nans} calculated {stats_were} `NaN`. Simulation-based p-values are not "
            "well-defined for null distributions with non-finite values."
        )
    d = normalize_direction(direction)
    if np.isnan(obs):
        # R stops here too ("missing value where TRUE/FALSE needed"); a count
        # against NaN would give a p-value of 0.
        raise ValueError("The observed statistic is `NaN`, so there is no p-value to compute.")
    left = float(np.mean(stats <= obs))
    right = float(np.mean(stats >= obs))
    if d == "left":
        p = left
    elif d == "right":
        p = right
    else:
        p = min(2.0 * min(left, right), 1.0)
    if abs(p) < 1e-16:
        warnings.warn(_ZERO_P, UserWarning, stacklevel=4)
    return p


def get_p_value(
    distribution: Distribution,
    obs_stat,
    direction: str | None = None,
) -> pl.DataFrame:
    """Return a one-row frame with the simulation-based ``p_value``.

    ``direction`` is one of ``right``/``greater``, ``left``/``less``, or
    ``two-sided`` (also ``both``, ``two_sided``, ``two sided``, ``two.sided``).
    The two-sided p-value uses infer's convention: twice the smaller one-sided
    tail proportion, capped at 1. As in R, a p-value of 0 gives a warning, and a
    null distribution with ``NaN`` statistics is an error.
    """
    check_distribution(distribution, "get_p_value")
    if direction is None:
        raise TypeError(
            helpful_error(
                "get_p_value() needs a `direction`: the side of the null distribution "
                "that counts as evidence.",
                'Use direction="right" (greater), "left" (less), or "two-sided", '
                "to match the alternative hypothesis.",
            )
        )
    if hasattr(distribution, "get_confidence_interval") and hasattr(distribution, "theory_tuple"):
        return distribution.get_p_value(obs_stat, direction)
    if getattr(distribution, "type", None) == "bayesian bootstrap":
        raise ValueError(
            "A Bayesian bootstrap gives a posterior, not a null distribution: use "
            "prob_above() or prob_below() for the probability of a claim"
        )
    stats = np.asarray(distribution.stats, dtype=float)
    p = _simulation_p_value(stats, _as_float(obs_stat), direction)
    return pl.DataFrame({"p_value": [p]})


def get_fit_p_value(fit, obs_stat, direction: str = "two-sided") -> pl.DataFrame:
    """Per-term simulation p-values: compare a null fit distribution to observed.

    ``obs_stat`` is the observed :class:`FitResult` (one estimate per term). Each
    term uses the same rule as :func:`get_p_value`, as in R infer. Rows follow
    the terms sorted by name, as R's ``group_by(term)`` does.
    """
    observed = {row["term"]: row["estimate"] for row in obs_stat.data.iter_rows(named=True)}
    null_terms = set(fit.data["term"].unique().to_list())
    if null_terms != set(observed):
        raise ValueError(
            "The explanatory variables used to generate the distribution of null fits are "
            "not the same used to fit the observed data."
        )
    out_terms, out_p = [], []
    for term in sorted(observed):
        null_vals = fit.data.filter(pl.col("term") == term)["estimate"].to_numpy()
        out_terms.append(term)
        out_p.append(_simulation_p_value(null_vals.astype(float), float(observed[term]), direction))
    return pl.DataFrame({"term": out_terms, "p_value": out_p})
