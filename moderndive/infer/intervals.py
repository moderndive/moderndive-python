"""Confidence intervals from a simulated (bootstrap) distribution."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from .._messaging import check_distribution, did_you_mean, helpful_error, looks_like_percent

if TYPE_CHECKING:
    from .core import Distribution

_TYPES = {
    "percentile": "percentile",
    "se": "se",
    "standard error": "se",
    "bias-corrected": "bias-corrected",
    "bias_corrected": "bias-corrected",
    "bc": "bias-corrected",
    "bootstrap-t": "bootstrap-t",
    "bootstrap_t": "bootstrap-t",
    "studentized": "bootstrap-t",
}

_TYPE_ERROR = "type must be 'percentile', 'se', 'bias-corrected', or 'bootstrap-t'"


def _bootstrap_t(distribution: Distribution, level: float, point_estimate) -> tuple[float, float]:
    """The bootstrap-t (studentized) interval. Not in R infer.

    Each replicate gives ``t_b = (stat_b - estimate) / se_b``, with ``se_b`` from
    the same resampled rows as ``stat_b``. With ``q_lo`` and ``q_hi`` the
    ``(1-level)/2`` and ``(1+level)/2`` quantiles of the ``t_b``, the interval is
    ``estimate - q_hi * se`` to ``estimate - q_lo * se``: the low quantile sets
    the upper end. Replicates with no finite ``t_b`` (``se_b`` is 0 or missing)
    are dropped with a warning.
    """
    from .core import ObservedStatistic

    if not 0 < level < 1:
        raise ValueError("The value of `level` must be between 0 and 1, non-inclusive.")
    if not isinstance(point_estimate, ObservedStatistic):
        raise ValueError(
            "type='bootstrap-t' needs `point_estimate` from calculate() on the "
            "observed data (it carries the standard error), not a number"
        )
    if distribution.replicate_se is None:
        raise ValueError(
            "type='bootstrap-t' needs a bootstrap distribution of a 'mean', 'prop', "
            "'diff in means', or 'diff in props' from generate(type='bootstrap')"
        )
    if point_estimate.se is None or point_estimate.stat != distribution.stat:
        raise ValueError(
            f"`point_estimate` must be the observed {distribution.stat!r}, "
            f"not {point_estimate.stat!r}"
        )
    estimate = float(point_estimate.value)
    se = float(point_estimate.se)
    if not (np.isfinite(estimate) and np.isfinite(se) and se > 0):
        return float("nan"), float("nan")
    stats = np.asarray(distribution.stats, dtype=float)
    ses = np.asarray(distribution.replicate_se, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_values = (stats - estimate) / ses
    usable = np.isfinite(t_values)
    dropped = int((~usable).sum())
    if dropped:
        warnings.warn(
            f"{dropped} replicates had a standard error of 0 or a missing value and "
            "were removed when calculating the bootstrap-t interval.",
            UserWarning,
            stacklevel=4,
        )
    t_values = t_values[usable]
    if t_values.size == 0:
        return float("nan"), float("nan")
    q_lo, q_hi = np.quantile(t_values, [(1 - level) / 2, (1 + level) / 2])
    return float(estimate - q_hi * se), float(estimate - q_lo * se)


def _remove_missing(stats: np.ndarray) -> np.ndarray:
    """Drop ``NaN`` statistics with R infer's warning (``remove_missing_estimates``)."""
    missing = np.isnan(stats)
    if missing.any():
        warnings.warn(
            f"{int(missing.sum())} estimates were missing and were removed when "
            "calculating the confidence interval.",
            UserWarning,
            stacklevel=4,
        )
    return stats[~missing]


def _interval(stats: np.ndarray, level: float, type: str, point_estimate) -> tuple[float, float]:
    """One interval from a vector of simulated statistics, as R infer computes it."""
    from scipy.stats import norm

    if not 0 < level < 1:
        raise ValueError("The value of `level` must be between 0 and 1, non-inclusive.")
    kind = _TYPES.get(type)
    if kind is None:
        raise ValueError(
            helpful_error(
                _TYPE_ERROR,
                *did_you_mean(type, ["percentile", "se", "bias-corrected", "bootstrap-t"]),
            )
        )
    if kind == "bootstrap-t":
        raise ValueError(
            "type='bootstrap-t' needs a bootstrap distribution from calculate() "
            "(not fit() or assume())"
        )
    if kind != "percentile" and point_estimate is None:
        raise ValueError(
            helpful_error(
                f"type={type!r} requires `point_estimate`",
                'Pass the observed statistic: obs = specify(...).calculate(stat="mean"), then '
                f'get_confidence_interval(boot, type="{type}", point_estimate=obs).',
            )
        )
    stats = _remove_missing(np.asarray(stats, dtype=float))
    if stats.size == 0:
        # R's quantile() of no estimates gives NA for both ends.
        return float("nan"), float("nan")
    if kind == "bias-corrected" and np.isnan(float(point_estimate)):
        # R: mean(estimates <= NaN) is NA, so both ends are NA (not a zero-width interval).
        return float("nan"), float("nan")
    if kind == "percentile":
        lower, upper = np.quantile(stats, [(1 - level) / 2, (1 + level) / 2])
    elif kind == "se":
        z = float(norm.ppf((1 + level) / 2))
        se = float(np.std(stats, ddof=1))
        lower = float(point_estimate) - z * se
        upper = float(point_estimate) + z * se
    else:
        # R infer's ci_bias_corrected(): the share of replicates at or below the
        # estimate (ties count), then shifted percentiles.
        p = float(np.mean(stats <= float(point_estimate)))
        with np.errstate(divide="ignore"):
            z0 = float(norm.ppf(p))
        probs = norm.cdf(2 * z0 + norm.ppf([(1 - level) / 2, (1 + level) / 2]))
        lower, upper = np.quantile(stats, probs)
    return float(lower), float(upper)


def get_confidence_interval(
    distribution: Distribution,
    level: float = 0.95,
    type: str | None = None,
    *,
    point_estimate: float | None = None,
) -> pl.DataFrame:
    """Return a one-row frame with ``lower_ci`` and ``upper_ci``.

    - ``type="percentile"`` (the default for a simulated distribution): the
      ``(1-level)/2`` and ``(1+level)/2`` quantiles (R's ``quantile()`` type 7).
    - ``type="se"``: ``point_estimate ± z* · SE`` where SE is the SD of the
      bootstrap distribution (requires ``point_estimate``).
    - ``type="bias-corrected"``: R infer's bias-corrected percentiles (requires
      ``point_estimate``).
    - ``type="bootstrap-t"`` (also ``"studentized"``): the bootstrap-t interval,
      for a bootstrap of a ``mean``, ``prop``, ``diff in means``, or
      ``diff in props``. ``point_estimate`` must be the observed statistic from
      ``calculate()``, which carries its standard error. Not in R infer.

    For an ``assume()`` distribution the interval is theory-based (``type="se"``)
    and ``point_estimate`` must be the observed statistic from ``calculate()``.
    """
    check_distribution(distribution, "get_confidence_interval")
    if looks_like_percent(level):
        raise ValueError(
            helpful_error(
                "The value of `level` must be between 0 and 1, non-inclusive.",
                f"A percentage goes in as a proportion: level={level / 100:g}.",
            )
        )
    if hasattr(distribution, "theory_tuple"):  # an assume() distribution
        return distribution.get_confidence_interval(
            level, "se" if type is None else type, point_estimate=point_estimate
        )
    if hasattr(distribution, "is_distribution"):  # a fit() distribution
        return get_fit_confidence_interval(
            distribution, level=level, type=type, point_estimate=point_estimate
        )
    kind = "percentile" if type is None else type
    if _TYPES.get(kind) == "bootstrap-t":
        lower, upper = _bootstrap_t(distribution, level, point_estimate)
    else:
        lower, upper = _interval(distribution.stats, level, kind, point_estimate)
    return pl.DataFrame({"lower_ci": [lower], "upper_ci": [upper]})


def get_fit_confidence_interval(
    fit, level: float = 0.95, type: str | None = None, point_estimate=None
) -> pl.DataFrame:
    """Per-term confidence intervals from a bootstrap fit distribution.

    Rows follow the terms sorted by name, as R's ``group_by(term)`` does.
    ``point_estimate`` is the observed :class:`FitResult` (needed for
    ``type="se"`` and ``"bias-corrected"``, as in R).
    """
    kind = "percentile" if type is None else type
    observed = None
    if point_estimate is not None:
        observed = {r["term"]: r["estimate"] for r in point_estimate.data.iter_rows(named=True)}
    terms, lowers, uppers = [], [], []
    for term in sorted(fit.data["term"].unique().to_list()):
        stats = fit.data.filter(pl.col("term") == term)["estimate"].to_numpy()
        pe = None if observed is None else observed[term]
        lower, upper = _interval(stats, level, kind, pe)
        terms.append(term)
        lowers.append(lower)
        uppers.append(upper)
    return pl.DataFrame({"term": terms, "lower_ci": lowers, "upper_ci": uppers})
