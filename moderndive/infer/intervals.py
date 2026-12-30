"""Confidence intervals from a simulated (bootstrap) distribution."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from .core import Distribution

_TYPES = {
    "percentile": "percentile",
    "se": "se",
    "standard error": "se",
    "bias-corrected": "bias-corrected",
    "bias_corrected": "bias-corrected",
    "bc": "bias-corrected",
}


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
        raise ValueError("type must be 'percentile', 'se', or 'bias-corrected'")
    if kind != "percentile" and point_estimate is None:
        raise ValueError(f"type={type!r} requires `point_estimate`")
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

    For an ``assume()`` distribution the interval is theory-based (``type="se"``)
    and ``point_estimate`` must be the observed statistic from ``calculate()``.
    """
    if hasattr(distribution, "theory_tuple"):  # an assume() distribution
        return distribution.get_confidence_interval(
            level, "se" if type is None else type, point_estimate=point_estimate
        )
    if hasattr(distribution, "is_distribution"):  # a fit() distribution
        return get_fit_confidence_interval(
            distribution, level=level, type=type, point_estimate=point_estimate
        )
    lower, upper = _interval(
        distribution.stats, level, "percentile" if type is None else type, point_estimate
    )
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
