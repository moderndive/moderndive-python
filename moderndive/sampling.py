"""Repeated sampling helpers for the sampling activities (Chapter 7).

Mirrors the R ``moderndive`` functions ``rep_slice_sample()`` /
``rep_sample_n()``: draw ``reps`` samples from a data frame and stack them into
one long data frame with a ``replicate`` column (1..reps), so a grouped summary
computes one statistic per virtual sample.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ._messaging import check_columns, check_data_frame, helpful_error, looks_like_percent

__all__ = ["rep_slice_sample", "rep_sample_n"]


def _weights(data: pl.DataFrame, weight_by) -> np.ndarray | None:
    """Normalize ``weight_by`` (a column name or a sequence) into probabilities."""
    if weight_by is None:
        return None
    w = data[weight_by].to_numpy() if isinstance(weight_by, str) else np.asarray(weight_by, float)
    total = w.sum()
    if total <= 0:
        raise ValueError(helpful_error("weight_by must contain positive weights that sum to > 0."))
    return w / total


def rep_slice_sample(
    data: pl.DataFrame,
    n: int | None = None,
    *,
    prop: float | None = None,
    reps: int = 1,
    replace: bool = False,
    weight_by=None,
    seed: int | None = None,
) -> pl.DataFrame:
    """Take ``reps`` samples from ``data``.

    Give the sample size as either ``n`` (a count) or ``prop`` (a fraction of the
    rows, e.g. ``prop=0.5``). Returns a polars DataFrame with a leading
    ``replicate`` column identifying which sample each row belongs to. Set
    ``replace=True`` for sampling with replacement (bootstrap-style). ``weight_by``
    gives unequal selection probabilities — a column name or a sequence of
    weights. Pass ``seed`` for reproducibility.
    """
    if (n is None) == (prop is None):
        raise ValueError(
            helpful_error(
                "Specify exactly one of n= (a count) or prop= (a fraction).",
                "e.g. rep_slice_sample(df, n=50) or rep_slice_sample(df, prop=0.5).",
            )
        )
    data = check_data_frame(data, "rep_slice_sample")
    if not isinstance(data, pl.DataFrame):
        data = pl.from_pandas(data)
    for arg, value in (("n", n), ("prop", prop)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or value < 0
        ):
            raise ValueError(
                helpful_error(
                    f"`{arg}` must be a number, 0 or more, not {value!r}.",
                    "e.g. rep_slice_sample(df, n=50) or rep_slice_sample(df, prop=0.5).",
                )
            )
    if n is not None and int(n) != n:
        raise ValueError(
            helpful_error(f"`n` must be a whole number of rows, not {n}.", "e.g. n=50.")
        )
    if isinstance(reps, bool) or not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError(
            helpful_error(
                f"`reps` must be a whole number, 1 or more, not {reps!r}.", "e.g. reps=1000."
            )
        )
    if isinstance(weight_by, str):
        check_columns(data, weight_by)
    n_rows = data.height
    size = int(n) if n is not None else int(round(prop * n_rows))
    if not replace and size > n_rows:
        bullets = ["Take fewer rows, or pass replace=True to sample with replacement."]
        if looks_like_percent(prop):
            bullets.insert(
                0, f"`prop` is a fraction of the rows: prop={prop / 100:g} for {prop:g}%."
            )
        raise ValueError(
            helpful_error(
                f"cannot take a sample of size {size} without replacement from {n_rows} rows",
                *bullets,
            )
        )
    probs = _weights(data, weight_by)
    rng = np.random.default_rng(seed)

    samples = []
    for replicate in range(1, reps + 1):
        idx = rng.choice(n_rows, size=size, replace=replace, p=probs)
        sample = data[idx.tolist()].with_columns(
            pl.lit(replicate, dtype=pl.Int64).alias("replicate")
        )
        samples.append(sample)

    combined = pl.concat(samples)
    return combined.select(["replicate", *data.columns])


def rep_sample_n(
    data: pl.DataFrame,
    size: int | None = None,
    *,
    n: int | None = None,
    reps: int = 1,
    replace: bool = False,
    prob=None,
    seed: int | None = None,
) -> pl.DataFrame:
    """Take ``reps`` samples of ``size`` rows (older moderndive name).

    Like :func:`rep_slice_sample`, but the sample size is always a count, given
    as ``size`` as in R's ``rep_sample_n(tbl, size, ...)`` (``n=`` also works),
    and unequal selection weights are passed as ``prob`` (a column name or a
    sequence), matching the R ``rep_sample_n`` signature.
    """
    if (size is None) == (n is None):
        raise ValueError(
            helpful_error(
                "Give the sample size once, as size= (R's name) or n=.",
                "e.g. rep_sample_n(df, size=50, reps=33).",
            )
        )
    count = size if size is not None else n
    return rep_slice_sample(data, n=count, reps=reps, replace=replace, weight_by=prob, seed=seed)
