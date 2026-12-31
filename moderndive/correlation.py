"""Correlation and population-spread helpers mirroring the R ``moderndive`` package.

- :func:`get_correlation` ~ ``moderndive::get_correlation`` (one or more predictors)
- :func:`pop_sd`          ~ ``moderndive::pop_sd`` (population standard deviation)
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ._messaging import check_columns, helpful_error, inform

__all__ = ["get_correlation", "pop_sd"]


def _parse_formula(formula: str) -> tuple[str, list[str]]:
    """Resolve ``"y ~ x1 + x2"`` into the outcome name and a list of predictors."""
    if "~" not in formula:
        raise ValueError(
            helpful_error(
                f"formula must look like 'y ~ x' (or 'y ~ x1 + x2'), got {formula!r}.",
                "Put the outcome on the left of ~ and one or more predictors on the right.",
            )
        )
    lhs, rhs = (part.strip() for part in formula.split("~", 1))
    predictors = [v.strip() for v in rhs.split("+") if v.strip()]
    if not lhs or not predictors:
        raise ValueError(
            helpful_error(
                f"formula must name an outcome and at least one predictor, got {formula!r}.",
                "Example: 'mpg ~ wt' or 'mpg ~ wt + hp'.",
            )
        )
    return lhs, predictors


_CORR_METHODS = ("pearson", "spearman", "kendall")


def _correlate(x_vals, y_vals, method: str) -> float:
    """Correlation coefficient between two numpy arrays for the chosen method."""
    if method == "pearson":
        return float(np.corrcoef(x_vals, y_vals)[0, 1])
    from scipy import stats

    fn = stats.spearmanr if method == "spearman" else stats.kendalltau
    return float(fn(x_vals, y_vals).statistic)


def _ungroup(data) -> tuple[pl.DataFrame, list[str]]:
    """Split grouped data into the frame and its grouping column names.

    Accepts a polars ``DataFrame.group_by(...)`` result, a pandas
    ``DataFrame.groupby(...)`` result, or a plain polars/pandas frame (no groups).
    """
    if isinstance(data, pl.dataframe.group_by.GroupBy):
        keys = list(data.by)
        if data.named_by or not all(isinstance(k, str) for k in keys):
            raise TypeError(
                helpful_error(
                    "get_correlation() needs grouping by column names.",
                    'Use df.group_by("col") or df.group_by("col1", "col2").',
                )
            )
        return data.df, keys
    obj = getattr(data, "obj", None)
    if obj is not None and hasattr(data, "keys"):  # pandas DataFrameGroupBy
        keys = data.keys if isinstance(data.keys, list) else [data.keys]
        frame = pl.from_pandas(obj)
        # Keep a pandas Categorical's category order (polars sorts its own
        # Categorical by value).
        frame = frame.with_columns(
            [
                pl.col(c).cast(pl.Utf8).cast(pl.Enum([str(v) for v in obj[c].cat.categories]))
                for c in obj.columns
                if str(obj[c].dtype) == "category"
            ]
        )
        return frame, [str(k) for k in keys]
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    return df, []


def get_correlation(
    data,
    formula: str | None = None,
    *,
    x: str | None = None,
    y: str | None = None,
    method: str = "pearson",
    na_rm: bool = True,
    wide: bool = False,
    quiet: bool = False,
) -> pl.DataFrame:
    """Correlation between an outcome and one or more predictors.

    Mirrors ``moderndive::get_correlation``. Give the variables either as a
    formula (``"y ~ x"`` or ``"y ~ x1 + x2 + x3"``) or, for a single predictor,
    via ``x=`` and ``y=``.

    ``method`` is ``"pearson"`` (default), ``"spearman"`` (rank correlation), or
    ``"kendall"`` (rank concordance). ``na_rm`` drops rows with a null in either
    column before computing (per predictor pair); set ``na_rm=False`` to keep
    them (yielding ``nan`` if any are present).

    With **one** predictor the result is a 1-row frame with a ``cor`` column.
    With **multiple** predictors the result is long by default — columns
    ``predictor`` and ``cor`` (one row each) — or pass ``wide=True`` for one
    column per predictor.

    A short note points to a full pairwise correlation matrix when there are
    multiple predictors; silence it with ``quiet=True``.

    Grouped data (``df.group_by("g")``, as R's ``group_by()``) gives one
    correlation per group: the grouping columns come first, in the groups' level
    order (an Enum's category order, otherwise sorted, nulls last), as in R.
    """
    if method not in _CORR_METHODS:
        raise ValueError(
            helpful_error(
                f"method must be one of {_CORR_METHODS}, got {method!r}.",
                "Use 'pearson' (linear), 'spearman' (rank), or 'kendall'.",
            )
        )
    df, groups = _ungroup(data)

    if formula is not None:
        if x is not None or y is not None:
            raise ValueError(
                helpful_error(
                    "Pass either a formula or x=/y=, not both.",
                    "Use a formula ('y ~ x') for one or more predictors, or x=/y= for one.",
                )
            )
        outcome, predictors = _parse_formula(formula)
    else:
        if x is None or y is None:
            raise ValueError(
                helpful_error(
                    "Provide a formula ('y ~ x') or both x= and y=.",
                    "For several predictors use a formula: 'y ~ x1 + x2'.",
                )
            )
        outcome, predictors = y, [x]

    missing = [c for c in [outcome, *predictors, *groups] if c not in df.columns]
    check_columns(df, missing, summary=f"Column(s) not found in the data: {', '.join(missing)}.")
    text = [
        c
        for c in [outcome, *predictors]
        if not (df.schema[c].is_numeric() or df.schema[c] == pl.Boolean)
    ]
    if text:
        raise ValueError(
            helpful_error(
                f"A correlation needs two numeric variables, and {', '.join(f'`{c}`' for c in text)} "
                f"{'holds' if len(text) == 1 else 'hold'} text.",
                "Name numeric columns, or compare groups with get_regression_table() "
                'of md.ols("y ~ group", data=df).fit().',
            )
        )

    def _cors(frame: pl.DataFrame) -> dict[str, float]:
        out: dict[str, float] = {}
        for predictor in predictors:
            pair = frame.select(predictor, outcome)
            if na_rm:
                pair = pair.drop_nulls()
            out[predictor] = _correlate(
                pair[predictor].to_numpy(), pair[outcome].to_numpy(), method
            )
        return out

    if len(predictors) > 1 and not quiet:
        inform(
            f"Computing correlations of `{outcome}` against {len(predictors)} predictors.",
            "For a full pairwise matrix (incl. predictor–predictor correlations), "
            "use `df.to_pandas().corr()`.",
            "Pass quiet=True to silence this message.",
        )

    if groups:
        keys = df.select(groups).unique().sort(groups, nulls_last=True)
        rows = []
        for key in keys.iter_rows(named=True):
            mask = pl.all_horizontal(
                [pl.col(g).is_null() if v is None else pl.col(g) == v for g, v in key.items()]
            )
            cors = _cors(df.filter(mask))
            if len(predictors) == 1:
                rows.append({**key, "cor": cors[predictors[0]]})
            elif wide:
                rows.append({**key, **cors})
            else:
                rows.extend({**key, "predictor": p, "cor": cors[p]} for p in predictors)
        out = pl.DataFrame(rows)
        return out.with_columns([pl.col(g).cast(df.schema[g]) for g in groups])

    cors = _cors(df)
    if len(predictors) == 1:
        return pl.DataFrame({"cor": [cors[predictors[0]]]})
    if wide:
        return pl.DataFrame({predictor: [cors[predictor]] for predictor in predictors})
    return pl.DataFrame(
        {"predictor": predictors, "cor": [cors[predictor] for predictor in predictors]}
    )


def pop_sd(x) -> float:
    """Population standard deviation (divides by ``n``, not ``n - 1``).

    Mirrors ``moderndive::pop_sd``. Accepts a polars Series, list, numpy array,
    or any sequence; nulls/NaNs are dropped before computing.
    """
    if isinstance(x, (pl.DataFrame, pl.LazyFrame)) or type(x).__name__ == "DataFrame":
        raise TypeError(
            helpful_error(
                "pop_sd() takes one column, not a whole data frame.",
                'Pass the column: pop_sd(df["score"]), or inside polars, '
                'df.select(pl.col("score").std(ddof=0)).',
            )
        )
    if isinstance(x, pl.Series):
        if not x.dtype.is_numeric():
            raise TypeError(
                helpful_error(
                    f"pop_sd() needs numbers, and `{x.name}` holds "
                    f"{'text' if x.dtype in (pl.String, pl.Categorical) or isinstance(x.dtype, pl.Enum) else x.dtype}.",
                    'Pass a numeric column, for example pop_sd(df["score"]).',
                )
            )
        values = x.drop_nulls().to_numpy().astype(float)
    else:
        try:
            values = np.asarray(list(x), dtype=float)
        except (TypeError, ValueError):
            raise TypeError(
                helpful_error(
                    "pop_sd() needs numbers, and some values are not numbers.",
                    "Pass a numeric column or a list of numbers, for example pop_sd([2, 4, 6]).",
                )
            ) from None
    values = values[~np.isnan(values)]
    if values.size == 0:
        # R's pop_sd() gives NaN here too; say why instead of numpy's warning.
        inform(
            "pop_sd() got no values (or only missing ones), so the result is NaN.",
            "Check the step that made the column, for example a filter that kept no rows.",
        )
        return float("nan")
    return float(np.std(values, ddof=0))
