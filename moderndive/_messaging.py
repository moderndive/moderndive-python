"""Consistent, beginner-friendly messages and errors.

In the spirit of the R ``infer``/``cli`` style: a short summary line followed by
``→`` hint bullets that tell a newcomer what to do next. Informational messages
use a dedicated :class:`ModernDiveMessage` warning category so they're easy to
see and easy to silence (``warnings`` filters, or a function's ``quiet=`` flag).
"""

from __future__ import annotations

import warnings


class ModernDiveMessage(UserWarning):
    """An informational (non-error) message emitted by moderndive."""


def _format(summary: str, bullets: tuple[str, ...]) -> str:
    return "\n".join([summary, *[f"  → {b}" for b in bullets]])


def inform(summary: str, *bullets: str) -> None:
    """Emit a one-off, suppressible informational message (a summary + ``→`` hints)."""
    warnings.warn(_format(summary, bullets), ModernDiveMessage, stacklevel=3)


def helpful_error(summary: str, *bullets: str) -> str:
    """Build a beginner-friendly error string (a summary + ``→`` hint bullets).

    Use as ``raise ValueError(helpful_error("...", "do X", "or Y"))``.
    """
    return _format(summary, bullets)


def closest_name(name: str, names) -> str | None:
    """The likely intended name: one that starts with ``name`` (``bty`` for
    ``bty_avg``), else a close spelling (ratio 0.7 or more), else ``None``."""
    import difflib

    names = [str(n) for n in names]
    prefixed = [n for n in names if len(name) >= 2 and n.lower().startswith(name.lower())]
    if prefixed:
        return min(prefixed, key=len)
    close = difflib.get_close_matches(name, names, n=1, cutoff=0.7)
    return close[0] if close else None


def column_hints(missing, columns) -> list[str]:
    """Hint bullets for names that are not columns: a "Did you mean" for each
    close match, then the columns of the data (cut at 15)."""

    columns = [str(c) for c in columns]
    bullets = []
    for name in missing:
        close = closest_name(str(name), columns)
        if close:
            bullets.append(f"Did you mean `{close}` for `{name}`?")
    shown = ", ".join(columns[:15]) + (", ..." if len(columns) > 15 else "")
    bullets.append(f"Columns of the data: {shown}.")
    return bullets


def check_columns(data, names, *, summary: str | None = None) -> None:
    """Raise a helpful ``ValueError`` when any of ``names`` is not a column of
    ``data``. ``summary`` replaces the default first line."""
    if isinstance(names, str):
        names = [names]
    missing = [n for n in names if n not in data.columns]
    if not missing:
        return
    if summary is None:
        listed = ", ".join(f"`{n}`" for n in missing)
        summary = (
            f"{listed} {'is not a column' if len(missing) == 1 else 'are not columns'} of the data."
        )
    raise ValueError(helpful_error(summary, *column_hints(missing, data.columns)))


def check_data_frame(data, fn_name: str, *, arg: str = "data"):
    """Return ``data`` when it is a polars or pandas data frame; otherwise raise
    a ``TypeError`` that says what was passed and what to pass instead."""
    import polars as pl

    if isinstance(data, pl.DataFrame):
        return data
    try:
        import pandas as pd

        if isinstance(data, pd.DataFrame):
            return data
    except ImportError:  # pragma: no cover - pandas is a dependency
        pass
    if isinstance(data, pl.LazyFrame):
        raise TypeError(
            helpful_error(
                f"{fn_name}() needs a data frame, and `{arg}` is a polars LazyFrame "
                "(a plan, not data yet).",
                f"Call `.collect()` on it first: {fn_name}(lazy_frame.collect(), ...).",
            )
        )
    kind = type(data).__name__
    hint = (
        f"`{arg}` takes the whole table, not one column: pass the data frame itself."
        if "Series" in kind
        else f"Pass a polars or pandas data frame, for example {fn_name}(evals, ...)."
    )
    raise TypeError(
        helpful_error(f"{fn_name}() needs a data frame for `{arg}`, not a {kind}.", hint)
    )


def check_column_list(columns, fn_name: str, *, arg: str = "columns"):
    """``columns`` as a list: one name in a string becomes a list of one,
    with no warning (a string would otherwise be read letter by letter)."""
    if columns is None or isinstance(columns, list):
        return columns
    if isinstance(columns, str):
        return [columns]
    if isinstance(columns, tuple):
        return list(columns)
    raise TypeError(
        helpful_error(
            f"{fn_name}() needs `{arg}` as a list of column names, not a {type(columns).__name__}.",
            f'For example {arg}=["score", "age"].',
        )
    )


def check_distribution(obj, fn_name: str) -> None:
    """Stop with a hint when ``obj`` is not the output of ``calculate()``,
    ``fit()``, or ``assume()``: the step that was left out, by what was passed."""
    kind = type(obj).__name__
    if kind in ("Distribution", "FitResult", "TheoreticalDistribution") or hasattr(
        obj, "theory_tuple"
    ):
        return
    steps = {
        "Specification": "It got the output of specify(): add .hypothesize() (for a test), "
        '.generate(reps=1000), and .calculate(stat="mean").',
        "Hypothesis": 'It got the output of hypothesize(): add .generate(reps=1000) and .calculate(stat="mean").',
        "GeneratedReplicates": 'It got the output of generate(): add .calculate(stat="mean") (or .fit()).',
        "ObservedStatistic": "It got one observed statistic. Pass the simulated distribution "
        "(the result of generate() and calculate()), and the observed statistic as its own argument.",
    }
    hint = steps.get(
        kind,
        "Build one with specify(), generate(), and calculate(), "
        'for example specify(df, response="score").generate(reps=1000).calculate(stat="mean").',
    )
    raise TypeError(
        helpful_error(f"{fn_name}() needs a distribution of statistics, not a {kind}.", hint)
    )


def did_you_mean(value, options) -> list[str]:
    """A one-item hint list with the closest option to ``value``, or ``[]``."""
    if not isinstance(value, str):
        return []
    close = closest_name(value, options)
    return [f"Did you mean {close!r}?"] if close else []


def looks_like_percent(value) -> bool:
    """A whole number from 2 to 100 where a proportion belongs (95 for 0.95)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 1 < value <= 100
        and float(value).is_integer()
    )
