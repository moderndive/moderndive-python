"""``View()``: render a data frame as an interactive table.

The Python analog of R ``moderndive::View()``. In a notebook or Quarto document
it renders an interactive DataTables widget (search / sort / paginate) via the
optional ``itables`` package — the Python counterpart of R's ``DT::datatable()``
(both wrap the same DataTables.net library). If ``itables`` isn't installed it
falls back to returning the data frame for normal display.
"""

from __future__ import annotations

import importlib.util

import polars as pl

from ._messaging import inform

__all__ = ["View"]


def _itables_available() -> bool:
    """Whether the optional ``itables`` dependency is importable (wrapped for testing)."""
    return importlib.util.find_spec("itables") is not None


def _render_datatable(frame, title):  # pragma: no cover - exercised via View() in tests
    """Render ``frame`` as an interactive DataTables widget via itables."""
    from itables import show

    return show(frame, caption=title)


def _as_frame(x):
    """Coerce ``x`` to a polars/pandas frame for display (leave frames untouched)."""
    if isinstance(x, pl.DataFrame):
        return x
    if type(x).__module__.startswith("pandas") and type(x).__name__ == "DataFrame":
        return x
    if type(x).__module__.startswith("pandas") and type(x).__name__ in ("Series", "Index"):
        # pl.DataFrame() refuses a pandas Series or Index; go through polars' Series.
        return pl.from_pandas(x).to_frame()
    return pl.DataFrame(x)


def View(
    x,
    title: str | None = None,
    n: int = 1000,
    full: bool = False,
    seed: int | None = None,
    quiet: bool = False,
):
    """Display a data frame as an interactive table (search, sort, paginate).

    In a notebook / Quarto context this renders an interactive table via the
    optional ``itables`` package (install with ``pip install "moderndive[view]"``).
    Without ``itables`` it returns the data frame so it still displays. Accepts a
    polars or pandas DataFrame (or anything coercible to one). ``title`` is shown
    as the table caption.

    As in R ``moderndive::View()``, a frame with more than ``n`` rows (default
    1,000) shows a random sample of ``n`` rows, kept in their original order,
    with a message and a caption that say so. ``full=True`` shows every row,
    ``seed`` makes the sample reproducible, and ``quiet=True`` drops the message.
    """
    import numpy as np

    frame = _as_frame(x)
    n_rows = len(frame)
    if not full and n_rows > n:
        idx = np.sort(np.random.default_rng(seed).choice(n_rows, size=n, replace=False))
        frame = frame[idx.tolist()] if isinstance(frame, pl.DataFrame) else frame.iloc[idx]
        if not quiet:
            inform(
                f"Showing a random sample of {n:,} of {n_rows:,} rows so the interactive "
                "table stays fast.",
                "Use full=True for all rows, n=<number> to resize the sample, "
                "seed=<number> to make it reproducible, or quiet=True to silence this message.",
            )
        sample_note = f" \u2014 random sample of {n:,} of {n_rows:,} rows"
        title = (title or "Data") + sample_note
    if _itables_available():
        return _render_datatable(frame, title)
    inform(
        "itables isn't installed, so View() can't render an interactive table.",
        'Install it with: pip install "moderndive[view]".',
        "Returning the data frame so it still displays.",
    )
    return frame
