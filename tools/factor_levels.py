"""Store R factor columns as polars Enums, with R's level order.

The level order comes from ``tools/r_factor_levels.json``, which
``tools/export_factor_levels.R`` writes. R uses that order for the baseline
group of a regression and for the default ``order`` of a two-group statistic;
a plain string column would sort alphabetically instead.

``build_data.py`` and ``build_extra_data.py`` call :func:`apply_levels` before
they write each dataset. Run this file directly to apply the levels to the
Parquet files already in ``moderndive/data/``::

    uv run python tools/factor_levels.py
"""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl

TOOLS = Path(__file__).resolve().parent
LEVELS_FILE = TOOLS / "r_factor_levels.json"
DATA_DIR = TOOLS.parent / "moderndive/data"


def load_levels() -> dict[str, dict[str, list[str]]]:
    return json.loads(LEVELS_FILE.read_text())


def apply_levels(df: pl.DataFrame, name: str, levels: dict | None = None) -> pl.DataFrame:
    """Cast the R factor columns of dataset ``name`` to Enums in R's order.

    A value that is not one of R's levels raises an error, so a data change
    upstream cannot pass silently.
    """
    levels = load_levels() if levels is None else levels
    casts = []
    for col, lv in levels.get(name, {}).items():
        if col not in df.columns:
            raise KeyError(f"{name}: R factor column {col!r} is missing")
        casts.append(pl.col(col).cast(pl.Utf8).cast(pl.Enum(lv), strict=True))
    return df.with_columns(casts) if casts else df


def main() -> None:
    levels = load_levels()
    for name in sorted(levels):
        path = DATA_DIR / f"{name}.parquet"
        df = pl.read_parquet(path)
        out = apply_levels(df, name, levels)
        out.write_parquet(path, compression="zstd")
        changed = [c for c in out.columns if out.schema[c] != df.schema[c]]
        print(f"{name:28s} Enum columns: {', '.join(changed) or '(already Enum)'}")


if __name__ == "__main__":
    main()
