"""Compare each bundled dataset with R's copy, value by value and level by level.

``tools/check_parity.py`` checks names and dimensions; this checks the values
themselves, and that each factor column is an ``Enum`` with R's level order.

    Rscript tools/export_r_values.R /tmp/r_values
    uv run python tools/check_data_values.py /tmp/r_values

Prints a Markdown report and exits 1 when any dataset differs. Datasets that R
has and the package does not bundle are left to ``check_parity.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

import moderndive as md

TOL = 1e-6  # relative; R writes doubles with 15 significant digits


def _normalize(s: pl.Series) -> pl.Series:
    """One comparable type per column: numbers as Float64, the rest as text."""
    dtype = s.dtype
    if isinstance(dtype, pl.Datetime):
        return (s.dt.epoch("ms").cast(pl.Float64) / 1000).alias(s.name)
    if isinstance(dtype, pl.Duration):
        return s.dt.total_seconds().cast(pl.Float64)
    if dtype == pl.Time:
        return (s.cast(pl.Int64) / 1e9).alias(s.name)
    if dtype.is_numeric() or dtype == pl.Boolean:
        return s.cast(pl.Float64)
    return s.cast(pl.Utf8)


def compare(name: str, ref: dict) -> list[str]:
    """Differences between the bundled dataset ``name`` and R's export."""
    try:
        py = md.load_dataset(name)
    except (KeyError, ValueError, FileNotFoundError):
        return []  # not bundled: check_parity.py reports it
    cols = ref["columns"]
    issues = []
    if list(cols) != py.columns:
        issues.append(f"columns differ: R {list(cols)} vs Python {py.columns}")
    for col, values in cols.items():
        if col not in py.columns:
            continue
        p = _normalize(py[col])
        r = pl.Series(col, values, strict=False)
        r = r.cast(pl.Float64, strict=False) if p.dtype == pl.Float64 else r.cast(pl.Utf8)
        if r.len() != p.len():
            issues.append(f"`{col}`: {r.len()} rows in R, {p.len()} in Python")
            continue
        na = int((r.is_null() != p.is_null()).sum())
        both = r.is_not_null() & p.is_not_null()
        if p.dtype == pl.Float64:
            bad = ((r - p).abs() > TOL * (1 + r.abs())) & both
        else:
            bad = (r != p) & both
        n_bad = int(bad.fill_null(False).sum())
        if na or n_bad:
            issues.append(f"`{col}`: {n_bad} values and {na} missing values differ")
    for col, levels in (ref.get("levels") or {}).items():
        if col not in py.columns:
            continue
        dtype = py.schema[col]
        if not isinstance(dtype, pl.Enum):
            issues.append(f"`{col}` is a factor in R but {dtype} in Python")
        elif dtype.categories.to_list() != list(levels):
            issues.append(
                f"`{col}` levels differ: R {levels} vs Python {dtype.categories.to_list()}"
            )
    return issues


def main(argv: list[str]) -> int:
    folder = Path(argv[1] if len(argv) > 1 else "r_values")
    files = sorted(folder.glob("*.json"))
    if not files:
        print(f"No R exports in {folder}; run tools/export_r_values.R first.")
        return 2
    report = []
    for f in files:
        issues = compare(f.stem, json.loads(f.read_text()))
        if issues:
            report.append(f"### `{f.stem}`\n" + "\n".join(f"- {i}" for i in issues))
    if report:
        print("## Bundled data differs from R\n")
        print("\n\n".join(report))
        print(
            "\nRefresh the data (tools/README.md) or record the difference in "
            "doc/r-compatibility.md."
        )
        return 1
    print(f"All {len(files)} R datasets match the bundled copies value for value.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
