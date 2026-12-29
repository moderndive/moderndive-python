"""tools/check_data_values.py finds value, missing-value, and level-order drift."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import moderndive as md

_spec = importlib.util.spec_from_file_location(
    "check_data_values", Path(__file__).parents[1] / "tools" / "check_data_values.py"
)
cdv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cdv)


def _export(name: str) -> dict:
    """What tools/export_r_values.R writes for a dataset equal to the bundled one."""
    df = md.load_dataset(name)
    cols = {c: cdv._normalize(df[c]).to_list() for c in df.columns}
    levels = {
        c: df.schema[c].categories.to_list()
        for c in df.columns
        if df.schema[c].__class__.__name__ == "Enum"
    }
    return {"columns": cols, "levels": levels}


def test_matching_data_passes(tmp_path):
    (tmp_path / "gss.json").write_text(json.dumps(_export("gss")))
    assert cdv.main(["x", str(tmp_path)]) == 0


def test_drift_is_reported(tmp_path, capsys):
    ref = _export("gss")
    ref["columns"]["hours"][0] += 1  # a changed value
    ref["columns"]["age"][1] = None  # a new missing value
    ref["levels"]["partyid"] = ["ind", "dem", "rep", "other", "DK"]  # reordered levels
    ref["levels"]["year"] = ["2000"]  # a factor in R, a number here
    (tmp_path / "gss.json").write_text(json.dumps(ref))
    assert cdv.main(["x", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "`hours`: 1 values" in out
    assert "`age`: 0 values and 1 missing" in out
    assert "`partyid` levels differ" in out
    assert "`year` is a factor in R" in out


def test_shape_and_column_changes_are_reported():
    ref = _export("gss")
    ref["columns"]["hours"] = ref["columns"]["hours"][:-1]
    ref["columns"] = {"new_col": [1], **ref["columns"]}
    issues = cdv.compare("gss", ref)
    assert any("columns differ" in i for i in issues)
    assert any("499 rows in R" in i for i in issues)


def test_unbundled_dataset_and_empty_folder(tmp_path):
    assert cdv.compare("no_such_dataset", {"columns": {}}) == []
    assert cdv.main(["x", str(tmp_path)]) == 2


def test_dates_times_and_durations_normalize():
    import datetime as dt

    import polars as pl

    s = pl.Series("t", [dt.datetime(1970, 1, 1, 0, 0, 2)])
    assert cdv._normalize(s).to_list() == [2.0]
    assert cdv._normalize(pl.Series("d", [dt.timedelta(seconds=3)])).to_list() == [3.0]
    assert cdv._normalize(pl.Series("h", [dt.time(0, 0, 4)])).to_list() == [4.0]
    assert cdv._normalize(pl.Series("s", [dt.date(2026, 1, 2)])).to_list() == ["2026-01-02"]
