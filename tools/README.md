# Maintenance tooling

Scripts that keep the Python package in sync with the upstream R packages
(`moderndive`, `infer`) and the source data packages.

## Regenerating the bundled datasets

The `load_*()` datasets are bundled as zstd Parquet under `moderndive/data/`,
generated from the R packages. To refresh them after an upstream data change:

```bash
# 1. Export the datasets from R to CSV (needs R + the upstream packages installed)
Rscript tools/export_pilot_data.R    # core book datasets
Rscript tools/export_extra_data.R    # full-parity datasets + gss

# 2. Record R's factor levels (pass the R moderndive repo's data/ folder to read
#    the development version's .rda files; leave it out to use the installed one)
Rscript tools/export_factor_levels.R ../moderndive/data > tools/r_factor_levels.json

# 3. Convert the CSVs to typed Parquet under moderndive/data/; factor columns
#    become polars Enum columns with R's level order
uv run python tools/build_data.py /tmp/pilot_csv
uv run python tools/build_extra_data.py

# 4. Confirm names, dimensions, values, and levels still match upstream (below)
```

`uv run python tools/factor_levels.py` reapplies `r_factor_levels.json` to the
bundled Parquet files in place, without a full rebuild.

`early_january_2023_weather` is **derived** from `weather` inside `build_data.py`
(the CRAN release of R `moderndive` ships those measurement columns as all-`NA`;
the development version equals the derived table).

## Parity drift checking

Upstream can add/rename datasets or functions. These tools surface that:

- `parity_probe.R` — dumps the current upstream structure (versions, exported
  objects, dataset dims + columns for `moderndive`/`infer`) as JSON.
- `check_parity.py` — compares that JSON against (a) the Python package's bundled
  datasets and (b) `parity_manifest.json`, reporting any drift; exits non-zero
  when drift is found.
- `parity_manifest.json` — the last-reviewed upstream snapshot (the provenance the
  bundled data + API were built against).

Run it locally:

```bash
Rscript tools/parity_probe.R > /tmp/upstream.json
uv run python tools/check_parity.py /tmp/upstream.json            # report drift
uv run python tools/check_parity.py /tmp/upstream.json --update-manifest  # accept current upstream
```

The **Parity drift** GitHub workflow (`.github/workflows/parity-drift.yml`) runs
this weekly against the latest upstream `main` and opens/updates a GitHub issue
when drift appears. After porting an upstream change, refresh the data (above) and
run `--update-manifest` to record the new baseline.

Values are checked too: `export_r_values.R` writes each `moderndive`/`infer`
dataset as JSON, and `check_data_values.py` compares it with the bundled copy,
value for value, and checks each factor column's level order. The drift
workflow runs both.

```bash
Rscript tools/export_r_values.R /tmp/r_values
uv run python tools/check_data_values.py /tmp/r_values
```

## R reference results for the tests

Tests compare the Python results with R output saved under `tests/fixtures/`.
Rerun a script after an upstream change, then run the tests:

- `viz_reference.R` (with `make_viz_inputs.py`): plot geometry.
- `parity_reference.R` (with `make_parity_inputs.py`): intervals, p-values,
  `assume()`, the test wrappers, `fit()`, regression tables, `tidy_summary()`,
  grouped correlations.
- `edge_reference.R`: R's spline and interpolation steps, edge-case summaries,
  and 40 random small datasets through the test wrappers.

The test suite also asserts (via `tests/test_parity_manifest.py`) that every
`moderndive`/`infer` dataset in the manifest is present in the package with
matching dimensions, so a botched data regeneration fails CI immediately.
