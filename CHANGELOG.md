# Changelog

<!--
Conventions: group entries under ### Added / ### Changed / ### Fixed.
ANY behavior change that could alter existing users' results is a BREAKING change
and MUST go in a dedicated, top-of-version "### ⚠️ Breaking changes" section that
states (a) exactly what changed, (b) how to restore the previous behavior, and
(c) why. Breaking changes require a minor/major version bump, never a patch.
-->

## Unreleased

## 0.5.3 (2026-12-30)

### Added

- **`tests/test_invariants.py`**: rules that every result must follow, checked
  over a grid of distributions, extreme statistics, directions, and both
  engines (theory p-values against their tails, shading geometry against the
  drawn curve and the p-value, simulation p-values, interval definitions).
  `tests/test_edge_inputs.py` covers degenerate inputs.

### Fixed

- **A `NaN` observed statistic is now an error** in `get_p_value()` on a
  simulated distribution. It gave a p-value of 0; R stops too.
- **A bias-corrected interval with a `NaN` estimate is `NaN`, `NaN`**, as in R.
  It gave a zero-width interval. An interval with no estimates left is also
  `NaN`, `NaN` (it was a NumPy `IndexError`).
- **`visualize()` leaves out `NaN` statistics with R's warning** ("`NaN`s have
  been omitted from visualization"), and infinite ones with a similar warning.
  Both stopped with a plotly error.
- **A group with one observation** in a two-sample t setup gives a clear error
  ("at least 2 observations"), as R's `t.test()` does, in place of a
  `TypeError`.

- **Theory-curve shading when the observed statistic lies past the curve**
  (#24). The theory curve spans its 0.1% to 99.9% quantiles and widens to
  include the observed statistic, but the shading was built on the first
  curve: a tail past it ran backward from the old edge with zero height, and a
  right tail from a far-left statistic left a gap. Shading now runs left to
  right inside the curve as drawn and sits on the redrawn curve. A tail with no
  width there is empty. Over a much wider range, the redrawn curve keeps its
  first points, so it still shows its peak (before, t with 1 df at the 1e-6
  quantile lost it). R `infer` has the same flaw; this is an intentional
  difference. Reported by Massimiliano Brighindi.
- **Two-sided shading with a very narrow tail** keeps its x values in order:
  infer's nudge of the left tail's last point no longer passes the point before
  it.
- **Two-sided theory p-values are capped at 1.** For F with 1 and 1 df at 1,
  rounding gave 1.0000000000000002. A `NaN` statistic still gives `NaN`.

## 0.5.2 (2026-12-30)

### Fixed

- **Two-sided shading on an F or chi-square theory curve now matches the
  p-value.** `shade_p_value(direction="two-sided")` on a `method="theoretical"`
  plot shaded the second tail from minus the observed statistic, as R `infer`
  1.1.0 does. That is right for the symmetric t and z curves, but on F and
  chi-square it shaded the wrong area: for chi-square with 4 df and x = 1, the
  p-value is 0.180 but the shaded tails held 0.910 of the curve. The second
  border is now the point with the same tail probability on the other side
  (8.038 in that example), and a border past the drawn curve shades nothing.
  t and z plots, simulation plots, and all p-values are unchanged. This is an
  intentional difference from R `infer`. Reported by Massimiliano Brighindi.

## 0.5.1 (2026-12-30)

### Fixed

- **Two-sided theory-based p-values far in the upper tail are no longer 0.**
  `get_p_value(..., direction="two-sided")` on an `assume()` distribution
  computed `2 * min(cdf, 1 - cdf)`, as R `infer` 1.1.0 does. When the CDF
  rounds to 1 (for example t = 12.19633 on 113 df), that gave exactly 0, which
  is wrong for a continuous distribution. It now uses the survival function for
  the upper tail, `2 * min(cdf, sf)`, and returns 2.41e-22 for that case. Only
  p-values that were below about 1e-16 change. This is an intentional
  difference from R `infer`, which still returns 0. Reported by Massimiliano
  Brighindi.

## 0.5.0 (2026-12-29)

### Added

- **`fit(family=..., weights=..., offset=..., **kwargs)`** on `specify()`,
  `hypothesize()`, and `generate()` results. These are the arguments that R
  `infer`'s `fit()` passes on to `glm()`: `family` takes R's family names
  (`"poisson"`, `"Gamma"`, `"quasibinomial"`, ...) or a statsmodels family (for
  a probit or log link), and other keyword arguments go to statsmodels'
  `.fit()`. Checked against R for 13 cases (`fit_args` in
  `tools/parity_reference.R`). `weights` and `offset` take a column name or one
  value per row, and they move with their rows on resampled data (R `infer`
  keeps them in the original row order).
- **`fit(permutation="freedman-lane")`** on a permutation null: tests each term
  of a linear model with the other terms held in the model (Freedman and Lane,
  1983). Not in R `infer`; the default, `"response"`, stays R's method.
- **New guide, "Beyond R infer"**: the new arguments, the Freedman–Lane test, and
  pointers to statsmodels, SciPy, and scikit-learn for models that `fit()` does
  not cover.

No existing result changes: `fit()` with no arguments makes the same OLS or
logistic fit as before.

## 0.4.0 (2026-12-29)

Plots now match R `infer` and R `moderndive`. Checked against R output saved in
`tests/fixtures/viz/` by `tools/viz_reference.R`; see
`tests/test_viz_r_parity.py`.

Computed results now match R too: intervals, p-values, `assume()`, the test
wrappers, `fit()`, regression tables and summaries, `tidy_summary()`, and the
datasets' factor levels. Checked against R output saved in `tests/fixtures/parity/`
by `tools/parity_reference.R` and `tools/edge_reference.R`; see
`tests/test_r_parity_reference.py` and `tests/test_parity_edge_cases.py`.

### ⚠️ Breaking changes

These change numbers or tables that existing code gets. Each now equals R's.

- **Factor columns are polars `Enum` columns with R's level order** in the 15
  datasets that have factors in R (`gss`, `evals`, `promotions`, `house_prices`,
  `MA_schools`, `un_member_states_2024`, ...). Regression baselines, group order,
  and the default `order` now follow R's levels: for example the
  `MA_schools` baseline is `"small"` and `house_prices$condition` is a factor
  (it was a number). To get plain strings, cast:
  `df.with_columns(pl.col("x").cast(pl.String))`. Polars does not join an `Enum`
  column to a string column; cast one side first. Why: R's baselines and order.
- **`get_regression_table` term names use R's `-`** (`continent-Asia`, was
  `continent: Asia`) and terms come in R's order (main effects, then
  interactions). GLM confidence intervals are R's profile-likelihood intervals
  (were Wald intervals), and a GLM with an estimated dispersion (Gaussian) uses
  t p-values. Restore the old names with `default_categorical_levels=True`.
- **`get_regression_summaries` for a GLM** has R's column order, and `mse` and
  `rmse` are no longer rounded (also for `lm`).
- **`tidy_summary`** has R's layout: numeric rows first, then one row per level
  of each categorical column (`type` is `"factor"`, `"character"`, or
  `"logical"`), unrounded (`digits=None`), with R's quantiles; date columns are
  left out. Pass `digits=3` to round.
- **`get_confidence_interval(type="bias-corrected")`** counts statistics equal to
  the estimate, as R does (`<=`). **`fit()` percentile intervals** use R's
  quantile rule (they took the nearest value). **`fit()` two-sided p-values**
  use infer's `2 × min(left, right)` rule.
- **`assume()` p-values respect `direction`** for `F` and `Chisq` (they were
  always right-tailed), as R infer does.
- **No `order`** for a two-group statistic or test wrapper now uses the first two
  levels with R's warning (it was an error).
- **`fit()`** gives a logistic model for a two-level categorical response, with
  R's term names (`collegedegree`) and order, as R infer does.
- **`t_test`** returns R's columns (`t_df`, `estimate`, `lower_ci`, `upper_ci`;
  a one-sided interval for a one-sided test) and stops when a group has fewer
  than two values. **`prop_test`** returns R's columns: no `estimate`; an
  interval only when no `p` is given; `alternative` is `"two.sided"`; `z=True`
  turns off the continuity correction; three or more groups give a chi-square
  test. The one-proportion interval uses R's capped continuity correction
  (it was 0.5 even when `x = n/2`). **`chisq_test`** uses Yates' correction on a
  2 × 2 table by default (`correct=True`, as R); pass `correct=False` for the old
  statistic. An expected count below 5 gives R's warning.

- **Two-sided p-value shading used the wrong mirror point.** It mirrored the
  observed statistic about 0. For a null distribution not centered at 0 (one
  mean or proportion, or a regression intercept) this put the second line and
  shaded region far from the distribution, and could shade a whole facet. The
  second region now starts at the null value at the opposite percentile of the
  simulated statistics, as R infer's `mirror_obs_stat()` does. No dashed line
  marks it: R draws only the observed statistic. There is no way to restore the
  old picture, which was wrong.
- **`visualize(method="theoretical" | "both")` drew a normal curve fitted to the
  simulated statistics.** It now draws the curve R infer uses: t (Welch's
  degrees of freedom for two groups), z, F, or chi-square, from the variables.
  `"both"` raises an error unless the statistic is `"t"`, `"z"`, `"F"`, or
  `"Chisq"`, and both methods warn that conditions are not checked, as in R.
  To overlay a normal curve on another statistic, draw it yourself.
- **Shading looks like R's.** The p-value area follows the bars (or curve) from
  the statistic outward, in pink at 60% opacity with a red2 line, in place of a
  band of full height. A tail with no bars has no area. Interval bands are
  turquoise with mediumaquamarine lines. Pass `color=`/`fill=` for other colors.
- **Bars are R's bars.** Bin edges follow ggplot2's `stat_bin()` (in place of
  plotly's own binning), the fill is R's grey35, and a statistic with fewer
  than 10 distinct values gets a bar chart. The plotly engine now draws a `Bar`
  trace, not a `Histogram` trace.
- **Titles, labels, and fit panels follow R.** The x label is `"stat"` (or
  `"t stat"`, ...), fit plots are titled "...Distributions", and their panels are
  stacked in one column in term order (sorted).
- **`gg_categorical_model()` draws R's model:** points without jitter, a line at
  each group's fitted mean (solid for the baseline, dashed for the others), and
  a confidence band (`se=False` to drop it). `gg_parallel_slopes()` draws each
  line over its own group's x range; the plotnine versions drop their titles.
- `shade_p_value()` checks its arguments as R does: `fill=None` is an error, an
  unknown `direction` warns and draws only the line.

### Added

- `geom_parallel_slopes(se=, level=, n=, fullrange=)` and
  `gg_parallel_slopes(se=, level=)`: R's confidence band (on by default for
  `geom_parallel_slopes()`, as in R). `gg_categorical_model(se=, level=)`.
- `shade_p_value(obs_stat=None)` and `shade_confidence_interval(None)` leave the
  plot unchanged; `direction=None` draws only the line; `"two.sided"` is accepted.
- A scalar `obs_stat` or interval shades every panel of a fit plot, and
  `visualize()` of a fit distribution draws one panel per term.
- `Distribution.theory`: the theory-based distribution R infer pairs with the
  specification, and `moderndive.infer.theoretical.theory_of()`.
- `assume()` on a hypothesis or alone (`assume("t", df=10)`), with R's degrees of
  freedom, errors, and messages; theory-based confidence intervals from
  `assume(...).get_confidence_interval(point_estimate=...)`; standard errors on
  `calculate()` output (`.se`).
- `generate()` output shows R's table (`replicate` plus the variables);
  `.to_frame()` returns it.
- `get_correlation()` on grouped data (`df.group_by("g")` or pandas `groupby`).
- `View(n=1000, full=False, seed=None, quiet=False)`: R's random sample for
  large frames.
- `rep_sample_n(size=)` (R's name), `geom_parallel_slopes(formula=)`, and R's
  `y`/`num_x`/`cat_x` names in `gg_parallel_slopes()`.
- `t_test(conf_int=)`, `prop_test(correct=)` with R's default, and
  `chisq_test(correct=)`.
- A p-value of 0 gives R's warning; `NaN` statistics give R's error (p-values)
  or warning (intervals).
- `tools/export_r_values.R` and `tools/check_data_values.py`: the weekly drift
  workflow now compares every value and factor level with R's data.

### Fixed

- `gg_parallel_slopes(engine="plotly")` could give a group's points and line
  different colors: the points took colors in data order, the lines in sorted
  order. Both now use the level order.
- In the browser (Pyodide), datasets and `to_pandas()` keep R's factor level
  order.
- The `DD_vs_SB` description: census tracts in eastern Massachusetts, not US
  counties.

### Security

- The `doc` extra now needs docutils 0.23.1 or later (two security advisories),
  which only Sphinx 9.2 allows, and Sphinx 9.2 needs Python 3.13. The Sphinx
  tools in the `doc` extra are therefore installed on Python 3.13 and later
  only; the docs build (CI and Read the Docs) moved to Python 3.13. The locked
  soupsieve is now 4.1.6 on every Python (three advisories fixed). The core
  package and its supported Pythons (3.11 and later) are unchanged.

## 0.3.1 (2026-12-29)

### Fixed

- `shade_p_value()` with `engine="plotly"`: when the observed statistic lies
  outside the range of the plotted distribution, the shaded region covered the
  gap between the distribution and the statistic. It now starts at the
  statistic and runs outward, on the tail side of the line, as the `plotnine`
  engine already did. This also holds for the per-term shading of
  `visualize_fit()`. A statistic inside the distribution is shaded as before.
  No computed value changes: p-values and intervals are the same.

## 0.3.0 (2026-08-03)

Continues the **R data-parity** line: the datasets the R edition's end-of-chapter
exercises take from companion packages, so the Python exercises (all 11 chapters)
match the R book one-for-one.

### Added — datasets

- `load_planets()` — confirmed exoplanets: mass, radius, orbit, discovery
  (6,278 × 28; the `exoplanetdata` R package's `planets`). Used by the
  Chapter 5, 6, 10, and 11 exercises.
- `load_volcanoes()` — Holocene volcanoes of the world (1,215 × 19;
  `volcanoes::volcanoes`). Used by the Chapter 7–11 exercises.
- `load_eruptions()` — documented volcanic eruptions with VEI and dates
  (11,089 × 14; `volcanoes::eruptions`).
- `load_bob_ross()` — element tags for every *Joy of Painting* episode
  (403 × 71; `fivethirtyeight::bob_ross`). Used by the Chapter 4, 9, and 11
  exercises.
- The upstream snapshots are recorded in `tools/parity_manifest.json`
  (`exoplanetdata` 0.1.0, `volcanoes` 0.1.1, `fivethirtyeight` 0.6.2).

### Fixed

- `generate(type="draw")` with a **non-string success level** (e.g. a boolean
  response with `success=True`) produced an all-zero null distribution: the
  simulated draws were materialized with `np.where`, which unified the success
  level with the internal string sentinel (turning `True` into `"True"`) before
  the proportion was computed. Draws now preserve the success level's type;
  string-labelled responses are unaffected (bit-identical results).

## 0.2.0 (not published separately; first released as part of 0.3.0)

Ongoing **R data-parity** line: bundling the datasets the R `moderndive`
ecosystem exposes (including the end-of-chapter exercise data) so the Python
edition and its exercises can match the R book one-for-one. More datasets will be
added here as chapters are ported.

### Added — datasets

- `load_olympic_athletes()` — Olympic athletes 1896-2016, one row per
  athlete-event (~315k rows; the `olympicAthletes` R package's `olympic_athletes`).
- `load_medal_table()` — Olympic medal counts per Games × NOC
  (`olympicAthletes::medal_table`).
- `load_editions()` — metadata for every Olympic Games edition
  (`olympicAthletes::editions`).
- The `olympicAthletes` **convenience subsets** used by the exercises:
  `load_athletics_athletes()`, `load_gymnastics_athletes()`,
  `load_basketball_athletes()`, `load_volleyball_athletes()`,
  `load_curling_athletes()`, `load_art_competitions_athletes()`,
  `load_team_sport_athletes()`, `load_olympic_athletes_2024()` (Paris 2024),
  `load_usa_summer_medals()`, `load_paris_2024_top_medals()`, and
  `load_season_counts()` — exported verbatim from `olympicAthletes` 0.5.7 for
  exact parity.

### Added

- `tidy_summary()` gains an `interpolation=` parameter controlling how `Q1`/`Q3`
  are computed. The default is unchanged from 0.1.0 (`"nearest"`); pass
  `interpolation="linear"` for R's `quantile()` type 7 — also NumPy's default and
  the quartiles drawn by Plotly/ggplot2 boxplots. **Non-breaking** (default
  preserved).
- `chisq_test()` gains a `correct=` parameter for Yates' continuity correction on
  the test of independence. The default is unchanged from 0.1.0 (`correct=False`,
  the uncorrected Pearson statistic, matching the simulation-based
  `calculate(stat="Chisq")`); pass `correct=True` to match R's
  `chisq.test`/`prop_test`. As in R, the correction only affects 2x2 tables.
  **Non-breaking** (default preserved).

## 0.1.0 (2026-06-20)

Initial release of the Python companion to **ModernDive: Statistical Inference
via Data Science** — a faithful port of the R `moderndive` and `infer` packages,
targeting full functional, dataset, and argument-level parity on a modern Python
stack (polars, plotly, plotnine, statsmodels).

### Inference grammar (infer)

- Tidy pipeline `specify → hypothesize → generate → calculate`, plus `fit()`
  (per-term inference for multiple regression), `observe()`, and `assume()`
  (theoretical `t`/`z`/`F`/`Chisq`). `specify()` is also a DataFrame method, so
  `df.specify(...)` mirrors R's `df %>% specify(...)`.
- Full `calculate(stat=)` vocabulary: `mean`, `median`, `sum`, `sd`, `prop`,
  `count`, `diff in means`/`medians`/`props`, `ratio of means`/`props`,
  `odds ratio`, `slope`, `correlation`, `t`, `z`, `F`, `Chisq`, **plus any
  custom callable** statistic.
- `hypothesize()` point nulls for the mean (`mu`), median (`med`), proportion
  (`p`), and one-sample mean `z` (`sigma`); a `{level: probability}` mapping
  drives the chi-square **goodness-of-fit** test.
- `generate()` bootstrap / permute / draw (with `"simulate"` as an alias for
  `"draw"`), and `variables=` to choose the permuted column.
- Confidence intervals (`percentile`, `se`, `bias-corrected`) and simulation
  p-values via `get_confidence_interval` / `get_p_value`. British-spelling and
  short aliases included.

### Theory-based wrappers

- `t_test`, `prop_test`, `chisq_test`, `t_stat`, `chisq_stat`, plus the
  `moderndive.theory` module. `prop_test` mirrors R's `prop.test` (chi-square by
  default with Yates correction, `z=`, `conf_int=`/`conf_level=`, and a
  Wilson-score CI for one proportion); `chisq_test(response=, p=)` runs
  goodness-of-fit.

### Regression & summary helpers (moderndive)

- `get_regression_table` (`conf_level`, `exponentiate`,
  `default_categorical_levels`), `get_regression_points` (`newdata=`, `ID=`,
  in-formula-transformation handling), `get_regression_summaries`,
  `get_correlation` (`method=pearson/spearman/kendall`, multiple predictors,
  `wide=`, `na_rm=`), `pop_sd`, `tidy_summary`, and `count_missing`.
- Both OLS and **GLM** models are supported (GLM points on the response scale,
  GLM-shaped summaries), via the formula and array statsmodels APIs.

### Dual-engine plotting (plotly default, plotnine optional)

- Every plot takes `engine="plotly"` (default, interactive) or
  `engine="plotnine"`: `visualize` / `shade_p_value` / `shade_confidence_interval`
  (with `fill=`, `dens_color=`, `method="both"/"theoretical"`, and per-facet
  shading for `visualize_fit`), `pairplot`, `gg_parallel_slopes` /
  `geom_parallel_slopes` (`alpha=`), `gg_categorical_model` /
  `geom_categorical_model`, and `plot_3d_regression`. `visualize()` returns an
  `InferPlot` that composes with shading via `+` and renders in Jupyter/Quarto
  for both engines. `View()` renders an interactive table via the optional
  `itables` package. Static image export uses the optional `moderndive[image]`
  extra (kaleido); both extras are optional so the core stays pure-Python and
  Pyodide-installable.

### Datasets

- 58 bundled datasets via `load_*()` loaders returning polars DataFrames — the R
  `moderndive`/`infer`, `nycflights23`, `gapminder`, ISLR2, and FiveThirtyEight
  data used in the book.

### Quality & tooling

- Beginner-friendly, `infer`-style messages and errors (a summary line + `→`
  hint bullets; suppressible `ModernDiveMessage` notes).
- 100% statement coverage enforced in CI, including a vignette smoke test and
  R-validated reference values; parity-drift CI against the upstream R packages;
  docs on Read the Docs with runnable examples.
