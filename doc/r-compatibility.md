# R compatibility notes

This package aims to reproduce the **numerical results** of the R `moderndive`
and `infer` packages, not just their API. In several places that means making a
deliberate choice that differs from the "default" or "typical" Python/SciPy/
statsmodels behavior. They're collected here so the differences are intentional
and discoverable.

## Statistics

- **`pop_sd` divides by `n`** (population SD, `ddof=0`), unlike the sample
  `sd`/`calculate(stat="sd")` and `numpy.std`'s default which use `n − 1`. This
  matches R `moderndive::pop_sd`.
- **`get_regression_summaries`**: `mse` is the mean squared residual using `n`
  in the denominator (so `rmse = sqrt(mse)`), while `sigma` is the residual
  standard error using `n − p`. Both match the R package; note `mse` is *not*
  statsmodels' `mse_resid` (which uses `n − p`).
- **GLM summaries** use the log-likelihood-based BIC (`bic_llf`), not
  statsmodels' deviance-based `bic`, to align with `broom::glance`.
- **`get_p_value` two-sided** = `2 × min(left, right)` capped at 1 — the `infer`
  convention, which can differ slightly from a symmetric-tail p-value.
- **`F` and `Chisq`** are treated as inherently one-sided (right tail) for
  p-values regardless of the `direction` argument, matching `infer`.

## `prop_test` (mirrors R's `prop.test`, not a plain z-test)

- **Chi-square statistic by default** (with a `chisq_df` column), like R's
  `prop.test`. Pass `z=True` for the signed z-statistic that a "typical" Python
  two-proportion test would report.
- **Yates' continuity correction** is on by default (`correct=True`), as in R.
- **Confidence intervals** match R: a **Wilson score** interval for one
  proportion (not the Wald interval `statsmodels` returns by default), and a
  Wald interval **widened by the continuity correction** for a two-proportion
  difference.

## Correlation

- **`get_correlation` drops nulls by default** (`na_rm=True`) so beginners get a
  number rather than `nan`. R's `na.rm` defaults to `FALSE`; pass `na_rm=False`
  to match R exactly.
- `method="spearman"`/`"kendall"` use the SciPy implementations and match R's
  `cor(method=...)`.

## Regression points / tables

- **In-formula transformations** are reshaped to match R: a transformed outcome
  like `np.log(mpg)` is shown on the model scale as `log_mpg`/`log_mpg_hat`, and
  transformed predictors (`poly`, `scale`, `I`) show their original columns
  rather than the patsy basis matrix.
- **`get_regression_table`** prettifies categorical term names
  (`income[T.High]` → `income: High`) by default; `default_categorical_levels=True`
  keeps the raw statsmodels names.

## Datasets

- **Datetime columns are stored in UTC.** R's nycflights `time_hour` is stored in
  `America/New_York`; the bundled Parquet stores the identical instants in UTC, so
  a displayed hour differs by the UTC offset (the integer `hour` column matches R).
- **`early_january_2023_weather` is derived from `weather`.** The R dataset ships
  `temp`/`dewp`/`humid`/`pressure` as all-`NA`; this package recomputes the table
  from `weather` (Newark, first 15 days of Jan 2023) so those columns hold real
  values.

## Plotting

- **plotly is the default engine** (the book is moving to interactive plots);
  pass `engine="plotnine"` anywhere for grammar-of-graphics output. R returns
  ggplot2 objects.
- `visualize`'s default `bins` is 20 (R's is 15). With the same `bins`, the bars
  are R's: the bin edges port ggplot2's `stat_bin()`, so the smallest and largest
  statistics sit in the middle of the outer bins, and a statistic with fewer than
  10 distinct values gets a bar chart, as R draws with `geom_bar()`.
- The shading ports R `infer`'s geometry. `shade_p_value()` fills the area under
  the bars (or the theory curve) from the observed statistic outward, in R's
  `"pink"` with a `"red2"` line. A two-sided test also shades the other tail,
  from the null value at the opposite percentile of the simulated statistics
  (infer's `mirror_obs_stat()`); for a theory curve that point is minus the
  statistic. `shade_confidence_interval()` draws a `"turquoise"` band with
  `"mediumaquamarine"` lines. `fill=None` gives lines only for an interval;
  for a p-value it is an error, as in R.
- `method="theoretical"` and `"both"` draw the theory curve R pairs with the
  variables (`infer`'s `set_params()`): one-sample t, z, chi-square goodness of
  fit, two-sample t with Welch's degrees of freedom, ANOVA F, or chi-square
  independence. `"both"` needs a standardized statistic, and both warn that
  conditions are not checked, as in R. One difference: for a numeric
  explanatory variable R draws an empty plot titled "Theoretical NA Null
  Distribution"; this package raises an error that says so.
- Titles, axis labels, and the panel order of a fit plot (terms sorted, stacked
  in one column) follow R. `visualize()` of a fit distribution draws the panels,
  as in R.
- `gg_parallel_slopes()` and `geom_parallel_slopes()` draw each group's line
  over that group's x range and can draw R's gray confidence band (`se=`,
  `level=`; on by default for `geom_parallel_slopes()`, as in R).
  `gg_categorical_model()` draws R's `geom_categorical_model()`: a line at each
  group's fitted mean, solid for the baseline and dashed for the others, with a
  confidence band.
- `tests/test_viz_r_parity.py` checks the bars, tail areas, theory curves,
  titles, and bands against R output saved by `tools/viz_reference.R`.
- Not ported: R redraws a rescaled theory curve when a standard-error interval
  from `assume()` output is shaded; this package has no intervals for `assume()`.
- Themes stay engine defaults (`plotly_white`, plotnine's `theme_light`), not
  R's gray `theme_grey()`.

## Reproducibility

- Pass `seed=` to `generate()` / `rep_slice_sample()` for reproducible draws
  (R uses `set.seed()`). Identical seeds will **not** reproduce R's exact random
  draws — only the statistical behavior matches, not the specific RNG stream.
