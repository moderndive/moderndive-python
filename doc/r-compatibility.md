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
  statsmodels' deviance-based `bic`, to align with `broom::glance`. The columns
  come in R's order (`mse`, `rmse`, `null_deviance`, `df_null`, `log_lik`, `aic`,
  `bic`, `deviance`, `df_residual`, `nobs`), and `mse` and `rmse` are not
  rounded, as in R.
- **`get_p_value` two-sided** = `2 × min(left, right)` capped at 1 — the `infer`
  convention, which can differ slightly from a symmetric-tail p-value. The same
  rule applies to each term of a `fit()` distribution. All direction spellings
  of R work (`"two-sided"`, `"two_sided"`, `"two sided"`, `"two.sided"`,
  `"both"`, `"greater"`, `"less"`). A p-value of 0 gives R's warning, and a null
  distribution with `NaN` statistics is an error, as in R.
- **Theory-based p-values** from `assume()` respect `direction` for every
  distribution, including `F` and `Chisq`, as R `infer` does. (A right-tail
  test is what you almost always want for these two.) One intentional
  difference: a two-sided theory p-value takes the upper tail from the survival
  function, `2 * min(cdf, sf)`. R `infer` 1.1.0 uses `1 - cdf`, which returns 0
  when the statistic is far in the upper tail (tidymodels/infer#573). The two
  agree for every p-value above about 1e-16.
- **Confidence intervals:** the bias-corrected interval counts statistics equal
  to the estimate (R's `<=`), percentile intervals use R's default quantile
  (type 7) for `fit()` terms too, and `NaN` statistics are dropped with R's
  warning. `type="bootstrap-t"` is an addition that R `infer` does not have
  (for a `mean`, `prop`, `diff in means`, or `diff in props`); it gives the
  same results as a hand-built studentized bootstrap on the same resamples.
- **Bayesian tools** (`posterior_grid()`, `beta_posterior()`,
  `normal_posterior()`, `generate(type="bayesian bootstrap")`) are additions;
  R `moderndive` and R `infer` have no Bayesian tools, so there is no R result
  to match. See the guide "Bayesian posteriors".
- **`assume()`** works on a specification or a hypothesis, or alone
  (`assume("t", df=10)`). It gives R's degrees of freedom, R's errors for a
  distribution that does not fit the variables, and R's message for an
  unexpected `df`. Its `get_confidence_interval(point_estimate=...)` gives R's
  theory-based interval (estimate ± critical value × standard error) for a mean,
  a proportion, and their differences.
- **Default `order`:** when a difference-based statistic has no `order`, the
  first two levels (factor order, else alphabetical) are used with R's warning;
  an `order` given to a statistic that does not use one is ignored with R's
  warning. The test wrappers do the same.
- **`fit()`** fits a linear model, or a logistic model for a two-level
  categorical response, as R `infer` does. As in R, the logistic model gives the
  log odds of the level that is *not* `success`, and terms carry R's names
  (`collegedegree`, `age:collegedegree`) in R's order.
- **`fit(family=, weights=, offset=)`** are the arguments that R `infer` passes
  on to `glm()`, with the same results (`tests/test_fit_extensions.py`). Two
  differences: `weights` and `offset` can be a column name, and on resampled
  data they move with their rows. R `infer` evaluates them before `glm()` sees
  them, so in R they must be vectors, and on bootstrap replicates R uses them
  in the original row order. Other keyword arguments go to statsmodels'
  `.fit()`, so R's `control = glm.control(...)` becomes `maxiter=` or `tol=`.
- **`fit(permutation="freedman-lane")`** is not in R `infer`: a permutation
  test of each term with the other terms held in the model. The default,
  `"response"`, shuffles the response, as R does. See
  [Beyond R infer](guides/beyond-infer.md).
- **`visualize()` of `fit()` output ignores `method`.** It always draws one
  histogram per term. In R `infer` 1.1.0, `method = "theoretical"` there gives
  an empty plot, and `method = "both"` draws only the bars.

## `prop_test` (mirrors R's `prop.test`, not a plain z-test)

- **Chi-square statistic by default** (with a `chisq_df` column), like R's
  `prop.test`. Pass `z=True` for the signed z-statistic that a "typical" Python
  two-proportion test would report.
- **Yates' continuity correction** is on by default (`correct=True`), as in R,
  and `z=True` turns it off, as in R.
- **Columns** are R's: `statistic`, `chisq_df` (not with `z=True`), `p_value`,
  `alternative` (`"two.sided"`, `"greater"`, `"less"`), and `lower_ci`/`upper_ci`
  only when `conf_int=True` and no `p` is given. There is no `estimate` column.
  With no `p`, a one-proportion test uses a null of 0.5 with R's message.
- **Confidence intervals** match R: a **Wilson score** interval for one
  proportion (not the Wald interval `statsmodels` returns by default), and a
  Wald interval **widened by the continuity correction** for a two-proportion
  difference. A one-sided `alternative` gives R's one-sided interval.
- **Three or more groups** give R's chi-square test of equal proportions.
- An expected count below 5 gives R's "Chi-squared approximation may be
  incorrect" warning, in `prop_test` and `chisq_test`.

## `t_test` and `chisq_test`

- **`t_test`** returns R's columns: `statistic`, `t_df`, `p_value`,
  `alternative`, `estimate`, and `lower_ci`/`upper_ci` (one-sided for a
  one-sided test; drop them with `conf_int=False`). A group with fewer than two
  values is an error, as in R.
- **`chisq_test`** uses Yates' continuity correction on a 2 × 2 table by
  default (`correct=True`), as R's `chisq.test` does. Pass `correct=False` for
  the plain Pearson statistic that `calculate(stat="Chisq")` gives.
- **Unused factor levels are dropped.** R keeps a level with no rows in some
  places (`gss$partyid` has an empty `"DK"` level, so R's `chisq_test(gss,
  college ~ partyid)` has 4 degrees of freedom and a `NaN` statistic). This
  package counts only the levels in the data: 3 degrees of freedom and a real
  statistic, the result R gives after `droplevels()`.

## Correlation

- **`get_correlation` drops nulls by default** (`na_rm=True`) so beginners get a
  number rather than `nan`. R's `na.rm` defaults to `FALSE`; pass `na_rm=False`
  to match R exactly.
- `method="spearman"`/`"kendall"` use the SciPy implementations and match R's
  `cor(method=...)`.
- **Grouped data:** pass `df.group_by("g")` (polars) or `df.groupby("g")`
  (pandas) where R takes `group_by(g)`. As in R, the grouping columns come
  first, one row per group in level order (missing values last).

## Regression points / tables

- **In-formula transformations** are reshaped to match R: a transformed outcome
  like `np.log(mpg)` is shown on the model scale as `log_mpg`/`log_mpg_hat`, and
  transformed predictors (`poly`, `scale`, `I`) show their original columns
  rather than the patsy basis matrix.
- **`get_regression_table`** gives categorical terms R's names
  (`income[T.High]` → `income-High`) by default, and lists terms in R's order
  (main effects in formula order, then interactions);
  `default_categorical_levels=True` keeps the raw statsmodels names.
- **GLM confidence intervals** are profile-likelihood intervals, computed with
  R's own steps (`profile.glm` and its spline), so they match R's `confint()`.
  For a GLM whose dispersion is estimated (such as Gaussian), p-values use a t
  distribution, as R's `summary.glm` does. R's model fit stops one iteration
  sooner than statsmodels, so a Poisson model's standard errors can differ from
  R's in the sixth significant digit; the default 3-digit table is the same.

## `tidy_summary`

- Numeric columns come first, one row each; then each categorical column
  (factor, character, or logical) gets one row per level, with `type`
  `"factor"`, `"character"`, or `"logical"`, as in R. Values are not rounded
  (`digits=None`), quartiles use R's default (type 7), and date columns are left
  out, as R does.
- Missing values are dropped before the numeric summaries (R's `na.rm = TRUE`).

## Novice checks beyond R

R `infer` stops on most of the mistakes that the Python checks catch, and the
Python messages keep R's first line where R has one. These differ from R:

- `hypothesize(mu="4")`, `t_test(mu="4")`, and `prop_test(p="0.5")` stop with
  "must be a number"; R takes `mu = "4"` in `hypothesize()` without a word.
- `prop_test(p=50)` stops before the test, with a hint to write `p=0.5`; R's
  `prop.test()` stops with "elements of 'p' must be in (0,1)".
- `get_regression_table(conf_level=95)` stops; R's `get_regression_table()`
  gives `NaN` interval ends with a warning.
- `pop_sd()` of no values gives `NaN`, as in R, with a note that says why.
- `gg_parallel_slopes(by=...)` with a numeric `by` of more than 10 values draws
  one line per value, with a note; R's `geom_parallel_slopes()` warns that it
  got no grouping variable and fits one line.
- `get_p_value()` without `direction` stops with a hint; in R the argument is
  required too, and the error is R's own "argument is missing".

## Datasets

- **Datetime columns are stored in UTC.** R's nycflights `time_hour` is stored in
  `America/New_York`; the bundled Parquet stores the identical instants in UTC, so
  a displayed hour differs by the UTC offset (the integer `hour` column matches R).
- **`early_january_2023_weather` is derived from `weather`.** The CRAN release
  of R `moderndive` (0.8.1 and earlier) ships `temp`/`dewp`/`humid`/`pressure`
  as all-`NA`, from an older `nycflights23`; the development version is rebuilt
  from `nycflights23` 0.2.0. This package recomputes the table from `weather`
  (Newark, first 15 days of Jan 2023), which equals the development version
  value for value.
- **Factor columns are polars `Enum` columns** with R's level order (for
  example `gss$partyid`: dem, ind, rep, other, DK). The order sets the baseline
  of a regression, the order of groups in tables and plots, and the default
  `order` of a two-group statistic, as in R. `tools/r_factor_levels.json`
  records R's levels and `tools/factor_levels.py` applies them. One cost: polars
  will not join an `Enum` column to a plain string column; cast one side first
  (`pl.col("x").cast(pl.String)`).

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
  (infer's `mirror_obs_stat()`). For a theory curve, R infer uses minus the
  statistic. That is right for t and z, which are symmetric about 0, and
  moderndive does the same there. For F and chi-square it is an intentional
  difference: moderndive shades from the point with the same tail probability
  on the other side, so the shaded area matches the p-value. On a theory
  curve, moderndive also differs from R when the observed statistic lies past
  the curve: R shades a zero-height polygon that runs backward from the old
  curve's edge. moderndive shades only inside the curve as drawn (which
  widens to include the statistic), left to right, on the redrawn curve, and
  a tail with no width there is empty. `shade_confidence_interval()` draws a `"turquoise"` band with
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
  `geom_parallel_slopes(formula=)` takes R's `y`/`x` formula, such as
  `"y ~ x + I(x**2)"` for parallel curves, and `gg_parallel_slopes()` also
  takes R's argument names `y`, `num_x`, and `cat_x`.
  `gg_categorical_model()` draws R's `geom_categorical_model()`: a line at each
  group's fitted mean, solid for the baseline and dashed for the others, with a
  confidence band.
- `tests/test_viz_r_parity.py` checks the bars, tail areas, theory curves,
  titles, and bands against R output saved by `tools/viz_reference.R`.
- Not ported: R redraws a rescaled theory curve when a standard-error interval
  from `assume()` output is shaded; this package shades the interval on the
  plot as drawn.
- Themes stay engine defaults (`plotly_white`, plotnine's `theme_light`), not
  R's gray `theme_grey()`.

## Display helpers

- **`View()`** shows a random sample of `n` rows (1,000 by default), kept in
  their original order, when a frame is larger, with R's message and caption.
  `full=True`, `seed=`, and `quiet=True` work as in R.
- **`generate()`** output displays as R's table (`replicate` plus the
  resampled variables); call `.to_frame()` to get it as a polars DataFrame.
- **`rep_sample_n(df, size=...)`** takes R's `size` argument (`n=` also works).

## Checks against R

- `tests/test_r_parity_reference.py` compares intervals, p-values, `assume()`,
  theory-based intervals, the default `order`, the test wrappers, `fit()`,
  regression tables and summaries, `tidy_summary()`, grouped correlations, and
  parallel-slopes curves with R output saved by `tools/parity_reference.R`.
- `tests/test_parity_edge_cases.py` adds edge cases and 40 random small
  datasets run through R's `t_test`, `prop_test`, and `chisq_test`
  (`tools/edge_reference.R`).

## Reproducibility

- Pass `seed=` to `generate()` / `rep_slice_sample()` for reproducible draws
  (R uses `set.seed()`). Identical seeds will **not** reproduce R's exact random
  draws — only the statistical behavior matches, not the specific RNG stream.
