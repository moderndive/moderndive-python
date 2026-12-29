#!/usr/bin/env Rscript
# Write the R results that tests/test_r_parity_reference.py checks the Python
# package against: infer intervals, p-values, assume(), theory-based intervals,
# default `order`, the test wrappers, fit(), the regression table and
# summaries, tidy_summary(), grouped get_correlation(), and
# geom_parallel_slopes(formula =).
#
#   uv run python tools/make_parity_inputs.py   # fixed statistics (once)
#   Rscript tools/parity_reference.R
#
# Simulation results cannot be compared across R and Python (the random number
# streams differ), so the simulated distributions here are fixed vectors from
# tests/fixtures/parity/, written into the `stat`/`estimate` column of a real R
# infer object, as tools/viz_reference.R does.
#
# The datasets come from the installed R packages; the Python package bundles
# the same values (checked by tools/check_data_values.py). `gss` has unused
# factor levels ("DK"); R infer keeps them in some places and drops them in
# others, so the cases that use `partyid` drop them first, as the Python
# package always does.

suppressMessages({
  library(infer)
  library(moderndive)
  library(dplyr)
  library(ggplot2)
  library(jsonlite)
})

fx <- "tests/fixtures/parity"
out <- list()
quiet <- function(expr) suppressWarnings(suppressMessages(expr))
tbl <- function(x) lapply(as.list(as.data.frame(x)), function(v) if (is.factor(v)) as.character(v) else v)

gss2 <- gss |> mutate(partyid = droplevels(partyid), class = droplevels(class))

# --- simulated-distribution intervals and p-values (fixed statistics) ---------
stats <- read.csv(file.path(fx, "fixed_stats.csv"))$stat
base <- quiet(gss |> specify(response = hours) |> hypothesize(null = "point", mu = 40) |>
  generate(reps = length(stats), type = "bootstrap") |> calculate(stat = "mean"))
base$stat <- stats
for (lv in c(0.9, 0.95)) {
  key <- paste0("ci_", lv)
  out[[key]] <- list(
    percentile = unlist(get_ci(base, level = lv, type = "percentile")),
    se = unlist(get_ci(base, level = lv, type = "se", point_estimate = 2.5)),
    bias_corrected = unlist(get_ci(base, level = lv, type = "bias-corrected", point_estimate = 2.5)),
    bias_corrected_low = unlist(get_ci(base, level = lv, type = "bias-corrected", point_estimate = 0))
  )
}
pv <- list()
for (d in c("right", "left", "greater", "less", "two-sided", "two_sided", "two sided", "two.sided", "both")) {
  for (o in c(2.5, 4.9, -3, 2)) {
    pv[[paste(d, o, sep = "|")]] <- quiet(get_p_value(base, o, d))$p_value
  }
}
out$p_values <- pv

# --- assume(): df and p-values in every direction ----------------------------
assume_cases <- list(
  F = list(x = gss2 |> specify(hours ~ partyid), dist = "F", obs = 1.5),
  Chisq_indep = list(x = gss2 |> specify(college ~ partyid), dist = "Chisq", obs = 3),
  Chisq_gof = list(x = gss2 |> specify(response = partyid) |>
    hypothesize(null = "point", p = c(dem = .4, ind = .3, rep = .2, other = .1)), dist = "Chisq", obs = 6),
  t_two = list(x = gss |> specify(hours ~ college), dist = "t", obs = 1.2),
  t_one = list(x = gss |> specify(response = hours) |> hypothesize(null = "point", mu = 40), dist = "t", obs = 2.085),
  z_one = list(x = gss |> specify(response = college, success = "degree") |>
    hypothesize(null = "point", p = .3), dist = "z", obs = 2.342),
  z_two = list(x = gss |> specify(college ~ sex, success = "degree"), dist = "z", obs = -0.4)
)
out$assume <- lapply(assume_cases, function(cs) {
  a <- quiet(assume(cs$x, cs$dist))
  list(
    df = if (is.null(attr(a, "df"))) NULL else unname(unlist(attr(a, "df"))),
    p = sapply(c("right", "left", "two-sided"), function(d) get_p_value(a, cs$obs, d)$p_value)
  )
})

# --- theory-based confidence intervals ---------------------------------------
pe_mean <- quiet(gss |> specify(response = hours) |> calculate(stat = "mean"))
pe_dmeans <- quiet(gss |> specify(hours ~ college) |> calculate(stat = "diff in means", order = c("degree", "no degree")))
pe_prop <- quiet(gss |> specify(response = college, success = "degree") |> calculate(stat = "prop"))
pe_dprops <- quiet(gss |> specify(college ~ sex, success = "degree") |> calculate(stat = "diff in props", order = c("female", "male")))
out$theory_ci <- list(
  mean = unlist(quiet(get_ci(gss |> specify(response = hours) |> assume("t"), level = 0.9, point_estimate = pe_mean))),
  diff_in_means = unlist(quiet(get_ci(gss |> specify(hours ~ college) |> assume("t"), point_estimate = pe_dmeans))),
  prop = unlist(quiet(get_ci(gss |> specify(response = college, success = "degree") |> assume("z"), point_estimate = pe_prop))),
  diff_in_props = unlist(quiet(get_ci(gss |> specify(college ~ sex, success = "degree") |> assume("z"), point_estimate = pe_dprops)))
)
out$theory_se <- list(
  mean = attr(pe_mean, "se"), diff_in_means = attr(pe_dmeans, "se"),
  prop = attr(pe_prop, "se"), diff_in_props = attr(pe_dprops, "se")
)

# --- default `order` (R warns and uses the factor level order) ---------------
out$default_order <- list(
  diff_in_means = quiet(observe(gss, hours ~ college, stat = "diff in means"))$stat,
  diff_in_props = quiet(observe(gss, college ~ sex, success = "degree", stat = "diff in props"))$stat,
  t = quiet(observe(gss, hours ~ college, stat = "t"))$stat,
  z = quiet(observe(gss, college ~ sex, success = "degree", stat = "z"))$stat,
  promotions = quiet(observe(promotions, decision ~ gender, success = "promoted", stat = "diff in props"))$stat
)

# --- test wrappers -----------------------------------------------------------
w <- list()
for (alt in c("two-sided", "less", "greater")) {
  w[[paste0("t_one_", alt)]] <- tbl(t_test(gss, response = hours, mu = 40, alternative = alt, conf_level = 0.9))
  w[[paste0("t_two_", alt)]] <- tbl(t_test(gss, hours ~ college, order = c("degree", "no degree"), alternative = alt, mu = 1))
  w[[paste0("prop_one_", alt)]] <- tbl(quiet(prop_test(gss, response = college, success = "degree", alternative = alt)))
  w[[paste0("prop_two_", alt)]] <- tbl(prop_test(gss, college ~ sex, order = c("female", "male"), success = "degree", alternative = alt))
}
w$t_two_noci <- tbl(t_test(gss, hours ~ college, order = c("degree", "no degree"), conf_int = FALSE))
w$prop_one_p <- tbl(prop_test(gss, response = college, success = "degree", p = 0.4))
w$prop_one_z <- tbl(prop_test(gss, response = college, success = "degree", p = 0.4, z = TRUE))
w$prop_two_z <- tbl(prop_test(gss, college ~ sex, order = c("female", "male"), success = "degree", z = TRUE))
w$prop_two_nocorrect <- tbl(prop_test(gss, college ~ sex, order = c("female", "male"), success = "degree", correct = FALSE))
w$prop_default_success <- tbl(quiet(prop_test(gss, response = college)))
w$prop_k_groups <- tbl(quiet(prop_test(gss2, college ~ partyid, success = "degree")))
w$chisq_2x2 <- tbl(chisq_test(gss, college ~ sex))
w$chisq_2x2_nocorrect <- tbl(chisq_test(gss, college ~ sex, correct = FALSE))
w$chisq_rxc <- tbl(quiet(chisq_test(gss2, college ~ partyid)))
w$chisq_gof <- tbl(chisq_test(gss2, response = partyid, p = c(dem = .4, ind = .3, rep = .2, other = .1)))
out$wrappers <- w

# --- fit(): linear and logistic, R term names and order -------------------------
out$fit <- list(
  linear = tbl(gss |> specify(hours ~ age + college) |> fit()),
  numeric_first = tbl(gss |> specify(hours ~ college + age) |> fit()),
  interaction = tbl(gss |> specify(hours ~ age * college) |> fit()),
  logistic_success = tbl(gss |> specify(college ~ age + hours, success = "degree") |> fit()),
  logistic_default = tbl(gss |> specify(college ~ age + hours) |> fit())
)

# --- fit(...): arguments that R infer passes on to glm() ------------------------
# `family` replaces the default that infer picks from the response type. R infer
# evaluates `weights` and `offset` before glm() sees them, so they must be
# vectors here (a bare column name gives "object not found").
gss01 <- gss |> mutate(degree01 = as.numeric(college == "degree"))
out$fit_args <- list(
  poisson = tbl(gss |> specify(hours ~ age + college) |> fit(family = poisson)),
  quasipoisson = tbl(gss |> specify(hompop ~ age + sex) |> fit(family = quasipoisson)),
  gamma = tbl(gss |> specify(age ~ hours) |> fit(family = Gamma)),
  # R's default stopping rule ends this fit early (hours: 8.2526e-06); a tight
  # epsilon reaches the maximum that statsmodels finds (8.2689e-06).
  gamma_log = tbl(gss |> specify(age ~ hours + sex) |>
    fit(family = Gamma(link = "log"), control = glm.control(epsilon = 1e-14, maxit = 200))),
  inverse_gaussian = tbl(gss |> specify(age ~ hours) |> fit(family = inverse.gaussian)),
  gaussian_explicit = tbl(gss |> specify(hours ~ age + college) |> fit(family = gaussian)),
  binomial_numeric = tbl(gss01 |> specify(degree01 ~ age + hours) |> fit(family = binomial)),
  quasibinomial = tbl(gss |> specify(college ~ age, success = "degree") |> fit(family = quasibinomial)),
  probit = tbl(gss |> specify(college ~ age + hours, success = "degree") |>
    fit(family = binomial(link = "probit"))),
  weighted_linear = tbl(gss |> specify(hours ~ age + college) |> fit(weights = gss$weight)),
  weighted_logistic = tbl(quiet(gss |> specify(college ~ age + hours) |> fit(weights = gss$weight))),
  poisson_offset = tbl(gss |> specify(hompop ~ sex) |> fit(family = poisson, offset = log(gss$age))),
  linear_offset = tbl(gss |> specify(hours ~ age) |> fit(offset = gss$weight))
)

# fit() intervals and p-values from a fixed null/bootstrap distribution
fit_fixed <- read.csv(file.path(fx, "fixed_fit.csv"))
obs_fit <- gss |> specify(hours ~ age + college) |> fit()
boot <- quiet(gss |> specify(hours ~ age + college) |> generate(reps = max(fit_fixed$replicate), type = "bootstrap") |> fit())
# Fill in the fixed estimates by (replicate, term) without dplyr verbs, which
# would drop the attributes that mark `boot` as fit() output.
key <- paste(fit_fixed$replicate, fit_fixed$term)
idx <- match(paste(boot$replicate, boot$term), key)
stopifnot(!anyNA(idx), length(idx) == nrow(fit_fixed))
boot$estimate <- fit_fixed$estimate[idx]
out$fit_intervals <- list(
  percentile = tbl(get_ci(boot, level = 0.9, point_estimate = obs_fit)),
  se = tbl(get_ci(boot, level = 0.9, type = "se", point_estimate = obs_fit)),
  bias_corrected = tbl(get_ci(boot, level = 0.9, type = "bias-corrected", point_estimate = obs_fit))
)
out$fit_p_values <- lapply(
  c(both = "both", right = "right", left = "left"),
  function(d) tbl(quiet(get_p_value(boot, obs_fit, d)))
)

# --- regression tables and summaries ----------------------------------------
out$regression <- list(
  numeric_then_factor = tbl(get_regression_table(lm(average_sat_math ~ perc_disadvan + size, data = MA_schools))),
  interaction = tbl(get_regression_table(lm(score ~ bty_avg * gender, data = evals))),
  factor_condition = tbl(get_regression_table(lm(price ~ condition, data = house_prices))),
  income_group = tbl(get_regression_table(lm(life_expectancy_2022 ~ income_group_2024, data = un_member_states_2024))),
  logistic = tbl(quiet(get_regression_table(glm(college ~ age + hours, family = binomial, data = gss), digits = 6))),
  logistic_exp = tbl(quiet(get_regression_table(glm(college ~ age + hours, family = binomial, data = gss), digits = 6, exponentiate = TRUE))),
  logistic_level90 = tbl(quiet(get_regression_table(glm(college ~ age + sex, family = binomial, data = gss), digits = 6, conf.level = 0.9))),
  gaussian_glm = tbl(quiet(get_regression_table(glm(hours ~ age, family = gaussian, data = gss), digits = 6))),
  poisson_glm = tbl(quiet(get_regression_table(glm(hompop ~ age, family = poisson, data = gss), digits = 6)))
)
out$summaries <- list(
  lm = tbl(get_regression_summaries(lm(hours ~ age, data = gss))),
  glm = tbl(get_regression_summaries(glm(college ~ age + hours, family = binomial, data = gss)))
)

# --- tidy_summary -----------------------------------------------------------
out$tidy_summary <- list(
  gss = tbl(tidy_summary(gss)),
  some = tbl(tidy_summary(gss, columns = c(college, hours, sex)))
)

# --- grouped get_correlation ---------------------------------------------------
out$correlation <- list(
  two_keys = tbl(gss |> group_by(college, sex) |> get_correlation(hours ~ age)),
  long = tbl(gss |> group_by(college) |> get_correlation(hours ~ age + year, quiet = TRUE)),
  wide = tbl(gss |> group_by(college) |> get_correlation(hours ~ age + year, wide = TRUE, quiet = TRUE))
)

# --- geom_parallel_slopes(formula =) -------------------------------------------
curve <- ggplot(evals, aes(age, score, color = gender)) +
  geom_parallel_slopes(formula = y ~ x + I(x^2))
straight <- ggplot(evals, aes(age, score, color = gender)) + geom_parallel_slopes()
keep <- function(d) d[, c("x", "y", "ymin", "ymax", "group")]
out$parallel_slopes <- list(curve = tbl(keep(layer_data(curve, 1))), straight = tbl(keep(layer_data(straight, 1))))

out$versions <- list(
  infer = as.character(packageVersion("infer")),
  moderndive = as.character(packageVersion("moderndive")),
  ggplot2 = as.character(packageVersion("ggplot2")),
  R = paste(R.version$major, R.version$minor, sep = ".")
)
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, null = "null", na = "string"),
           file.path(fx, "r_parity_reference.json"))
cat("wrote", file.path(fx, "r_parity_reference.json"), "\n")
