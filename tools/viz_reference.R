# Record what R infer and moderndive draw, as the reference for the Python
# plotting tests.
#
# The simulated statistics come from tests/fixtures/viz/*.csv (written by
# tools/make_viz_inputs.py), so R and Python plot identical values. For each
# case this script builds the ggplot, runs ggplot_build(), and writes the layer
# data, titles, and axis labels to tests/fixtures/viz/r_viz_reference.json.
#
#   Rscript tools/viz_reference.R

suppressPackageStartupMessages({
  library(infer)
  library(moderndive)
  library(ggplot2)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
script_dir <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
fix_dir <- file.path(script_dir, "..", "tests", "fixtures", "viz")
read_fix <- function(name) read.csv(file.path(fix_dir, name))

keep_cols <- c(
  "x", "xend", "xmin", "xmax", "y", "yend", "ymin", "ymax", "count",
  "density", "group", "fill", "colour", "alpha", "linewidth", "linetype"
)

dump_plot <- function(p) {
  b <- ggplot_build(p)
  # Scatter points are the raw data, not geometry under test: leave them out.
  idx <- unname(which(vapply(p$layers, function(l) !inherits(l$geom, "GeomPoint"), logical(1))))
  layers <- lapply(idx, function(i) {
    d <- as.data.frame(b$data[[i]])
    if (inherits(p$layers[[i]]$geom, "GeomArea")) {
      # ggplot2's stat_align() resamples each tail onto a shared grid without
      # changing its shape. Record the tail polygon infer computed instead,
      # with the drawing constants from the built layer.
      tail <- as.data.frame(p$layers[[i]]$layer_data(p$data))[c("x", "y", "dir")]
      if (nrow(tail) > 0) {
        tail <- cbind(tail, d[1, intersect(c("fill", "alpha"), names(d)), drop = FALSE], row.names = NULL)
      }
      d <- tail
    }
    d <- d[, intersect(c(keep_cols, "dir"), names(d)), drop = FALSE]
    # A column with one value throughout (fill, alpha, ...) is stored once.
    is_const <- vapply(d, function(col) length(unique(col)) == 1, logical(1))
    list(
      geom = class(p$layers[[i]]$geom)[1],
      n = nrow(d),
      const = lapply(d[is_const], function(col) col[[1]]),
      data = d[!is_const]
    )
  })
  list(
    title = p$labels$title %||% NA,
    x = p$labels$x %||% NA,
    y = p$labels$y %||% NA,
    layers = layers
  )
}

dump_patchwork <- function(p) {
  n <- length(p$patches$plots) + 1
  list(
    title = p$patches$annotation$title %||% NA,
    panels = lapply(seq_len(n), function(i) dump_plot(p[[i]]))
  )
}

# Replace the simulated statistics of an infer object, keeping its attributes.
with_stats <- function(x, values) {
  stopifnot(nrow(x) == length(values))
  x$stat <- values
  x
}

capture <- function(expr) {
  warns <- character(0)
  msgs <- character(0)
  value <- withCallingHandlers(
    tryCatch(expr, error = function(e) structure(conditionMessage(e), class = "r_error")),
    warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    },
    message = function(m) {
      msgs <<- c(msgs, conditionMessage(m))
      invokeRestart("muffleMessage")
    }
  )
  list(value = value, warnings = warns, messages = msgs)
}

out <- list()
add_case <- function(name, expr, patch = FALSE) {
  res <- capture(expr)
  if (inherits(res$value, "r_error")) {
    entry <- list(error = unclass(res$value))
  } else if (patch) {
    entry <- dump_patchwork(res$value)
  } else {
    entry <- dump_plot(res$value)
  }
  entry$warnings <- I(res$warnings)
  entry$messages <- I(res$messages)
  out[[name]] <<- entry
}

set.seed(1)

# One mean, null centered at 3.6 ------------------------------------------------
mean_vals <- read_fix("mean_null.csv")$stat
mean_null <- almonds_sample_100 |>
  specify(response = weight) |>
  hypothesize(null = "point", mu = 3.6) |>
  generate(reps = length(mean_vals), type = "bootstrap") |>
  calculate(stat = "mean") |>
  with_stats(mean_vals)
obs_mean <- almonds_sample_100 |>
  specify(response = weight) |>
  calculate(stat = "mean")

add_case("mean_sim_default", visualize(mean_null))
add_case("mean_two_sided", visualize(mean_null, bins = 20) + shade_p_value(obs_mean, "two-sided"))
add_case("mean_right", visualize(mean_null) + shade_p_value(3.65, "right"))
add_case("mean_left", visualize(mean_null) + shade_p_value(3.55, "left"))
add_case("mean_both_word", visualize(mean_null) + shade_p_value(3.55, "both"))
add_case("mean_far_two_sided", visualize(mean_null) + shade_p_value(3.9, "two.sided"))
add_case("mean_far_right", visualize(mean_null) + shade_p_value(3.9, "right"))
add_case("mean_ci", visualize(mean_null) + shade_confidence_interval(c(3.55, 3.65)))
add_case("mean_ci_no_fill", visualize(mean_null) + shade_confidence_interval(c(3.55, 3.65), fill = NULL))
add_case("mean_no_fill", visualize(mean_null) + shade_p_value(3.65, "right", fill = NULL))
add_case("mean_no_direction", visualize(mean_null) + shade_p_value(3.65, direction = NULL))
add_case("mean_method_both", visualize(mean_null, method = "both"))
add_case("mean_method_theoretical", visualize(mean_null, method = "theoretical"))

# Two-sample t ------------------------------------------------------------------
t_vals <- read_fix("t_null.csv")$stat
t_null <- evals |>
  specify(score ~ gender) |>
  hypothesize(null = "independence") |>
  generate(reps = length(t_vals), type = "permute") |>
  calculate(stat = "t", order = c("male", "female")) |>
  with_stats(t_vals)
obs_t <- evals |>
  specify(score ~ gender) |>
  calculate(stat = "t", order = c("male", "female"))
out$t_meta <- list(obs = obs_t$stat, df = unname(attr(t_null, "distr_param")))

add_case("t_sim", visualize(t_null))
add_case("t_both_two_sided", visualize(t_null, method = "both") + shade_p_value(obs_t, "two-sided"))
add_case("t_theoretical_right", visualize(t_null, method = "theoretical") + shade_p_value(obs_t, "right"))
add_case("t_theoretical_two_sided", visualize(t_null, method = "theoretical") + shade_p_value(obs_t, "two-sided"))
add_case("t_theoretical_ci", visualize(t_null, method = "theoretical") + shade_confidence_interval(c(-1, 1)))

# Chi-square and F ----------------------------------------------------------------
chisq_vals <- read_fix("chisq_null.csv")$stat
chisq_null <- gss |>
  specify(finrela ~ sex) |>
  hypothesize(null = "independence") |>
  generate(reps = length(chisq_vals), type = "permute") |>
  calculate(stat = "Chisq") |>
  with_stats(chisq_vals)
out$chisq_meta <- list(df = unname(attr(chisq_null, "distr_param")))
add_case("chisq_both_right", visualize(chisq_null, method = "both") + shade_p_value(8, "right"))
add_case("chisq_theoretical_left", visualize(chisq_null, method = "theoretical") + shade_p_value(8, "left"))

f_vals <- read_fix("f_null.csv")$stat
f_null <- evals |>
  specify(score ~ rank) |>
  hypothesize(null = "independence") |>
  generate(reps = length(f_vals), type = "permute") |>
  calculate(stat = "F") |>
  with_stats(f_vals)
out$f_meta <- list(
  df1 = unname(attr(f_null, "distr_param")),
  df2 = unname(attr(f_null, "distr_param2"))
)
add_case("f_both_right", visualize(f_null, method = "both") + shade_p_value(2, "right"))
add_case("f_theoretical_right", visualize(f_null, method = "theoretical") + shade_p_value(2, "right"))

# Bootstrap distribution: title says "Bootstrap Distribution" ----------------------
boot <- almonds_sample_100 |>
  specify(response = weight) |>
  generate(reps = length(mean_vals), type = "bootstrap") |>
  calculate(stat = "mean") |>
  with_stats(mean_vals)
add_case("boot_sim", visualize(boot))

# Fewer than 10 distinct values: bar chart ----------------------------------------
few_vals <- read_fix("few_values.csv")$stat
few_null <- almonds_sample_100 |>
  specify(response = weight) |>
  hypothesize(null = "point", mu = 3.6) |>
  generate(reps = length(few_vals), type = "bootstrap") |>
  calculate(stat = "mean") |>
  with_stats(few_vals)
add_case("few_right", visualize(few_null) + shade_p_value(0.625, "right"))
add_case("few_two_sided", visualize(few_null) + shade_p_value(0.375, "two-sided"))

# Regression fit ------------------------------------------------------------------
fit_vals <- read_fix("fit_null.csv")
fit_null <- saratoga_houses |>
  specify(price ~ living_area + bedrooms) |>
  hypothesize(null = "independence") |>
  generate(reps = max(fit_vals$replicate), type = "permute") |>
  fit()
stopifnot(identical(fit_null$term, fit_vals$term))
fit_null$estimate <- fit_vals$estimate
obs_fit <- saratoga_houses |>
  specify(price ~ living_area + bedrooms) |>
  fit()
fit_ci <- get_confidence_interval(fit_null, point_estimate = obs_fit, level = 0.95)
out$fit_meta <- list(
  obs = setNames(as.list(obs_fit$estimate), obs_fit$term),
  ci = fit_ci
)
add_case("fit_two_sided", visualize(fit_null) + shade_p_value(obs_fit, "two-sided"), patch = TRUE)
add_case("fit_ci", visualize(fit_null) + shade_confidence_interval(fit_ci), patch = TRUE)

# assume(): theoretical distribution only ------------------------------------------
t_assumed <- evals |>
  specify(score ~ gender) |>
  hypothesize(null = "independence") |>
  assume("t")
out$assume_meta <- list(df = unname(attr(t_assumed, "df")))
add_case("assume_t_right", visualize(t_assumed) + shade_p_value(obs_t, "right"))

# moderndive regression geoms -----------------------------------------------------
add_case(
  "parallel_slopes_se",
  ggplot(evals, aes(x = age, y = score, color = ethnicity)) +
    geom_point() +
    geom_parallel_slopes()
)
add_case(
  "parallel_slopes_no_se",
  ggplot(evals, aes(x = age, y = score, color = ethnicity)) +
    geom_point() +
    geom_parallel_slopes(se = FALSE)
)
add_case(
  "parallel_slopes_level90_fullrange",
  ggplot(evals, aes(x = age, y = score, color = ethnicity)) +
    geom_point() +
    geom_parallel_slopes(level = 0.90, fullrange = TRUE, n = 50)
)
add_case(
  "categorical_model",
  ggplot(evals, aes(x = rank, y = score)) +
    geom_point() +
    geom_categorical_model()
)
add_case(
  "categorical_model_level90",
  ggplot(evals, aes(x = rank, y = score)) +
    geom_point() +
    geom_categorical_model(level = 0.90)
)
add_case(
  "gg_parallel_slopes",
  gg_parallel_slopes("score", "age", "ethnicity", evals)
)

out$versions <- list(
  R = paste(R.version$major, R.version$minor, sep = "."),
  infer = as.character(packageVersion("infer")),
  moderndive = as.character(packageVersion("moderndive")),
  ggplot2 = as.character(packageVersion("ggplot2"))
)

writeLines(
  toJSON(out, auto_unbox = TRUE, digits = I(12), na = "null", null = "null", dataframe = "columns"),
  file.path(fix_dir, "r_viz_reference.json")
)
cat("Wrote", length(out), "entries to", file.path(fix_dir, "r_viz_reference.json"), "\n")
