#!/usr/bin/env Rscript
# Record the factor levels of every R `moderndive` and `infer` dataset, in R's
# order, so the Python build can store those columns as polars Enums. The level
# order sets the baseline group of a regression and the default `order` of a
# two-group statistic, so it must match R.
#
#   Rscript tools/export_factor_levels.R [MODERNDIVE_DATA_DIR] > tools/r_factor_levels.json
#
# With MODERNDIVE_DATA_DIR (for example ../moderndive/data), the moderndive
# datasets are read from that source tree's .rda files instead of the
# installed package, so an unreleased data change is picked up.

suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
md_dir <- if (length(args) >= 1) args[[1]] else NA_character_

levels_of <- function(df) {
  out <- list()
  for (col in names(df)) {
    if (is.factor(df[[col]])) out[[col]] <- I(levels(df[[col]]))
  }
  out
}

datasets_from_pkg <- function(pkg) {
  items <- unique(sub("\\s.*$", "", data(package = pkg)$results[, "Item"]))
  res <- list()
  for (nm in items) {
    env <- new.env()
    data(list = nm, package = pkg, envir = env)
    if (exists(nm, envir = env, inherits = FALSE) && is.data.frame(env[[nm]])) {
      res[[nm]] <- env[[nm]]
    }
  }
  res
}

datasets_from_dir <- function(dir) {
  res <- list()
  for (f in list.files(dir, pattern = "\\.rda$", full.names = TRUE)) {
    env <- new.env()
    load(f, envir = env)
    for (nm in ls(env)) if (is.data.frame(env[[nm]])) res[[nm]] <- env[[nm]]
  }
  res
}

md <- if (is.na(md_dir)) datasets_from_pkg("moderndive") else datasets_from_dir(md_dir)
all_sets <- c(md, datasets_from_pkg("infer"))

out <- list()
for (nm in sort(names(all_sets))) {
  lv <- levels_of(all_sets[[nm]])
  if (length(lv) > 0) out[[nm]] <- lv
}
cat(toJSON(out, pretty = TRUE, auto_unbox = TRUE))
cat("\n")
