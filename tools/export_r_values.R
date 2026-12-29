#!/usr/bin/env Rscript
# Export every moderndive and infer dataset, value for value, as JSON for
# tools/check_data_values.py. One file per dataset: {"columns": {...},
# "levels": {...}}, with factor levels kept so their order is checked too.
#
#   Rscript tools/export_r_values.R /tmp/r_values
#
# Date-times are written as epoch seconds (time zones differ on purpose; see
# doc/r-compatibility.md) and dates as "YYYY-MM-DD" text.

suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = TRUE)
out <- if (length(args)) args[[1]] else "r_values"
dir.create(out, showWarnings = FALSE, recursive = TRUE)

for (pkg in c("moderndive", "infer")) {
  names <- data(package = pkg)$results[, "Item"]
  for (nm in names) {
    e <- new.env()
    suppressWarnings(data(list = nm, package = pkg, envir = e))
    if (!exists(nm, envir = e, inherits = FALSE)) next
    df <- get(nm, envir = e)
    if (!is.data.frame(df)) next
    levels <- list()
    cols <- list()
    for (c in names(df)) {
      x <- df[[c]]
      if (is.factor(x)) {
        levels[[c]] <- I(levels(x))
        x <- as.character(x)
      } else if (inherits(x, "POSIXct")) {
        x <- as.numeric(x)
      } else if (inherits(x, "Date")) {
        x <- format(x, "%Y-%m-%d")
      } else if (inherits(x, c("difftime", "hms"))) {
        x <- as.numeric(x)
      }
      cols[[c]] <- if (length(x) == 1) I(x) else x
    }
    writeLines(
      toJSON(list(package = pkg, columns = cols, levels = levels),
             auto_unbox = TRUE, digits = NA, na = "null"),
      file.path(out, paste0(nm, ".json"))
    )
    cat(sprintf("%-28s %-11s %7d x %3d\n", nm, pkg, nrow(df), ncol(df)))
  }
}
