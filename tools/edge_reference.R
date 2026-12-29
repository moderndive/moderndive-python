#!/usr/bin/env Rscript
# R values for tests/test_parity_edge_cases.py: R spline() and approx(), an
# intercept-only logistic interval, and tidy_summary() with missing values,
# logical, date, and unused-level columns.
#
#   Rscript tools/edge_reference.R

suppressMessages({library(moderndive); library(infer); library(jsonlite)})
o <- list()
o$spline2 <- spline(c(1, 2), c(3, 5), n = 6)
o$spline3 <- spline(c(0, 1, 3), c(1, -1, 4), n = 9)
x <- c(-2, -1.1, 0, 0.4, 1, 2.5, 3); y <- sin(x) + x^2/7
o$spline7 <- spline(x, y, n = 21)
o$approx <- approx(c(0, 1, 1, 2), c(0, 2, 4, 6), xout = c(-1, 0.5, 1, 1.5, 3), ties = mean)$y
d <- data.frame(y = c(1,0,0,1,1,1,0,1,1,1))
o$glm_intercept <- unname(suppressMessages(confint(glm(y ~ 1, binomial, data = d))))
df <- data.frame(a = c(1, NA, 3, 10), b = c(TRUE, FALSE, NA, TRUE), d = as.Date("2026-01-01") + 0:3,
                 e = c("x", NA, "x", "w"), f = factor(c("lo", "hi", "hi", NA), levels = c("lo", "hi", "mid")))
o$tidy <- as.list(as.data.frame(tidy_summary(df, na.rm = TRUE)))
o$tidy_cols <- as.list(as.data.frame(tidy_summary(df, columns = c(f, e), na.rm = TRUE)))
writeLines(toJSON(o, digits = NA, auto_unbox = TRUE, na = "string"), "tests/fixtures/parity/r_edge_reference.json")

# Random small datasets (tiny n, x = n/2, lopsided groups, small expected
# counts): the data and R infer's wrapper results, so the test can rerun the
# same data in Python.
set.seed(20261229)
cases <- list()
for (i in 1:40) {
  n <- sample(c(4:12, 30), 1)
  grp <- sample(c("a", "b"), n, replace = TRUE)
  if (length(unique(grp)) < 2) grp[1:2] <- c("a", "b")
  resp <- sample(c("yes", "no"), n, replace = TRUE, prob = (function(p) c(p, 1 - p))(runif(1, .1, .9)))
  if (length(unique(resp)) < 2) resp[1:2] <- c("yes", "no")
  y <- round(rnorm(n, 10, 3), 1)
  g3 <- sample(c("p", "q", "r"), n, replace = TRUE)
  if (length(unique(g3)) < 3) g3[1:3] <- c("p", "q", "r")
  d <- data.frame(grp = grp, resp = resp, y = y, g3 = g3)
  q <- function(e) tryCatch(as.list(as.data.frame(suppressWarnings(suppressMessages(e)))),
                            error = function(err) list(error = TRUE))
  alt <- sample(c("two-sided", "less", "greater"), 1)
  cases[[i]] <- list(
    data = as.list(d), alt = alt,
    prop_one = q(prop_test(d, response = resp, success = "yes", alternative = alt)),
    prop_one_p = q(prop_test(d, response = resp, success = "yes", p = 0.3, alternative = alt)),
    prop_two = q(prop_test(d, resp ~ grp, success = "yes", order = c("a", "b"), alternative = alt)),
    prop_two_z = q(prop_test(d, resp ~ grp, success = "yes", order = c("a", "b"), z = TRUE)),
    t_one = q(t_test(d, response = y, mu = 10, alternative = alt)),
    t_two = q(t_test(d, y ~ grp, order = c("a", "b"), alternative = alt)),
    chisq_2x2 = q(chisq_test(d, resp ~ grp)),
    chisq_2x3 = q(chisq_test(d, resp ~ g3))
  )
}
writeLines(toJSON(cases, digits = NA, auto_unbox = TRUE, na = "string"),
           "tests/fixtures/parity/r_random_wrappers.json")
