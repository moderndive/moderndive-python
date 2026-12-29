---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  name: python3
---

```{code-cell} python
:tags: [remove-input]
import warnings
warnings.filterwarnings("ignore", message="Please be cautious in reporting a p-value of 0")
```

# Beyond R infer: more models for `fit()`

`fit()` fits a regression model to the observed data or to each replicate of
`generate()`. With no arguments it does what R `infer`'s `fit()` does: a linear
model for a numeric response, and a logistic model for a two-level categorical
response. This page shows the arguments that go further, and where to go for
models that `fit()` does not cover.

| What | Same as R infer? |
|---|---|
| `family=` (Poisson, Gamma, probit, ...) | Yes. R `infer` passes `family` on to `glm()`. |
| `weights=` and `offset=` | Yes for the observed fit. In resamples, the package moves each value with its row, and R `infer` does not (see below). |
| Other keyword arguments (`maxiter=`, ...) | They go to statsmodels' `.fit()`, as R's go to `glm()`. |
| `permutation="freedman-lane"` | No. This is an addition, for tests with several explanatory variables. |

The results of `family=`, `weights=`, and `offset=` are checked against R
(`tests/test_fit_extensions.py`).

```{code-cell} python
import numpy as np
import polars as pl
import moderndive as md
from moderndive import specify

gss = md.load_gss()
```

## Choose the model family

`hompop` is the number of people in a household: a count. A Poisson model is
the usual model for a count. `family="poisson"` fits one, and the coefficients
are on the log scale:

```{code-cell} python
spec = specify(gss, formula="hompop ~ age + sex")
observed = spec.fit(family="poisson")
observed
```

The rest of the workflow does not change. A bootstrap distribution of the
coefficients gives an interval for each one:

```{code-cell} python
boot = spec.generate(reps=1000, type="bootstrap", seed=76).fit(family="poisson")
boot.get_confidence_interval(level=0.95, point_estimate=observed)
```

`family` takes R's names: `"gaussian"`, `"binomial"`, `"quasibinomial"`,
`"poisson"`, `"quasipoisson"`, `"Gamma"`, and `"inverse.gaussian"`. The quasi
families give the same estimates as their base families. For a link other than
the default, pass a statsmodels family, for example a probit model:

```{code-cell} python
import statsmodels.api as sm

probit = sm.families.Binomial(link=sm.families.links.Probit())
specify(gss, formula="college ~ age + hours", success="degree").fit(family=probit)
```

A categorical response needs a binomial family. A numeric 0/1 response can use
`family="binomial"` too.

## Weights and offsets

`gss` has a survey weight in the column `weight`. Give `weights` a column name,
or one number for each row:

```{code-cell} python
spec = specify(gss, formula="hours ~ age + college")
spec.fit(weights="weight")
```

In R, these weights are glm's *prior weights* (statsmodels calls them
`var_weights`). An `offset` is a term with a coefficient fixed at 1, such as the
log of an exposure in a Poisson model.

**A difference from R.** R `infer` evaluates `weights` before `glm()` sees them,
so a bare column name gives an error and the weights must be a vector. On
bootstrap replicates, R then uses that vector in the original row order, so the
weights do not stay with their rows. The package attaches the weights and the
offset to the rows before the rows are resampled:

```{code-cell} python
boot = spec.generate(reps=500, type="bootstrap", seed=1).fit(weights="weight")
boot.get_confidence_interval(level=0.95)
```

## A test of one variable when the others stay in the model

To test one coefficient of a model with several explanatory variables, R
`infer` shuffles the response. That breaks the link between the response and
*every* explanatory variable, not only the one under test. When another
variable has a large effect and is correlated with the one under test, the null
distribution is too wide, and the test misses real effects. The documentation
of R `infer` notes that this test needs more assumptions with several
explanatory variables, and names Anderson (2001) for other methods.

The Freedman–Lane method (Freedman and Lane, 1983) tests each term with the
other terms held in the model:

1. Fit the model without the term under test, and keep its fitted values and
   residuals.
2. Shuffle the residuals, and add them back to the fitted values.
3. Fit the full model to that new response, and keep the coefficient of the
   term under test.

The data below are simulated, so the answer is known: `x2` has a real effect,
and `x1`, which is correlated with `x2`, has a large one.

```{code-cell} python
rng = np.random.default_rng(7)
x1 = rng.normal(size=40)
x2 = 0.7 * x1 + np.sqrt(0.51) * rng.normal(size=40)
y = 3 * x1 + 0.8 * x2 + rng.normal(size=40)
sim = pl.DataFrame({"y": y, "x1": x1, "x2": x2})

spec = specify(sim, formula="y ~ x1 + x2")
observed = spec.fit()
null = spec.hypothesize(null="independence").generate(reps=999, type="permute", seed=1)

pl.concat(
    [
        null.fit().get_p_value(observed, "two-sided").with_columns(method=pl.lit("response")),
        null.fit(permutation="freedman-lane")
        .get_p_value(observed, "two-sided")
        .with_columns(method=pl.lit("freedman-lane")),
    ]
).filter(pl.col("term") == "x2")
```

The response permutation misses the effect of `x2`, and the Freedman–Lane
permutation finds it. (A p-value of 0 here means that none of the 999
permuted coefficients was as far from 0 as the observed one.)

The script `tools/freedman_lane_simulation.py` repeats this with 400 simulated
datasets where `x2` has *no* effect (n = 30, skewed errors, the 5% level):

| Method | Rejected | Mean SD of the null distribution of `x2` |
|---|---|---|
| response | 0.0% | 0.867 |
| Freedman–Lane | 4.0% | 0.262 |

The SD of the observed `x2` coefficient across the 400 datasets was 0.256. The
Freedman–Lane null distribution has about that spread, and it rejects close to
5% of the time (the Monte Carlo standard error is 1.1 percentage points). The
response permutation gives a null distribution more than three times as wide,
so it almost never rejects.

`permutation="freedman-lane"` works with a linear model (a numeric response and
the default family) and `generate(type="permute")`. The intercept rows use the
response permutation, because the intercept has no reduced model to test
against. With one explanatory variable, the two methods give the same
distribution.

## Models that `fit()` does not cover

These need another package. Each one reports its own standard errors or
intervals, or can be put inside a resampling loop.

| Model or task | Package and function |
|---|---|
| A categorical response with more than two levels | statsmodels [`MNLogit`](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.MNLogit.html) (R: `nnet::multinom`, `parsnip::multinom_reg`) |
| Groups or repeated measures (random effects) | statsmodels [`MixedLM`](https://www.statsmodels.org/stable/mixed_linear.html) |
| Robust regression (outliers) | statsmodels [`RLM`](https://www.statsmodels.org/stable/rlm.html) |
| Negative binomial counts | statsmodels [`NegativeBinomial`](https://www.statsmodels.org/stable/generated/statsmodels.discrete.discrete_model.NegativeBinomial.html) |
| A permutation test of any statistic | SciPy [`permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) |
| A bootstrap interval of any statistic | SciPy [`bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) |
| How much a prediction model depends on a feature | scikit-learn [`permutation_importance`](https://scikit-learn.org/stable/modules/permutation_importance.html) |

A multinomial model of party affiliation, with statsmodels. `MNLogit` needs the
response as numeric codes: 0 is `dem` (the reference level), 1 is `ind`, 2 is
`rep`, and 3 is `other`. The output columns 0, 1, and 2 are codes 1, 2, and 3,
each compared with `dem`:

```{code-cell} python
import statsmodels.formula.api as smf

party = gss.filter(pl.col("partyid") != "DK").with_columns(
    party_code=pl.col("partyid").to_physical()
)
smf.mnlogit("party_code ~ age + college", data=party.to_pandas()).fit(disp=0).params
```

A permutation test and a bootstrap interval of any statistic, with SciPy:

```{code-cell} python
from scipy import stats

degree = gss.filter(pl.col("college") == "degree")["hours"].to_numpy()
no_degree = gss.filter(pl.col("college") == "no degree")["hours"].to_numpy()


def diff_in_means(a, b, axis):
    return a.mean(axis=axis) - b.mean(axis=axis)


test = stats.permutation_test(
    (degree, no_degree), diff_in_means, vectorized=True, rng=np.random.default_rng(1)
)
interval = stats.bootstrap(
    (gss["hours"].to_numpy(),), np.mean, method="percentile", rng=np.random.default_rng(1)
)
test.pvalue, interval.confidence_interval
```

Permutation importance with scikit-learn (not run here, because scikit-learn is
not a dependency of this package). It shuffles one feature in the test data
and measures how much the score falls:

```python
from sklearn.inspection import permutation_importance

result = permutation_importance(model, X_test, y_test, n_repeats=30, random_state=1)
result.importances_mean
```

Permutation importance answers a prediction question: how much does this model's
score depend on this feature? The Freedman–Lane test answers an explanation
question: is this coefficient different from zero when the other variables stay
in the model?

## References

- Anderson, M. J. (2001). Permutation tests for univariate or multivariate
  analysis of variance and regression. *Canadian Journal of Fisheries and
  Aquatic Sciences*, 58(3), 626–639. <https://doi.org/10.1139/cjfas-58-3-626>
- Freedman, D., and Lane, D. (1983). A nonstochastic interpretation of reported
  significance levels. *Journal of Business and Economic Statistics*, 1(4),
  292–298. <https://doi.org/10.1080/07350015.1983.10509354>
