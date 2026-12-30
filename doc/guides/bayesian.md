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
import matplotlib
matplotlib.use("Agg")
import plotly.io as pio
pio.renderers.default = "png"
```

# Bayesian posteriors

A *posterior* gives each possible value of an unknown quantity a probability,
after the data. From it you can read a *credible interval* (a range with a stated
probability of holding the quantity) and the probability of a claim, such as "the
share is above one half." Every posterior here starts from a *prior*, the weights
before the data, and the answer depends on that choice.

Neither R `moderndive` nor R `infer` has these tools. They are additions:

| Tool | What it gives | Checked against |
|---|---|---|
| `posterior_grid()` | Any posterior on a grid of candidate values | The grid code the book teaches, and the exact posteriors below |
| `beta_posterior()` | The exact posterior of a share | `scipy.stats.beta` |
| `normal_posterior()` | The exact posterior of a mean, with the scatter held fixed | The closed form |
| `generate(type="bayesian bootstrap")` | A posterior for a statistic, with no model for the data | The known mean and variance of its draws |

```{code-cell} python
import numpy as np
import polars as pl
import moderndive as md
from scipy import stats
```

## A posterior on a grid

List candidate values, give each a prior weight, multiply by the likelihood (how
well each candidate explains the data), and scale the products to add up to 1.
Here the data are 37 wins in 63 tries, and the prior is flat (`prior=None`):

```{code-cell} python
wins, losses = 37, 26
ladder = np.round(np.arange(0, 1.001, 0.01), 2)
grid = md.posterior_grid(ladder, likelihood=lambda p: p**wins * (1 - p) ** losses)
grid.data.filter(pl.col("posterior") > 0.03)
```

```{code-cell} python
grid.credible_interval(level=0.95)
```

`credible_interval()` gives the candidates where the running total of the
posterior weight first reaches 0.025 and 0.975. `prob_above()` adds up the weight
of the candidates above a value:

```{code-cell} python
grid.prob_above(0.5)
```

For many data points the likelihoods are too small for the computer to store.
Give `log_likelihood=` instead; it is scaled before the exponent is taken:

```{code-cell} python
fine = md.posterior_grid(
    np.linspace(0, 1, 10001),
    log_likelihood=lambda p: stats.binom.logpmf(wins, wins + losses, p),
)
fine.credible_interval()
```

### Two or more parameters

A dict of ladders makes a grid of every combination. The likelihood function
takes the columns in order. `marginal()`, or `param=` on the summaries, adds up
the weights of the other parameters:

```{code-cell} python
evals = md.load_evals()
x = (evals["bty_avg"] - evals["bty_avg"].mean()).to_numpy()
y = evals["score"].to_numpy()
sigma = 0.53                         # the scatter, held fixed

def log_lik(slope, intercept):
    resid = y[:, None] - (intercept + slope * x[:, None])
    return -np.sum(resid**2, axis=0) / (2 * sigma**2)

line = md.posterior_grid(
    {"slope": np.linspace(0, 0.14, 141), "intercept": np.linspace(4.07, 4.27, 81)},
    log_likelihood=log_lik,
)
line.credible_interval(param="slope")
```

`edge_weight()` is the posterior weight on the edge of the grid. If it is not
close to 0, the posterior goes on past the ends of a ladder: widen the grid.

```{code-cell} python
line.edge_weight()
```

## Exact posteriors

For a share with a beta prior, and for a mean with a normal prior and a fixed
scatter, the posterior has a formula. Use these to check a grid:

```{code-cell} python
exact = md.beta_posterior(wins, losses)      # flat prior: Beta(1, 1)
exact.credible_interval()
```

```{code-cell} python
exact.prob_above(0.5)
```

```{code-cell} python
almonds = md.load_almonds_sample_100()
md.normal_posterior(
    almonds["weight"], prior_mean=3.5, prior_sd=0.5
).credible_interval()
```

`normal_posterior(sigma=None)` uses the sample standard deviation as if it were
known, so for a small sample its interval is a little too narrow. `prior_sd=np.inf`
is a flat prior.

## The Bayesian bootstrap

The Bayesian bootstrap (Rubin, 1981) gives each row a random weight, drawn so
that the weights of a replicate add up to 1 (a flat Dirichlet distribution), in
place of drawing rows with replacement. It needs no model for the data. The rest
of the grammar is the same:

```{code-cell} python
posterior = (
    almonds.specify(response="weight")
    .generate(reps=1000, type="bayesian bootstrap", seed=1)
    .calculate(stat="mean")
)
posterior.get_confidence_interval(level=0.95)
```

The interval is a credible interval: the middle 95% of the posterior draws.
`prob_above()` and `prob_below()` give the probability of a claim:

```{code-cell} python
posterior.prob_above(3.65)
```

It supports `mean`, `prop`, `diff in means`, `diff in props`, `slope`, and
`correlation`. A Bayesian bootstrap is a posterior, not a null distribution, so
it does not go with `hypothesize()` or `get_p_value()`.

## References

- Rubin, D. B. (1981). The Bayesian bootstrap. *The Annals of Statistics*, 9(1),
  130–134.
