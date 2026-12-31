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
```

# Helpful messages & errors

`moderndive` is built for people *learning* statistics, so its messages and errors
are written to teach, not just to report. They follow the same style as the R
`infer` package: a short **summary line**, then one or more `→` **hint bullets**
telling you what to do next.

There are two kinds:

- **Errors** (`ValueError` / `TypeError`) — something can't proceed, raised with a
  fix-it hint.
- **Informational notes** — a heads-up that doesn't stop your code, emitted as a
  suppressible `ModernDiveMessage` warning.

## Errors that tell you how to fix them

Mistype a column name and you get the available columns back, not a cryptic
`KeyError`:

```{code-cell} python
import moderndive as md
from moderndive import get_correlation

houses = md.load_saratoga_houses()
try:
    get_correlation(houses, "price ~ livng_area")  # typo
except ValueError as e:
    print(e)
```

Pass the wrong kind of object and the error names the fix:

```{code-cell} python
from moderndive import get_regression_table

try:
    get_regression_table("not a fitted model")
except TypeError as e:
    print(e)
```

```{code-cell} python
from moderndive import plot_3d_regression

# plot_3d_regression needs exactly two numeric predictors
try:
    plot_3d_regression(houses, "price ~ living_area")
except ValueError as e:
    print(e)
```

### A missing step in the infer pipeline

`get_confidence_interval()`, `get_p_value()`, and `visualize()` need the
statistics from `calculate()`. Hand them the output of an earlier step and the
error names the step that is missing:

```{code-cell} python
from moderndive import specify, get_confidence_interval

evals = md.load_evals()
boot = specify(evals, response="score").generate(reps=1000, seed=1)   # no calculate()
try:
    get_confidence_interval(boot)
except TypeError as e:
    print(e)
```

### Mistakes that used to give a wrong number

A few mistakes used to run without a word and give a wrong answer. They now
stop, as R `infer` does:

```{code-cell} python
try:
    specify(evals, response="gender").calculate(stat="prop")   # no success=
except ValueError as e:
    print(e)
```

```{code-cell} python
try:
    get_regression_table(md.ols("score ~ age", data=evals).fit(), conf_level=95)
except ValueError as e:
    print(e)
```

The full list:

| Mistake | Before | Now |
| --- | --- | --- |
| `stat="prop"` with no `success=`, or a `success` that is not a value | 0 | error naming the values |
| `hypothesize(null="point")` with no `mu=`, `p=`, or `med=` | a plain bootstrap | error |
| `prop_test(..., p=50)` | NaN | error: use `p=0.5` |
| `get_regression_table(..., conf_level=95)` | NaN interval ends | error: use `0.95` |
| `generate(reps=0)` | an empty result | error |
| missing values in the response or explanatory variable | NaN, or a wrong denominator for `prop` | rows dropped with R's warning |

### Typos get a "Did you mean"

A misspelled column, statistic, interval type, direction, engine, or dataset
gets the closest name back: a name that starts with what you typed (`bty` for
`bty_avg`), or one spelled almost the same.

```{code-cell} python
try:
    specify(evals, response="score").calculate(stat="maen")
except ValueError as e:
    print(e)
```

## Informational notes (and how to silence them)

Some functions point out something useful without stopping. For example, asking
for correlations against several predictors notes that you're getting
predictor-vs-outcome correlations only (not a full pairwise matrix):

```{code-cell} python
import warnings
from moderndive._messaging import ModernDiveMessage

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    get_correlation(houses, "price ~ living_area + bedrooms + bathrooms")

for w in caught:
    if issubclass(w.category, ModernDiveMessage):
        print(w.message)
```

These notes are designed to be **easy to turn off** once you know what they mean.
Many functions take a `quiet=True` flag:

```{code-cell} python
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    get_correlation(houses, "price ~ living_area + bedrooms", quiet=True)

print("messages emitted:", sum(issubclass(w.category, ModernDiveMessage) for w in caught))
```

Or silence every moderndive note globally with a standard `warnings` filter:

```python
import warnings
from moderndive._messaging import ModernDiveMessage

warnings.filterwarnings("ignore", category=ModernDiveMessage)
```

## Why this matters

For a newcomer, the difference between `KeyError: 'livng_area'` and "*Column(s)
not found in the data: livng_area. → Did you mean `living_area`?…*" is the difference
between getting stuck and fixing it in seconds. Because the informational notes
are their own warning category, they're equally easy to **see** while learning and
to **mute** once you're comfortable.
