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

# Plotting: plotly & plotnine

Every plotting function in `moderndive` takes an `engine=` argument:

- `engine="plotly"` (**default**) — interactive figures (`plotly.graph_objects.Figure`).
- `engine="plotnine"` — grammar-of-graphics figures (`plotnine.ggplot`).

The composition syntax is identical across engines, so you can switch a whole
analysis by changing one argument.

```{note}
The figures on this page are **static images** so they render in the docs. In a
notebook or script, the default `engine="plotly"` produces **interactive**
figures (hover, zoom, pan).
```

```{code-cell} python
import moderndive as md
from moderndive import (
    specify, observe, get_confidence_interval,
    visualize, shade_confidence_interval, shade_p_value,
)

boot = (
    md.load_almonds_sample_100().specify(response="weight")
    .generate(reps=1000, type="bootstrap", seed=1)
    .calculate(stat="mean")
)
ci = get_confidence_interval(boot, level=0.95, type="percentile")
ci
```

## visualize() returns an InferPlot

`visualize()` returns a small `InferPlot` wrapper that you compose with shading via
`+` in **both** engines. The underlying figure is on `.figure` (and, for plotnine,
the raw `ggplot` on `.gg`).

```{code-cell} python
visualize(boot) + shade_confidence_interval(ci)
```

```{code-cell} python
# the same plot via the plotnine engine
visualize(boot, engine="plotnine") + shade_confidence_interval(ci)
```

### Keyword form

If you'd rather not use `+`, pass the shading inline (handy for plotly):

```{code-cell} python
visualize(boot, shade_ci=ci)
```

## Shading p-values

```{code-cell} python
spotify = md.load_spotify_metal_deephouse()
obs = observe(spotify, formula="popular_or_not ~ track_genre", success="popular",
              stat="diff in props", order=("metal", "deep-house"))
null = (
    spotify.specify(formula="popular_or_not ~ track_genre", success="popular")
    .hypothesize(null="independence")
    .generate(reps=1000, type="permute", seed=76)
    .calculate(stat="diff in props", order=("metal", "deep-house"))
)
visualize(null) + shade_p_value(obs_stat=obs, direction="right")
```

As in R `infer`, the shaded area follows the bars from the observed statistic
outward, and a two-sided test also shades the other tail, starting at the null
value at the opposite percentile of the simulated statistics:

```{code-cell} python
visualize(null) + shade_p_value(obs_stat=obs, direction="two-sided")
```

## Simulation vs. theory overlays

`method="theoretical"` draws only the theory curve and `method="both"` draws it
over a density histogram. The curve is the one R `infer` pairs with the
variables: here a numeric response and a two-group explanatory variable, so a
t distribution with Welch's degrees of freedom. `"both"` needs a standardized
statistic (`"t"`, `"z"`, `"F"`, or `"Chisq"`), and both methods warn that the
conditions are not checked for you, as R does.

```{code-cell} python
evals = md.load_evals()
null_t = (
    evals.specify(formula="score ~ gender")
    .hypothesize(null="independence")
    .generate(reps=1000, type="permute", seed=1)
    .calculate(stat="t", order=("male", "female"))
)
visualize(null_t, method="both")        # density histogram + t curve
```

```{code-cell} python
visualize(null_t, method="theoretical")  # just the t curve
```

## Faceted regression-coefficient plots

`visualize_fit` shows one panel per term, and shading is **per-facet**:

```{code-cell} python
from moderndive.infer.viz import visualize_fit

houses = md.load_saratoga_houses()
boot_fit = (
    houses.specify(formula="price ~ living_area + bedrooms")
    .generate(reps=1000, type="bootstrap", seed=1)
    .fit()
)
visualize_fit(boot_fit) + shade_confidence_interval(boot_fit.get_confidence_interval())
```

## Model plots

```{code-cell} python
from moderndive import gg_parallel_slopes

# se=True adds the confidence band R's geom_parallel_slopes() draws by default
gg_parallel_slopes(evals, response="score", explanatory="age", by="gender", se=True)
```

```{code-cell} python
from moderndive import gg_categorical_model

gg_categorical_model(evals, response="score", explanatory="rank")
```

```{code-cell} python
from moderndive import pairplot

# Scatterplot matrix (~ GGally::ggpairs)
pairplot(md.load_coffee_quality(), columns=["total_cup_points", "aroma", "flavor"])
```

## Saving figures

```python
p = visualize(boot)            # plotly
p.save("dist.html")            # interactive HTML (no extra deps)
p.save("dist.png")             # static image — needs: pip install "moderndive[image]"

g = visualize(boot, engine="plotnine")
g.save("dist.png", width=6, height=4, dpi=150)
```

`pairplot(..., engine="seaborn")` (alias `"plotnine"`) returns a Matplotlib figure
if you prefer the seaborn-backed scatterplot matrix.
