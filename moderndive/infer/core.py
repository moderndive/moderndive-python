"""Core classes for the infer grammar: specify / hypothesize / generate / calculate / fit.

Mirrors the R ``infer`` pipeline. Because polars DataFrames have no ``.specify``
method, the pipeline entry point is the module-level :func:`specify` function:

    bootstrap_means = (
        specify(almonds_sample_100, response="weight")
        .generate(reps=1000, type="bootstrap")
        .calculate(stat="mean")
    )

    null = (
        specify(spotify, formula="popular_or_not ~ track_genre", success="popular")
        .hypothesize(null="independence")
        .generate(reps=1000, type="permute")
        .calculate(stat="diff in props", order=("metal", "deep-house"))
    )

    # Multiple regression: fit() instead of calculate()
    boot_fits = (
        specify(coffee, formula="total_cup_points ~ aroma + flavor")
        .generate(reps=1000, type="bootstrap")
        .fit()
    )
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .._messaging import (
    check_columns,
    check_data_frame,
    did_you_mean,
    helpful_error,
    looks_like_percent,
)
from . import resample as _resample
from . import statistics as _stats

# Statistics that compare two groups, so they need `order` (R infer's check_order()).
_ORDER_STATS = frozenset(
    {
        "diff in means",
        "diff in medians",
        "diff in props",
        "ratio of means",
        "ratio of props",
        "odds ratio",
    }
)


def _levels(series) -> list:
    """Levels present in a column, in R's order: an Enum's or Categorical's
    category order, else sorted (R sorts a character column's values)."""
    if not isinstance(series, pl.Series):
        series = pl.Series(series)
    present = series.drop_nulls().unique().to_list()
    if isinstance(series.dtype, pl.Enum):
        return [c for c in series.dtype.categories if c in present]
    if isinstance(series.dtype, pl.Categorical):
        # Category order is the order of the physical codes. (polars 2 removed
        # .cat.get_categories(); this gives the same order on polars 1.)
        values = series.drop_nulls()
        coded = pl.DataFrame({"v": values, "p": values.to_physical()})
        return coded.unique("v").sort("p")["v"].to_list()
    return sorted(present)


def _check_order(spec: Specification, stat, order):
    """Resolve and check ``order`` the way R infer's ``check_order()`` does.

    A two-group statistic without ``order`` uses the explanatory variable's
    levels in their order, with R's warning. ``order`` on a statistic that does
    not use it is ignored, with R's warning. A level that is not in the data is
    an error.
    """
    single = spec.explanatory is not None and spec.explanatory in spec.data.columns
    uses_order = isinstance(stat, str) and single and (stat in _ORDER_STATS or stat in ("t", "z"))
    if not uses_order:
        if order is not None and isinstance(stat, str):
            warnings.warn(
                "Statistic is not based on a difference or ratio; the `order` argument "
                "will be ignored. Check the calculate() documentation for details.",
                UserWarning,
                stacklevel=4,
            )
            return None
        return order
    levels = _levels(spec.data[spec.explanatory])
    if order is None:
        if len(levels) != 2:
            raise ValueError(
                f"stat {stat!r} needs an explanatory variable with two levels; "
                f"{spec.explanatory!r} has {len(levels)}. Pass order=(level1, level2)."
            )
        a, b = (str(levels[0]), str(levels[1]))
        warnings.warn(
            "The statistic is based on a difference or ratio; by default, for "
            f'difference-based statistics, the explanatory variable is subtracted in the order "{a}" - '
            f'"{b}", or divided in the order "{a}" / "{b}" for ratio-based statistics. To '
            f'specify this order yourself, supply `order=("{a}", "{b}")` to the calculate() '
            "function.",
            UserWarning,
            stacklevel=4,
        )
        return (levels[0], levels[1])
    order = tuple(order)
    if len(order) != 2:
        raise ValueError(
            helpful_error(
                "`order` is expecting only two entries.",
                f'Name both groups, first minus second: order=("{levels[0]}", "{levels[-1]}").',
            )
        )
    for level in order:
        if level not in levels:
            shown = ", ".join(repr(lv) for lv in levels[:10])
            raise ValueError(
                helpful_error(
                    f"{level} is not a level of the explanatory variable.",
                    f"The levels of `{spec.explanatory}` are {shown}; capital letters count.",
                )
            )
    return order


_SE_STATS = ("mean", "prop", "diff in means", "diff in props")


def _se_of(resp: np.ndarray, expl: np.ndarray | None, stat, success, order) -> float:
    """The standard error of ``stat`` computed from these rows (for one sample,
    or for one bootstrap resample). ``stat`` must be in ``_SE_STATS``."""
    if stat == "mean":
        x = resp.astype(float)
        if x.size < 2:
            return float("nan")
        return float(np.std(x, ddof=1) / np.sqrt(x.size))
    if stat == "prop":
        p = float(np.mean(resp == success))
        return float(np.sqrt(p * (1 - p) / resp.size))
    groups = [resp[expl == g] for g in order]
    if stat == "diff in means":
        if min(g.size for g in groups) < 2:
            return float("nan")
        return float(np.sqrt(sum(np.var(g.astype(float), ddof=1) / g.size for g in groups)))
    if min(g.size for g in groups) == 0:
        return float("nan")
    props = [float(np.mean(g == success)) for g in groups]
    return float(
        np.sqrt(sum(abs(p * (1 - p) / g.size) for p, g in zip(props, groups, strict=True)))
    )


def _standard_error(spec: Specification, stat, order) -> float | None:
    """The standard error R infer attaches to an observed statistic (for
    theory-based intervals): mean, prop, diff in means, diff in props."""
    if not isinstance(stat, str) or stat not in _SE_STATS:
        return None
    return _se_of(spec._response_values, spec._explanatory_values, stat, spec.success, order)


def _parse_formula(formula: str) -> tuple[str, str | None]:
    """Parse ``"y ~ x"`` → (response, explanatory). ``x`` may be ``NULL``/``None``.

    For multiple terms (``"y ~ a + b"``) the explanatory is returned as the whole
    right-hand side string; single-variable stats use it as a column name, while
    :meth:`GeneratedReplicates.fit` uses the full formula instead.
    """
    if "~" not in formula:
        bullets = ["Put the response on the left of ~ and the explanatory variable on the right."]
        if "=" in formula:
            bullets.insert(0, "Use `~` (tilde), not `=`.")
        raise ValueError(
            helpful_error(f"formula {formula!r} must contain '~' (e.g. 'y ~ x')", *bullets)
        )
    lhs, rhs = (side.strip() for side in formula.split("~", 1))
    explanatory = None if rhs in ("", "NULL", "None", "1", ".") else rhs
    return lhs, explanatory


@dataclass(frozen=True)
class Specification:
    """Result of :func:`specify`: the chosen response (+ optional explanatory)."""

    data: pl.DataFrame
    response: str
    explanatory: str | None = None
    success: object | None = None
    formula: str | None = None

    @property
    def _response_values(self) -> np.ndarray:
        return self.data[self.response].to_numpy()

    @property
    def _explanatory_values(self) -> np.ndarray | None:
        # Single-column explanatory only (used by single-variable statistics).
        if self.explanatory is None or self.explanatory not in self.data.columns:
            return None
        return self.data[self.explanatory].to_numpy()

    def _full_formula(self) -> str:
        if self.formula is not None:
            return self.formula
        if self.explanatory is None:
            return f"{self.response} ~ 1"
        return f"{self.response} ~ {self.explanatory}"

    def hypothesize(
        self,
        null: str,
        *,
        mu: float | None = None,
        med: float | None = None,
        p: float | dict | None = None,
        sigma: float | None = None,
    ) -> Hypothesis:
        if null not in ("point", "independence", "paired independence"):
            raise ValueError(
                helpful_error(
                    "null must be 'point', 'independence', or 'paired independence'",
                    'Use null="point" with mu=, p=, or med= for one variable, '
                    'and null="independence" for two.',
                )
            )
        _check_hypothesis(self, null, mu=mu, med=med, p=p, sigma=sigma)
        return Hypothesis(spec=self, null=null, mu=mu, med=med, p=p, sigma=sigma)

    def generate(
        self,
        reps: int,
        type: str = "bootstrap",
        *,
        variables: str | None = None,
        seed: int | None = None,
    ) -> GeneratedReplicates:
        return _generate(
            self, hypothesis=None, reps=reps, type=type, variables=variables, seed=seed
        )

    def calculate(
        self,
        stat,
        *,
        order: tuple[object, object] | None = None,
        mu: float | None = None,
        p: float | dict | None = None,
        sigma: float | None = None,
    ) -> ObservedStatistic:
        """Compute the observed statistic (no resampling)."""
        _check_stat(self, stat, sigma)
        order = _check_order(self, stat, order)
        value = _stats.compute_statistic(
            self._response_values,
            self._explanatory_values,
            stat,
            success=self.success,
            order=order,
            mu=mu,
            p=p,
            sigma=sigma,
        )
        label = stat if isinstance(stat, str) else "stat"
        return ObservedStatistic(value=value, stat=label, se=_standard_error(self, stat, order))

    def assume(self, distribution: str, df: object | None = None):
        """Set a theoretical sampling distribution for these variables (see :func:`assume`)."""
        from .theoretical import assume as _assume

        return _assume(self, distribution, df=df)

    # British-spelling alias (infer parity).
    def hypothesise(self, null: str, *, mu=None, med=None, p=None, sigma=None):
        return self.hypothesize(null, mu=mu, med=med, p=p, sigma=sigma)

    def fit(self, family=None, *, weights=None, offset=None, **kwargs) -> FitResult:
        """Fit the observed model, as R infer's ``fit()`` does (see :func:`_fit_model`).

        ``family``, ``weights``, and ``offset`` match the arguments that R infer
        passes on to ``glm()``; other keyword arguments go to the statsmodels
        ``.fit()`` call (for example ``maxiter``).
        """
        data = _attach_fit_columns(self, self.data, weights, offset)
        return FitResult(data=_fit_model(self, data, family=family, fit_kwargs=kwargs))


# Hidden columns that carry `weights` and `offset` through resampling, so that
# each value stays with its row (R infer does not move them; see the docs).
_WEIGHTS_COL = "__moderndive_weights__"
_OFFSET_COL = "__moderndive_offset__"

_FAMILY_NAMES = (
    "gaussian",
    "binomial",
    "quasibinomial",
    "poisson",
    "quasipoisson",
    "Gamma",
    "inverse.gaussian",
)


def _resolve_family(family):
    """A statsmodels family for ``family``: R's name (a string) or a family object.

    The quasi families give the same estimates as their base families, and
    ``fit()`` reports only estimates, so they map to the base family.
    """
    import statsmodels.api as sm

    if family is None or isinstance(family, sm.families.Family):
        return family
    if isinstance(family, str):
        fams = sm.families
        mapping = {
            "gaussian": fams.Gaussian,
            "binomial": fams.Binomial,
            "quasibinomial": fams.Binomial,
            "poisson": fams.Poisson,
            "quasipoisson": fams.Poisson,
            "gamma": fams.Gamma,
            "inverse.gaussian": fams.InverseGaussian,
            "inverse_gaussian": fams.InverseGaussian,
        }
        maker = mapping.get(family.lower())
        if maker is not None:
            return maker()
    names = ", ".join(repr(n) for n in _FAMILY_NAMES)
    raise ValueError(
        f"family must be one of {names}, or a statsmodels family such as "
        f"sm.families.Binomial(link=sm.families.links.Probit()); got {family!r}."
    )


def _fit_column(spec: Specification, data: pl.DataFrame, value, arg: str) -> np.ndarray:
    """The ``weights`` or ``offset`` values: a column name or one value per row."""
    if isinstance(value, str):
        if value not in data.columns:
            raise ValueError(f"{arg}={value!r} is not a column of the data.")
        series = data[value]
        if not series.dtype.is_numeric():
            raise ValueError(f"{arg}={value!r} must be a numeric column.")
        values = series.cast(pl.Float64).to_numpy()
    else:
        values = np.asarray(value, dtype=float).ravel()
        if values.shape[0] != data.height:
            raise ValueError(
                f"{arg} has {values.shape[0]} values, but the data has {data.height} rows."
            )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{arg} must not contain missing or infinite values.")
    if arg == "weights" and np.any(values < 0):
        raise ValueError("weights must not be negative.")
    return values


def _attach_fit_columns(spec: Specification, data: pl.DataFrame, weights, offset) -> pl.DataFrame:
    """``data`` with hidden ``weights``/``offset`` columns, so resampling moves them."""
    extra = []
    if weights is not None:
        extra.append(pl.Series(_WEIGHTS_COL, _fit_column(spec, data, weights, "weights")))
    if offset is not None:
        extra.append(pl.Series(_OFFSET_COL, _fit_column(spec, data, offset, "offset")))
    return data.with_columns(extra) if extra else data


def _fit_model(
    spec: Specification,
    data: pl.DataFrame,
    *,
    family=None,
    fit_kwargs: dict | None = None,
) -> pl.DataFrame:
    """One model fit, as R infer's ``fit()`` makes it (``term``, ``estimate``).

    With no ``family``, a numeric response gets a linear model and a two-level
    categorical response gets logistic regression, as in R. As in R, the
    ``success`` level (if given) becomes the reference level, so the model gives
    the log odds of the other level. A ``family`` replaces that default, as
    ``fit(family = ...)`` does in R; a categorical response needs a binomial
    family. ``weights`` (R's prior weights, statsmodels' ``var_weights``) and
    ``offset`` come in the hidden columns of :func:`_attach_fit_columns`.
    Terms follow R's order and R's raw names (``collegedegree``, ``intercept``).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    from ..modeling import _clean_term, _r_column_order

    fit_kwargs = fit_kwargs or {}
    fam = _resolve_family(family)
    response = spec.response
    frame = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    weights = frame[_WEIGHTS_COL].to_numpy() if _WEIGHTS_COL in frame.columns else None
    offset = frame[_OFFSET_COL].to_numpy() if _OFFSET_COL in frame.columns else None
    series = frame[response]
    if series.dtype.is_numeric():
        plain = fam is None and weights is None and offset is None and not fit_kwargs
        if plain:
            model = smf.ols(spec._full_formula(), data=frame.to_pandas()).fit()
        fam = fam or sm.families.Gaussian()
    else:
        levels = _levels(series)
        if len(levels) > 2:
            raise ValueError(
                "infer does not support fitting models for categorical response variables "
                "with more than two levels."
            )
        if fam is not None and not isinstance(fam, sm.families.Binomial):
            raise ValueError(
                f"A categorical response ({response!r}) needs family='binomial'; "
                f"got a {type(fam).__name__} family. For a count or a measurement, "
                "use a numeric response."
            )
        if spec.success is not None:
            levels = [spec.success] + [lv for lv in levels if lv != spec.success]
        coded = (series != levels[0]).cast(pl.Int64)
        frame = frame.with_columns(coded.alias(response))
        fam = fam or sm.families.Binomial()
        plain = False
    if not plain:
        model = smf.glm(
            spec._full_formula(),
            data=frame.to_pandas(),
            family=fam,
            var_weights=weights,
            offset=offset,
        ).fit(**fit_kwargs)
    terms = [_clean_term(t, delim="") for t in model.params.index]
    estimates = model.params.to_numpy()
    order = _r_column_order(model)
    if order is not None:
        terms = [terms[i] for i in order]
        estimates = estimates[order]
    return pl.DataFrame({"term": terms, "estimate": estimates})


def _check_hypothesis(spec: Specification, null, *, mu, med, p, sigma) -> None:
    """R infer's checks on hypothesize(), plus checks that the values are numbers."""
    for arg, value in (("mu", mu), ("med", med), ("sigma", sigma)):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float, np.number))
        ):
            raise TypeError(
                helpful_error(
                    f"`{arg}` must be a number, not a {type(value).__name__} ({value!r}).",
                    f'Leave out the quotes: {arg}=4, not {arg}="4".',
                )
            )
    if p is not None and not isinstance(p, dict):
        if isinstance(p, bool) or not isinstance(p, (int, float, np.number)):
            raise TypeError(
                helpful_error(
                    f"`p` must be a number between 0 and 1, not a {type(p).__name__} ({p!r}).",
                    'For example p=0.5. For several levels, give a dict: p={"a": 0.5, "b": 0.5}.',
                )
            )
        if not 0 < p < 1:
            hint = (
                f"A percentage goes in as a proportion: p={p / 100:g}."
                if looks_like_percent(p)
                else "For example p=0.5."
            )
            raise ValueError(helpful_error(f"`p` must be between 0 and 1, not {p}.", hint))
    if null == "point":
        if mu is None and med is None and p is None and sigma is None:
            raise ValueError(
                helpful_error(
                    "You must specify exactly one of `p`, `mu`, `med`, or `sigma`.",
                    'Give the value under the null, for example hypothesize(null="point", mu=4) '
                    "for a mean, or p=0.5 for a proportion.",
                )
            )
        if p is not None and not isinstance(p, dict) and spec.success is None:
            raise ValueError(
                helpful_error(
                    "A point null regarding a proportion requires that `success` be indicated "
                    "in `specify()`.",
                    'For example specify(df, response="gender", success="female").',
                )
            )
    elif null == "independence" and spec.explanatory is None:
        raise ValueError(
            helpful_error(
                "Please `specify()` an explanatory and a response variable when testing a null "
                'hypothesis of `"independence"`.',
                'For example specify(df, formula="score ~ gender").',
                'For one variable, use null="point" with mu=, p=, or med=.',
            )
        )


@dataclass(frozen=True)
class Hypothesis:
    spec: Specification
    null: str
    mu: float | None = None
    med: float | None = None
    p: float | dict | None = None
    sigma: float | None = None

    def generate(
        self,
        reps: int,
        type: str | None = None,
        *,
        variables: str | None = None,
        seed: int | None = None,
    ) -> GeneratedReplicates:
        if type is None:
            # R's hypothesize() sets the type: a draw for a point null on p, a
            # bootstrap for one on mu, med, or sigma, else a permutation.
            if self.null == "point":
                type = "draw" if self.p is not None else "bootstrap"
            else:
                type = "permute"
        return _generate(
            self.spec, hypothesis=self, reps=reps, type=type, variables=variables, seed=seed
        )

    def calculate(
        self,
        stat,
        *,
        order: tuple[object, object] | None = None,
    ) -> ObservedStatistic:
        """Observed statistic that needs the hypothesized value (e.g. stat='t'/'z')."""
        return self.spec.calculate(stat, order=order, mu=self.mu, p=self.p, sigma=self.sigma)

    def assume(self, distribution: str, df: object | None = None):
        """Set a theoretical null distribution for these variables (see :func:`assume`)."""
        from .theoretical import assume as _assume

        return _assume(self, distribution, df=df)

    def fit(self, family=None, *, weights=None, offset=None, **kwargs) -> FitResult:
        """The observed fit (R allows ``hypothesize() |> fit()``; the null is not used)."""
        return self.spec.fit(family, weights=weights, offset=offset, **kwargs)


@dataclass(frozen=True)
class GeneratedReplicates:
    """Materialized resampling plan; supports both ``calculate()`` and ``fit()``.

    ``plans`` holds one numpy array per replicate:
    - bootstrap: row indices (with replacement) into the data,
    - permute: a permutation of the row positions (used to shuffle a column),
    - draw: a simulated response array under a point null proportion,
    - bayesian bootstrap: row weights from a flat Dirichlet distribution.
    """

    spec: Specification
    type: str
    null: str | None
    plans: list[np.ndarray] = field(repr=False)
    shifted_response: np.ndarray | None = field(default=None, repr=False)
    hyp_mu: float | None = None
    hyp_p: float | dict | None = None
    hyp_sigma: float | None = None
    variables: str | None = None

    # --- single-variable / two-group statistics ---------------------------
    def to_frame(self) -> pl.DataFrame:
        """The resampled data as R's ``generate()`` shows it: ``replicate`` plus
        the specified variables, one block of rows per replicate.

        Bootstrap rows are drawn with replacement; a permutation shuffles the
        response (R's default ``variables``) or the variable named in
        ``variables``; a draw holds the simulated response.
        """
        spec = self.spec
        cols = [spec.response]
        if spec.explanatory is not None and spec.explanatory in spec.data.columns:
            cols.append(spec.explanatory)
        base = spec.data.select(cols)
        if self.shifted_response is not None:
            base = base.with_columns(pl.Series(spec.response, self.shifted_response))
        blocks = []
        for i, plan in enumerate(self.plans, start=1):
            if self.type == "bootstrap":
                block = base[plan.tolist()]
            elif self.type == "bayesian bootstrap":
                block = base.with_columns(pl.Series("weight", plan))
            elif self.type == "permute" and self.null == "paired independence":
                block = base.with_columns(pl.Series(spec.response, spec._response_values * plan))
            elif self.type == "permute":
                shuffled = self.variables or spec.response
                block = base.with_columns(base[shuffled].gather(plan))
            else:  # draw: the plan holds the simulated response
                if isinstance(self.hyp_p, dict):
                    values = list(plan)
                else:
                    other = [lv for lv in _levels(spec.data[spec.response]) if lv != spec.success]
                    fill = other[0] if other else None
                    values = [spec.success if v == spec.success else fill for v in plan]
                block = pl.DataFrame({spec.response: values})
            blocks.append(
                block.with_columns(pl.lit(i, dtype=pl.Int64).alias("replicate")).select(
                    "replicate", *block.columns
                )
            )
        return pl.concat(blocks, how="vertical_relaxed")

    def head(self, n: int = 5) -> pl.DataFrame:
        return self.to_frame().head(n)

    def _repr_html_(self) -> str:
        return self.to_frame()._repr_html_()

    def __len__(self) -> int:
        return self.spec.data.height * len(self.plans)

    def calculate(self, stat, *, order: tuple[object, object] | None = None) -> Distribution:
        spec = self.spec
        _check_stat(spec, stat, self.hyp_sigma)
        order = _check_order(spec, stat, order)
        resp_full = self.shifted_response
        if resp_full is None:
            resp_full = spec._response_values
        expl_full = spec._explanatory_values
        paired = self.null == "paired independence"
        # Bootstrap-t needs each replicate's standard error from the SAME rows as
        # its statistic: drawing the two separately loses the dependence that the
        # method corrects for (it shows only on skewed data).
        keep_se = self.type == "bootstrap" and isinstance(stat, str) and stat in _SE_STATS

        values = []
        ses = []
        for plan in self.plans:
            if self.type == "bayesian bootstrap":
                values.append(
                    _stats.compute_weighted_statistic(
                        resp_full, expl_full, plan, stat, success=spec.success, order=order
                    )
                )
                continue
            if self.type == "bootstrap":
                resp = resp_full[plan]
                expl = None if expl_full is None else expl_full[plan]
            elif self.type == "permute" and paired:
                resp = resp_full * plan  # randomly flip the sign of each difference
                expl = None
            elif self.type == "permute":
                # R permutes the response unless `variables` names the
                # explanatory, as to_frame() and fit() do.
                if self.variables is None or self.variables == spec.response:
                    resp = resp_full[plan]
                    expl = expl_full
                else:
                    resp = resp_full
                    expl = None if expl_full is None else expl_full[plan]
            else:  # draw
                resp = plan  # the simulated response array
                expl = None
            values.append(
                _stats.compute_statistic(
                    resp,
                    expl,
                    stat,
                    success=spec.success,
                    order=order,
                    mu=self.hyp_mu,
                    p=self.hyp_p,
                    sigma=self.hyp_sigma,
                )
            )
            if keep_se:
                ses.append(_se_of(resp, expl, stat, spec.success, order))
        df = pl.DataFrame(
            {
                "replicate": np.arange(1, len(values) + 1, dtype=np.int64),
                "stat": np.asarray(values, dtype=float),
            }
        )
        label = stat if isinstance(stat, str) else "stat"
        from .theoretical import theory_of

        theory = theory_of(spec.data, spec.response, spec.explanatory)
        return Distribution(
            data=df,
            stat=label,
            null=self.null,
            type=self.type,
            theory=theory,
            replicate_se=np.asarray(ses, dtype=float) if keep_se else None,
        )

    # --- multiple regression ---------------------------------------------
    def fit(
        self,
        family=None,
        *,
        weights=None,
        offset=None,
        permutation: str = "response",
        **kwargs,
    ) -> FitResult:
        """Fit the model on each replicate, returning per-term estimates (long form).

        Each fit is made as :meth:`Specification.fit` makes it (linear, or
        logistic for a two-level response, unless ``family`` says otherwise),
        with R's term names and order. ``weights`` and ``offset`` move with
        their rows when the rows are resampled.

        ``permutation`` applies to ``type="permute"`` only:

        - ``"response"`` (the default, as in R infer) shuffles the response, or
          the variable named in ``generate(variables=...)``.
        - ``"freedman-lane"`` (not in R infer) tests each term with the other
          terms held in the model: it fits the model without that term, shuffles
          that model's residuals, adds them back to its fitted values, and fits
          the full model again (Freedman and Lane, 1983). Linear models only.
          The intercept rows use the response permutation.
        """
        if permutation not in ("response", "freedman-lane"):
            raise ValueError("permutation must be 'response' or 'freedman-lane'.")
        spec = self.spec
        if permutation == "freedman-lane":
            return _freedman_lane(self, family, weights, offset, kwargs)
        base = _attach_fit_columns(spec, spec.data, weights, offset)
        frames = []
        for i, plan in enumerate(self.plans, start=1):
            if self.type == "bootstrap":
                rep_data = base[plan.tolist()]
            elif self.type == "permute":
                # Shuffle the response (R's default `variables`) to break the association.
                shuffled = self.variables or spec.response
                rep_data = base.with_columns(base[shuffled].gather(plan))
            else:
                raise ValueError("fit() supports type='bootstrap' or 'permute'")
            frames.append(
                _fit_model(spec, rep_data, family=family, fit_kwargs=kwargs).with_columns(
                    pl.lit(i, dtype=pl.Int64).alias("replicate")
                )
            )
        df = pl.concat(frames).select("replicate", "term", "estimate")
        return FitResult(data=df, null=self.null, type=self.type)


def _freedman_lane(gen: GeneratedReplicates, family, weights, offset, kwargs) -> FitResult:
    """The Freedman–Lane permutation distribution of each coefficient.

    For each term T of the linear model ``y ~ X``: fit the reduced model
    without T's columns, keep its fitted values ``f`` and residuals ``r``, and
    for each permutation ``p`` (the same plans that ``generate()`` drew) fit the
    full model to ``f + r[p]``. Only T's coefficients are kept from that fit.
    The intercept, which has no reduced model to test against, uses ``y[p]``,
    the response permutation. The full-model fits share one pseudo-inverse.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    from ..modeling import _clean_term, _r_column_order

    spec = gen.spec
    if gen.type != "permute" or gen.null == "paired independence":
        raise ValueError(
            "permutation='freedman-lane' needs hypothesize(null='independence') and "
            "generate(type='permute')."
        )
    if gen.variables not in (None, spec.response):
        raise ValueError(
            "permutation='freedman-lane' shuffles residuals, not a column; "
            "leave out generate(variables=...)."
        )
    fam = _resolve_family(family)
    gaussian = fam is None or (
        isinstance(fam, sm.families.Gaussian) and isinstance(fam.link, sm.families.links.Identity)
    )
    if not spec.data[spec.response].dtype.is_numeric() or not gaussian:
        raise ValueError(
            "permutation='freedman-lane' works for linear models only: a numeric "
            "response and the default (gaussian) family."
        )
    if weights is not None or offset is not None or kwargs:
        raise ValueError(
            "permutation='freedman-lane' does not take weights, offset, or other fitting arguments."
        )

    model = smf.ols(spec._full_formula(), data=spec.data.to_pandas()).fit()
    X = np.asarray(model.model.exog, dtype=float)
    y = np.asarray(model.model.endog, dtype=float)
    if X.shape[0] != spec.data.height:
        raise ValueError(
            "permutation='freedman-lane' needs complete rows; drop the rows with "
            "missing values before specify()."
        )
    perms = np.column_stack(gen.plans)  # n x reps: row positions of each replicate
    pinv_x = np.linalg.pinv(X)
    estimates = np.empty((len(gen.plans), X.shape[1]))
    all_cols = np.arange(X.shape[1])
    from ..modeling import design_info

    for name, sl in design_info(model).term_name_slices.items():
        if name == "Intercept":
            y_star = y[perms]
        else:
            keep = np.setdiff1d(all_cols, all_cols[sl])
            if keep.size:
                x_red = X[:, keep]
                fitted = x_red @ np.linalg.lstsq(x_red, y, rcond=None)[0]
            else:  # no intercept and one term: the reduced model predicts 0
                fitted = np.zeros_like(y)
            resid = y - fitted
            y_star = fitted[:, None] + resid[perms]
        estimates[:, sl] = (pinv_x[sl] @ y_star).T

    terms = [_clean_term(t, delim="") for t in model.params.index]
    order = _r_column_order(model)
    if order is not None:
        terms = [terms[i] for i in order]
        estimates = estimates[:, order]
    reps, p = estimates.shape
    df = pl.DataFrame(
        {
            "replicate": np.repeat(np.arange(1, reps + 1, dtype=np.int64), p),
            "term": terms * reps,
            "estimate": estimates.ravel(),
        }
    )
    return FitResult(data=df, null=gen.null, type=gen.type)


def _generate(
    spec: Specification,
    *,
    hypothesis: Hypothesis | None,
    reps: int,
    type: str,
    variables: str | None = None,
    seed: int | None,
) -> GeneratedReplicates:
    if type == "simulate":  # infer accepts "simulate" as an alias for "draw"
        type = "draw"
    if type in ("bayesian", "bayesian_bootstrap"):
        type = "bayesian bootstrap"
    if type not in ("bootstrap", "permute", "draw", "bayesian bootstrap"):
        raise ValueError(
            helpful_error(
                "type must be 'bootstrap', 'permute', 'draw', 'simulate', or 'bayesian bootstrap'",
                *did_you_mean(
                    type, ["bootstrap", "permute", "draw", "simulate", "bayesian bootstrap"]
                ),
            )
        )
    if type == "bayesian bootstrap" and hypothesis is not None:
        raise ValueError(
            "type='bayesian bootstrap' gives a posterior, not a null distribution: "
            "use it without hypothesize()"
        )
    if isinstance(reps, bool) or not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError(
            helpful_error(
                f"`reps` must be a whole number, 1 or more, not {reps!r}.",
                "For example generate(reps=1000).",
            )
        )
    if type == "permute" and hypothesis is None:
        warnings.warn(
            'You have given `type = "permute"`, but `type` is expected to be `"bootstrap"`. '
            "This workflow is untested and the results may not mean what you think they mean.\n"
            '  → To test independence, add .hypothesize(null="independence") before .generate().',
            UserWarning,
            stacklevel=3,
        )
    if variables is not None and variables not in (spec.response, spec.explanatory):
        raise ValueError(f"variables={variables!r} must be the response or explanatory variable.")
    rng = _resample.make_rng(seed)
    n = spec.data.height
    null = None if hypothesis is None else hypothesis.null
    hyp_mu = None if hypothesis is None else hypothesis.mu
    hyp_p = None if hypothesis is None else hypothesis.p
    hyp_sigma = None if hypothesis is None else hypothesis.sigma
    hyp_med = None if hypothesis is None else hypothesis.med
    shifted = None
    plans: list[np.ndarray] = []

    if type == "permute" and null == "paired independence":
        # Randomly flip the sign of each paired difference.
        for _ in range(reps):
            plans.append(rng.choice([-1.0, 1.0], size=n))
    elif type == "permute":
        if spec.explanatory is None and spec.formula is None:
            raise ValueError("type='permute' requires an explanatory variable")
        for _ in range(reps):
            plans.append(rng.permutation(n))
    elif type == "bayesian bootstrap":
        # Rubin (1981): each replicate weights the rows with a draw from a flat
        # Dirichlet distribution, in place of resampling them.
        for _ in range(reps):
            plans.append(rng.dirichlet(np.ones(n)))
    elif type == "draw":
        if hypothesis is None or hypothesis.p is None:
            raise ValueError("type='draw' requires hypothesize(null='point', p=...)")
        if isinstance(hypothesis.p, dict):
            # Multi-level draw for chi-square goodness-of-fit: sample each
            # replicate's categories from the hypothesized proportions.
            levels = list(hypothesis.p.keys())
            probs = np.asarray(list(hypothesis.p.values()), dtype=float)
            for _ in range(reps):
                plans.append(rng.choice(levels, size=n, p=probs).astype(object))
        else:
            success = spec.success
            nonsuccess = "\x00not_success"
            p0 = hypothesis.p
            for _ in range(reps):
                draws = rng.random(n) < p0
                # Fill an object array directly: np.where would unify the
                # success level with the string sentinel first (a boolean
                # True becomes "True"), breaking the later == success match.
                plan = np.empty(n, dtype=object)
                plan[draws] = success
                plan[~draws] = nonsuccess
                plans.append(plan)
    else:  # bootstrap
        if hypothesis is not None and hypothesis.null == "point" and hypothesis.mu is not None:
            shifted = _resample.shift_for_point_null(
                spec._response_values, stat="mean", mu=hypothesis.mu, p=None
            )
        elif hypothesis is not None and hypothesis.null == "point" and hyp_med is not None:
            shifted = _resample.shift_for_point_null(
                spec._response_values, stat="median", mu=hyp_med, p=None
            )
        for _ in range(reps):
            plans.append(rng.integers(0, n, size=n))

    return GeneratedReplicates(
        spec=spec,
        type=type,
        null=null,
        plans=plans,
        shifted_response=shifted,
        hyp_mu=hyp_mu,
        hyp_p=hyp_p,
        hyp_sigma=hyp_sigma,
        variables=variables,
    )


@dataclass(frozen=True)
class ObservedStatistic:
    """A single observed statistic. Behaves like a float and prints like infer."""

    value: float
    stat: str
    # The standard error R infer attaches to an observed mean, prop, diff in
    # means, or diff in props; used by theory-based confidence intervals.
    se: float | None = None

    def __float__(self) -> float:
        return float(self.value)

    def to_frame(self) -> pl.DataFrame:
        return pl.DataFrame({"stat": [self.value]})

    def __repr__(self) -> str:
        return f"ObservedStatistic(stat={self.stat!r}, value={self.value:.6g})"


@dataclass(frozen=True)
class Distribution:
    """A simulated distribution of statistics (one row per replicate)."""

    data: pl.DataFrame
    stat: str
    null: str | None = None
    type: str = "bootstrap"
    # The theory-based distribution R infer pairs with the specification, as
    # (name, df, df2); see moderndive.infer.theoretical.theory_of(). Used by
    # visualize(method="theoretical" | "both").
    theory: tuple | None = None
    # Each replicate's standard error, computed from the same resampled rows as
    # its statistic (bootstrap of a mean, prop, diff in means, or diff in props
    # only; else None). Used by type="bootstrap-t" intervals. Not in R infer.
    replicate_se: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def stats(self) -> np.ndarray:
        return self.data["stat"].to_numpy()

    def __len__(self) -> int:
        return self.data.height

    def get_confidence_interval(
        self,
        level: float = 0.95,
        type: str = "percentile",
        *,
        point_estimate: float | None = None,
    ) -> pl.DataFrame:
        from .intervals import get_confidence_interval

        return get_confidence_interval(self, level=level, type=type, point_estimate=point_estimate)

    def get_p_value(self, obs_stat, direction: str | None = None) -> pl.DataFrame:
        from .pvalue import get_p_value

        return get_p_value(self, obs_stat=obs_stat, direction=direction)

    def visualize(self, bins: int = 20, **kwargs):
        from .viz import visualize

        return visualize(self, bins=bins, **kwargs)

    def _posterior_stats(self) -> np.ndarray:
        if self.type != "bayesian bootstrap":
            raise ValueError(
                "prob_above() and prob_below() need a posterior: "
                "generate(type='bayesian bootstrap')"
            )
        return self.stats

    def prob_above(self, value: float) -> float:
        """The posterior probability that the statistic is above ``value``
        (the share of Bayesian bootstrap draws above it). Not in R infer."""
        return float(np.mean(self._posterior_stats() > value))

    def prob_below(self, value: float) -> float:
        """The posterior probability that the statistic is below ``value``."""
        return float(np.mean(self._posterior_stats() < value))

    # infer-parity aliases.
    def get_pvalue(self, obs_stat, direction: str | None = None) -> pl.DataFrame:
        return self.get_p_value(obs_stat, direction)

    def get_ci(self, level: float = 0.95, type: str = "percentile", **kw) -> pl.DataFrame:
        return self.get_confidence_interval(level=level, type=type, **kw)

    def visualise(self, bins: int = 20, **kwargs):
        return self.visualize(bins=bins, **kwargs)


@dataclass(frozen=True)
class FitResult:
    """Regression coefficients: observed (one row per term) or a distribution of
    them across replicates (``replicate``, ``term``, ``estimate``)."""

    data: pl.DataFrame
    null: str | None = None
    type: str = "bootstrap"

    @property
    def is_distribution(self) -> bool:
        return "replicate" in self.data.columns

    # Display niceties so a FitResult shows its table in notebooks/Quarto.
    def head(self, n: int = 5) -> pl.DataFrame:
        return self.data.head(n)

    def _repr_html_(self) -> str:
        return self.data._repr_html_()

    def __repr__(self) -> str:
        return repr(self.data)

    def estimate_for(self, term: str) -> float:
        row = self.data.filter(pl.col("term") == term)
        return float(row["estimate"][0])

    def get_confidence_interval(
        self, level: float = 0.95, type: str | None = None, *, point_estimate=None
    ) -> pl.DataFrame:
        from .intervals import get_fit_confidence_interval

        return get_fit_confidence_interval(
            self, level=level, type=type, point_estimate=point_estimate
        )

    def get_p_value(self, obs_stat: FitResult, direction: str = "two-sided") -> pl.DataFrame:
        from .pvalue import get_fit_p_value

        return get_fit_p_value(self, obs_stat=obs_stat, direction=direction)

    def visualize(
        self, bins: int = 20, *, engine: str = "plotly", shade_pvalue=None, shade_ci=None
    ):
        from .viz import visualize_fit

        return visualize_fit(
            self, bins=bins, engine=engine, shade_pvalue=shade_pvalue, shade_ci=shade_ci
        )


def _drop_missing(data: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    """Drop rows with a missing value (null or NaN) in ``columns``, with R
    infer's warning. Stops when no rows are left."""
    mask = pl.lit(False)
    for c in columns:
        miss = pl.col(c).is_null()
        if data.schema[c].is_float():
            miss = miss | pl.col(c).is_nan()
        mask = mask | miss
    kept = data.filter(~mask)
    dropped = data.height - kept.height
    if dropped == 0:
        return data
    if kept.height == 0:
        raise ValueError(
            helpful_error(
                f"Every row has a missing value in {', '.join(f'`{c}`' for c in columns)}, "
                "so there is nothing to study.",
                "Check that you named the right column(s); count_missing(df) shows the gaps.",
            )
        )
    warnings.warn(f"Removed {dropped} rows containing missing values.", UserWarning, stacklevel=3)
    return kept


def _is_numeric(values: np.ndarray) -> bool:
    return np.issubdtype(values.dtype, np.number)


def _check_success(series: pl.Series, name: str, success) -> None:
    """``success`` must be a value of a categorical response (R infer's check)."""
    if series.dtype.is_numeric():
        return  # 0/1 columns with success=1 keep working
    levels = _levels(series)
    if success in levels:
        return
    shown = ", ".join(repr(lv) for lv in levels[:10]) + (", ..." if len(levels) > 10 else "")
    bullets = [f"The values of `{name}` are {shown}."]
    match = [lv for lv in levels if str(lv).lower() == str(success).lower()]
    if match:
        bullets.insert(0, f"Did you mean success={match[0]!r}? Capital letters count.")
    raise ValueError(helpful_error(f"{success} is not a valid level of {name}.", *bullets))


_NUMERIC_STATS = frozenset(
    {"mean", "median", "sum", "sd", "diff in means", "diff in medians", "ratio of means"}
)


def _check_stat(spec: Specification, stat, sigma=None) -> None:
    """Stop, with R infer's message and a hint, when ``stat`` does not fit the
    response: a statistic of numbers on text, or a proportion with no
    ``success`` (which would otherwise come out as 0)."""
    if not isinstance(stat, str):
        return
    if stat not in _stats.SUPPORTED_STATS:
        import difflib

        names = sorted(_stats.SUPPORTED_STATS)
        close = difflib.get_close_matches(stat, names, n=1, cutoff=0.6)
        bullets = [f'Did you mean stat="{close[0]}"?'] if close else []
        raise ValueError(
            helpful_error(f"Unknown stat {stat!r}. Supported: {', '.join(names)}", *bullets)
        )
    if (
        _stats.needs_explanatory(stat)
        and spec.explanatory is None
        and stat not in ("t", "z", "Chisq")
    ):
        raise ValueError(
            helpful_error(
                f"stat {stat!r} requires an explanatory variable",
                f'Name two variables: specify(df, formula="{spec.response} ~ group"). '
                'For one variable, use stat="mean" or stat="prop".',
            )
        )
    values = spec._response_values
    numeric = _is_numeric(values)
    name = spec.response
    if stat in _NUMERIC_STATS and not numeric and values.dtype != bool:
        raise ValueError(
            helpful_error(
                f"stat={stat!r} needs a numeric response, and `{name}` holds text.",
                'For a share of one value, use stat="prop" and specify(..., success=...).',
                "Or name a numeric column as the response.",
            )
        )
    if stat == "z" and sigma is not None:
        return
    if _stats.needs_success(stat) and spec.success is None:
        if numeric:
            raise ValueError(
                helpful_error(
                    f"A proportion is not well-defined for a numeric response variable ({name}) "
                    "and no `success` value.",
                    'For a proportion, use a categorical response and success=..., or stat="mean" for numbers.',
                )
            )
        levels = _levels(spec.data[name])
        shown = ", ".join(repr(lv) for lv in levels[:10])
        raise ValueError(
            helpful_error(
                f"A level of the response variable `{name}` needs to be specified for the "
                "`success` argument in `specify()`.",
                f"Its values are {shown}: for example specify(..., success={levels[0]!r}).",
            )
        )


def specify(
    data: pl.DataFrame,
    *,
    response: str | None = None,
    explanatory: str | None = None,
    formula: str | None = None,
    success: object | None = None,
) -> Specification:
    """Specify the response (and optional explanatory) variable(s) for inference.

    Two equivalent forms, mirroring R ``infer``:

    - ``specify(df, response="weight")``
    - ``specify(df, formula="popular_or_not ~ track_genre", success="popular")``

    Multi-term formulas (``"y ~ a + b"``) are supported for :meth:`fit`.
    """
    data = check_data_frame(data, "specify")
    if not isinstance(data, pl.DataFrame):
        data = pl.from_pandas(data)
    full_formula = formula
    if formula is not None:
        if not isinstance(formula, str):
            raise TypeError(
                helpful_error(
                    f"`formula` must be a string, not a {type(formula).__name__}.",
                    'Put quotes around it: formula="score ~ gender".',
                )
            )
        if response is not None or explanatory is not None:
            raise ValueError("pass either `formula` or `response`/`explanatory`, not both")
        response, explanatory = _parse_formula(formula)
    if response is None:
        raise ValueError(
            helpful_error(
                "specify() needs a `response` or a `formula`",
                'Name the variable to study: specify(df, response="score"),',
                'or a response and an explanatory variable: specify(df, formula="score ~ gender").',
            )
        )
    for arg, value in (("response", response), ("explanatory", explanatory)):
        if value is not None and not isinstance(value, str):
            raise TypeError(
                helpful_error(
                    f"`{arg}` must be one column name as a string, not a {type(value).__name__}.",
                    f'For example {arg}="score". For two variables, use formula="score ~ gender".',
                )
            )
    check_columns(data, response, summary=f"column {response!r} not found in data")
    # Validate single-column explanatory only (multi-term handled by fit()).
    single = explanatory is not None and "+" not in explanatory and "*" not in explanatory
    if single:
        check_columns(data, explanatory, summary=f"column {explanatory!r} not found in data")
    if data.height == 0:
        raise ValueError(
            helpful_error(
                "specify() got a data frame with no rows, so there is nothing to study.",
                "Check the step that made it, for example a filter that kept no rows.",
            )
        )
    data = _drop_missing(data, [response] + ([explanatory] if single else []))
    if success is not None:
        _check_success(data[response], response, success)
    return Specification(
        data=data,
        response=response,
        explanatory=explanatory,
        success=success,
        formula=full_formula,
    )


def observe(
    data: pl.DataFrame,
    *,
    response: str | None = None,
    explanatory: str | None = None,
    formula: str | None = None,
    success: object | None = None,
    stat: str = "mean",
    order: tuple[object, object] | None = None,
    null: str | None = None,
    mu: float | None = None,
    med: float | None = None,
    p: float | dict | None = None,
    sigma: float | None = None,
) -> ObservedStatistic:
    """Shortcut for ``specify() |> [hypothesize()] |> calculate()``.

    Mirrors R ``infer::observe()`` — compute an observed statistic in one call.
    """
    spec = specify(
        data, response=response, explanatory=explanatory, formula=formula, success=success
    )
    if null is not None:
        return spec.hypothesize(null=null, mu=mu, med=med, p=p, sigma=sigma).calculate(
            stat, order=order
        )
    return spec.calculate(stat, order=order, mu=mu, p=p, sigma=sigma)


def _dataframe_specify(self, *, response=None, explanatory=None, formula=None, success=None):
    """Start an inference pipeline from this DataFrame (see :func:`specify`)."""
    return specify(
        self, response=response, explanatory=explanatory, formula=formula, success=success
    )


def register_dataframe_accessor() -> None:
    """Attach a ``.specify()`` method to polars and pandas DataFrames.

    Lets you write ``df.specify(response="y")`` — mirroring the R
    ``df %>% specify(...)`` flow — instead of ``specify(df, response="y")``.
    Called once on import; skips a frame library that is not installed and never
    overwrites an existing ``specify`` attribute.
    """
    import polars as pl

    if not hasattr(pl.DataFrame, "specify"):
        pl.DataFrame.specify = _dataframe_specify
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is a dependency, always present
        return
    if not hasattr(pd.DataFrame, "specify"):
        pd.DataFrame.specify = _dataframe_specify
