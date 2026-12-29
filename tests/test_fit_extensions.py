"""fit(family=, weights=, offset=, **kwargs) and permutation="freedman-lane".

The arguments that R infer passes on to ``glm()`` are checked against R
(``fit_args`` in tests/fixtures/parity/r_parity_reference.json, written by
tools/parity_reference.R). Where the package differs from R on purpose (weights
and offsets move with their rows when rows are resampled; the Freedman–Lane
permutation), the tests check against a fit made another way.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import moderndive as md
from moderndive import specify

R = json.loads(
    (Path(__file__).parent / "fixtures" / "parity" / "r_parity_reference.json").read_text()
)["fit_args"]


@pytest.fixture(scope="module")
def gss():
    return md.load_gss()


def _log_age(gss):
    return np.log(gss["age"].to_numpy())


# ---------------------------------------------------------------- R parity

_LOG = sm.families.links.Log()
_PROBIT = sm.families.links.Probit()

CASES = [
    # key, formula, success, keyword arguments (a callable gets the data)
    ("poisson", "hours ~ age + college", None, {"family": "poisson"}),
    ("quasipoisson", "hompop ~ age + sex", None, {"family": "quasipoisson"}),
    ("gamma", "age ~ hours", None, {"family": "Gamma"}),
    ("gamma_log", "age ~ hours + sex", None, {"family": sm.families.Gamma(link=_LOG)}),
    ("inverse_gaussian", "age ~ hours", None, {"family": "inverse.gaussian"}),
    ("gaussian_explicit", "hours ~ age + college", None, {"family": "gaussian"}),
    ("quasibinomial", "college ~ age", "degree", {"family": "quasibinomial"}),
    ("probit", "college ~ age + hours", "degree", {"family": sm.families.Binomial(link=_PROBIT)}),
    ("weighted_linear", "hours ~ age + college", None, {"weights": "weight"}),
    ("weighted_logistic", "college ~ age + hours", None, {"weights": lambda d: d["weight"]}),
    ("poisson_offset", "hompop ~ sex", None, {"family": "poisson", "offset": _log_age}),
    ("linear_offset", "hours ~ age", None, {"offset": "weight"}),
]


@pytest.mark.filterwarnings("ignore::statsmodels.tools.sm_exceptions.DomainWarning")
@pytest.mark.parametrize(("key", "formula", "success", "kwargs"), CASES, ids=[c[0] for c in CASES])
def test_fit_arguments_match_r(gss, key, formula, success, kwargs):
    kwargs = {k: (v(gss) if callable(v) else v) for k, v in kwargs.items()}
    out = specify(gss, formula=formula, success=success).fit(**kwargs).data
    ref = R[key]
    assert out["term"].to_list() == ref["term"]
    # gamma_log: R reaches the maximum only with a tight epsilon, to about 1e-6.
    rel = 1e-5 if key == "gamma_log" else 1e-6
    np.testing.assert_allclose(out["estimate"].to_numpy(), ref["estimate"], rtol=rel, atol=1e-12)


def test_binomial_family_on_a_numeric_zero_one_response(gss):
    data = gss.with_columns(degree01=(pl.col("college") == "degree").cast(pl.Float64))
    out = specify(data, formula="degree01 ~ age + hours").fit(family="binomial").data
    np.testing.assert_allclose(
        out["estimate"].to_numpy(), R["binomial_numeric"]["estimate"], rtol=1e-6
    )


def test_family_names_ignore_case_and_accept_underscore(gss):
    spec = specify(gss, formula="age ~ hours")
    a = spec.fit(family="inverse_gaussian").data
    b = spec.fit(family="INVERSE.GAUSSIAN").data
    assert a.equals(b)


def test_default_fit_is_unchanged(gss):
    """No arguments: the same OLS fit as before (byte for byte)."""
    out = specify(gss, formula="hours ~ age + college").fit().data
    model = smf.ols("hours ~ age + college", data=gss.to_pandas()).fit()
    # R's order puts the numeric term first: intercept, age, collegedegree.
    np.testing.assert_array_equal(out["estimate"].to_numpy(), model.params.to_numpy()[[0, 2, 1]])


def test_fit_kwargs_reach_statsmodels(gss):
    spec = specify(gss, formula="college ~ age + hours")
    full = spec.fit().data["estimate"].to_numpy()
    one_step = spec.fit(maxiter=1).data["estimate"].to_numpy()
    assert not np.allclose(full, one_step)


def test_hypothesis_fit_passes_arguments(gss):
    spec = specify(gss, formula="hours ~ age + college")
    via_null = spec.hypothesize(null="independence").fit(family="poisson", weights="weight")
    direct = spec.fit(family="poisson", weights="weight")
    assert via_null.data.equals(direct.data)


# ------------------------------------------------- weights and offset in resamples


def test_bootstrap_weights_and_offset_move_with_their_rows(gss):
    spec = specify(gss, formula="hompop ~ age + sex")
    gen = spec.generate(reps=3, type="bootstrap", seed=11)
    offset = _log_age(gss)
    out = gen.fit(family="poisson", weights="weight", offset=offset).data
    pdf = gss.to_pandas()
    for i, plan in enumerate(gen.plans, start=1):
        rows = pdf.iloc[plan]
        ref = smf.glm(
            "hompop ~ age + sex",
            data=rows,
            family=sm.families.Poisson(),
            var_weights=rows["weight"].to_numpy(),
            offset=offset[plan],
        ).fit()
        got = out.filter(pl.col("replicate") == i)["estimate"].to_numpy()
        np.testing.assert_allclose(got, ref.params.to_numpy()[[0, 2, 1]], rtol=1e-10)


def test_permute_keeps_weights_with_the_rows(gss):
    spec = specify(gss, formula="hours ~ age")
    gen = spec.hypothesize(null="independence").generate(reps=2, type="permute", seed=5)
    out = gen.fit(weights="weight").data
    pdf = gss.to_pandas()
    for i, plan in enumerate(gen.plans, start=1):
        d = pdf.copy()
        d["hours"] = pdf["hours"].to_numpy()[plan]
        ref = smf.wls("hours ~ age", data=d, weights=pdf["weight"]).fit()
        got = out.filter(pl.col("replicate") == i)["estimate"].to_numpy()
        np.testing.assert_allclose(got, ref.params.to_numpy(), rtol=1e-10)


def test_weights_column_name_equals_values(gss):
    spec = specify(gss, formula="hours ~ age")
    assert spec.fit(weights="weight").data.equals(spec.fit(weights=gss["weight"]).data)


# ---------------------------------------------------------------- input errors


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"family": "negative_binomial"}, "family must be one of"),
        ({"family": 3}, "family must be one of"),
        ({"weights": "nope"}, "is not a column"),
        ({"weights": "sex"}, "must be a numeric column"),
        ({"weights": [1.0, 2.0]}, "has 2 values"),
        ({"offset": np.full(500, np.nan)}, "missing or infinite"),
        ({"weights": np.full(500, -1.0)}, "must not be negative"),
    ],
)
def test_fit_argument_errors(gss, kwargs, message):
    with pytest.raises(ValueError, match=message):
        specify(gss, formula="hours ~ age").fit(**kwargs)


def test_categorical_response_needs_a_binomial_family(gss):
    with pytest.raises(ValueError, match="needs family='binomial'"):
        specify(gss, formula="college ~ age").fit(family="poisson")


# ------------------------------------------------------------ Freedman–Lane


def _null(data, formula, reps, seed):
    return (
        specify(data, formula=formula)
        .hypothesize(null="independence")
        .generate(reps=reps, type="permute", seed=seed)
    )


def test_freedman_lane_equals_response_permutation_for_one_variable(gss):
    gen = _null(gss, "hours ~ age", 50, 3)
    a = gen.fit().data
    b = gen.fit(permutation="freedman-lane").data
    assert a["term"].to_list() == b["term"].to_list()
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-9, atol=1e-10)


def test_freedman_lane_equals_reduced_model_refits(gss):
    """Each term against a refit with that design column removed (sm.OLS)."""
    formula = "hours ~ age * college + sex"
    gen = _null(gss, formula, 5, 4)
    out = gen.fit(permutation="freedman-lane").data
    full = smf.ols(formula, data=gss.to_pandas()).fit()
    x, y = full.model.exog, full.model.endog
    names = ["intercept", "collegedegree", "sexfemale", "age", "age:collegedegree"]
    assert full.model.exog_names[1:3] == ["college[T.degree]", "sex[T.female]"]
    for i, plan in enumerate(gen.plans, start=1):
        rows = out.filter(pl.col("replicate") == i)
        for j, name in enumerate(names):
            if j == 0:
                y_star = y[plan]
            else:
                reduced = sm.OLS(y, np.delete(x, j, axis=1)).fit()
                y_star = reduced.fittedvalues + reduced.resid[plan]
            expected = sm.OLS(y_star, x).fit().params[j]
            got = rows.filter(pl.col("term") == name)["estimate"][0]
            assert got == pytest.approx(expected, rel=1e-9, abs=1e-10)
    observed = specify(gss, formula=formula).fit().data["term"].to_list()
    assert out.filter(pl.col("replicate") == 1)["term"].to_list() == observed


@pytest.mark.filterwarnings("ignore:Please be cautious in reporting a p-value of 0")
def test_freedman_lane_finds_an_effect_that_response_permutation_hides():
    """x2 has a real effect, and x1 (correlated with x2) a large one."""
    rng = np.random.default_rng(7)
    n = 40
    x1 = rng.normal(size=n)
    x2 = 0.7 * x1 + np.sqrt(0.51) * rng.normal(size=n)
    y = 3 * x1 + 0.8 * x2 + rng.normal(size=n)
    data = pl.DataFrame({"y": y, "x1": x1, "x2": x2})
    obs = specify(data, formula="y ~ x1 + x2").fit()
    gen = _null(data, "y ~ x1 + x2", 999, 1)

    def p_x2(method):
        p = gen.fit(permutation=method).get_p_value(obs, "two-sided")
        return p.filter(pl.col("term") == "x2")["p_value"][0]

    assert p_x2("freedman-lane") < 0.01
    assert p_x2("response") > 0.2


def test_freedman_lane_without_an_intercept():
    data = pl.DataFrame({"y": [1.0, 3, 2, 5, 4, 6], "x": [1.0, 2, 3, 4, 5, 6]})
    gen = _null(data, "y ~ 0 + x", 20, 2)
    a = gen.fit().data
    b = gen.fit(permutation="freedman-lane", family="gaussian").data
    np.testing.assert_allclose(a["estimate"], b["estimate"], rtol=1e-12)


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda g: g.fit(permutation="exchange"), "permutation must be"),
        (lambda g: g.fit(permutation="freedman-lane", family="poisson"), "linear models only"),
        (lambda g: g.fit(permutation="freedman-lane", weights="weight"), "does not take weights"),
        (lambda g: g.fit(permutation="freedman-lane", maxiter=5), "does not take weights"),
    ],
)
def test_freedman_lane_argument_errors(gss, make, message):
    with pytest.raises(ValueError, match=message):
        make(_null(gss, "hours ~ age + college", 2, 1))


def test_freedman_lane_needs_a_permutation_null(gss):
    boot = specify(gss, formula="hours ~ age").generate(reps=2, type="bootstrap", seed=1)
    with pytest.raises(ValueError, match="generate\\(type='permute'\\)"):
        boot.fit(permutation="freedman-lane")


def test_freedman_lane_rejects_shuffled_explanatory(gss):
    gen = (
        specify(gss, formula="hours ~ age")
        .hypothesize(null="independence")
        .generate(reps=2, type="permute", variables="age", seed=1)
    )
    with pytest.raises(ValueError, match="leave out generate"):
        gen.fit(permutation="freedman-lane")


def test_freedman_lane_needs_a_numeric_response(gss):
    with pytest.raises(ValueError, match="linear models only"):
        _null(gss, "college ~ age", 2, 1).fit(permutation="freedman-lane")


def test_freedman_lane_needs_complete_rows():
    data = pl.DataFrame(
        {"y": [1.0, 2, 3, 4, 5, 6], "x": [1.0, None, 3, 4, 5, 7], "z": [2.0, 1, 4, 3, 6, 5]}
    )
    with pytest.raises(ValueError, match="complete rows"):
        _null(data, "y ~ x + z", 3, 1).fit(permutation="freedman-lane")
