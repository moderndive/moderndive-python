"""The R-parity changes of December 2026, checked value for value against R.

``tools/parity_reference.R`` ran R infer 1.1.0 and R moderndive 0.8.1 on the
bundled datasets (the same values as R's copies) and recorded the results in
``tests/fixtures/parity/r_parity_reference.json``. Simulated distributions use
the fixed statistics in ``tests/fixtures/parity/`` on both sides, because R and
Python draw different random numbers.

Covered: simulation intervals (percentile, se, bias-corrected with ties) and
p-values in every direction spelling; ``assume()`` degrees of freedom and
p-values; theory-based intervals and standard errors; the default ``order``;
``t_test``/``prop_test``/``chisq_test`` columns and values; ``fit()`` term
names, order, logistic models, and its intervals and p-values; regression
tables (term order, ``-`` names, profile-likelihood GLM intervals) and
summaries; ``tidy_summary()``; grouped ``get_correlation()``; and
``geom_parallel_slopes(formula=)``.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import statsmodels.formula.api as smf

import moderndive as md
from moderndive import assume, chisq_test, prop_test, specify, t_test
from moderndive.infer.core import Distribution, FitResult, observe
from moderndive.plots import models as M

FIX = Path(__file__).parent / "fixtures" / "parity"
R = json.loads((FIX / "r_parity_reference.json").read_text())
REL = 1e-9


def _quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _close(actual, expected, rel=REL, abs_=1e-9):
    special = {None: np.nan, "NA": np.nan, "NaN": np.nan, "Inf": np.inf, "-Inf": -np.inf}
    expected = [
        special.get(v, v) if isinstance(v, str) or v is None else v
        for v in np.atleast_1d(np.asarray(expected, dtype=object))
    ]
    np.testing.assert_allclose(
        np.asarray(actual, dtype=float), np.asarray(expected, dtype=float), rtol=rel, atol=abs_
    )


@pytest.fixture(scope="module")
def gss():
    return md.load_gss()


@pytest.fixture(scope="module")
def gss2(gss):
    # R drops the unused levels too (see tools/parity_reference.R).
    return gss


@pytest.fixture(scope="module")
def fixed():
    return Distribution(data=pl.read_csv(FIX / "fixed_stats.csv"), stat="mean")


# ============================ simulation intervals and p-values ===============


@pytest.mark.parametrize("level", [0.9, 0.95])
def test_simulation_intervals_match_r(fixed, level):
    ref = R[f"ci_{level}"]
    pct = fixed.get_confidence_interval(level=level)
    _close([pct["lower_ci"][0], pct["upper_ci"][0]], ref["percentile"])
    se = fixed.get_confidence_interval(level=level, type="se", point_estimate=2.5)
    _close([se["lower_ci"][0], se["upper_ci"][0]], ref["se"])
    for key, pe in (("bias_corrected", 2.5), ("bias_corrected_low", 0.0)):
        bc = fixed.get_confidence_interval(level=level, type="bias-corrected", point_estimate=pe)
        _close([bc["lower_ci"][0], bc["upper_ci"][0]], ref[key])


@pytest.mark.parametrize("key", sorted(R["p_values"]))
def test_simulation_p_values_match_r(fixed, key):
    direction, obs = key.split("|")
    out = _quiet(fixed.get_p_value, float(obs), direction)
    _close(out["p_value"][0], R["p_values"][key])


def test_p_value_zero_warns_like_r(fixed):
    with pytest.warns(UserWarning, match="approximation"):
        out = fixed.get_p_value(100.0, "right")
    assert out["p_value"][0] == 0.0


def test_ci_type_names_and_errors(fixed):
    with pytest.raises(ValueError):
        fixed.get_confidence_interval(level=1.0)
    with pytest.raises(ValueError):
        fixed.get_confidence_interval(type="se")  # R: se needs a point estimate
    with pytest.raises(ValueError):
        fixed.get_confidence_interval(type="normal", point_estimate=2.0)


# ============================ assume() ======================================


def _assume_case(name, gss):
    if name == "F":
        return specify(gss, formula="hours ~ partyid"), "F"
    if name == "Chisq_indep":
        return specify(gss, formula="college ~ partyid"), "Chisq"
    if name == "Chisq_gof":
        return (
            specify(gss, response="partyid").hypothesize(
                null="point", p={"dem": 0.4, "ind": 0.3, "rep": 0.2, "other": 0.1}
            ),
            "Chisq",
        )
    if name == "t_two":
        return specify(gss, formula="hours ~ college"), "t"
    if name == "t_one":
        return specify(gss, response="hours").hypothesize(null="point", mu=40), "t"
    if name == "z_one":
        return (
            specify(gss, response="college", success="degree").hypothesize(null="point", p=0.3),
            "z",
        )
    return specify(gss, formula="college ~ sex", success="degree"), "z"


_OBS = {
    "F": 1.5,
    "Chisq_indep": 3,
    "Chisq_gof": 6,
    "t_two": 1.2,
    "t_one": 2.085,
    "z_one": 2.342,
    "z_two": -0.4,
}


@pytest.mark.parametrize("name", sorted(R["assume"]))
def test_assume_df_and_p_values_match_r(gss, name):
    spec, dist = _assume_case(name, gss)
    theory = _quiet(assume, spec, dist)
    ref = R["assume"][name]
    if ref["df"] is None:
        assert theory.df is None
    else:
        _close(theory.df, ref["df"])
    for direction, p in zip(("right", "left", "two-sided"), ref["p"], strict=True):
        _close(theory.get_p_value(_OBS[name], direction)["p_value"][0], p)


def test_assume_errors_like_r(gss):
    spec = specify(gss, formula="hours ~ college")
    with pytest.raises(ValueError, match="must be one of"):
        assume(spec, "normal")
    with pytest.raises(ValueError):
        assume(spec, "F")  # R: wrong distribution for this specification
    with pytest.raises(ValueError):
        assume(spec, "t", df=[1, 2])  # t takes one df
    standalone = assume("t", df=10)
    assert standalone.df == 10
    assert repr(standalone) == "A T distribution with 10 degrees of freedom."


# ============================ theory-based intervals ===========================


def _theory_pair(gss, name):
    if name == "mean":
        spec = specify(gss, response="hours")
        return spec, spec.calculate(stat="mean"), "t", 0.9
    if name == "diff_in_means":
        spec = specify(gss, formula="hours ~ college")
        pe = spec.calculate(stat="diff in means", order=("degree", "no degree"))
        return spec, pe, "t", 0.95
    if name == "prop":
        spec = specify(gss, response="college", success="degree")
        return spec, spec.calculate(stat="prop"), "z", 0.95
    spec = specify(gss, formula="college ~ sex", success="degree")
    return spec, spec.calculate(stat="diff in props", order=("female", "male")), "z", 0.95


@pytest.mark.parametrize("name", sorted(R["theory_ci"]))
def test_theory_intervals_match_r(gss, name):
    spec, pe, dist, level = _theory_pair(gss, name)
    _close(pe.se, R["theory_se"][name])
    ci = assume(spec, dist).get_confidence_interval(level=level, point_estimate=pe)
    _close([ci["lower_ci"][0], ci["upper_ci"][0]], R["theory_ci"][name])


def test_theory_interval_errors_like_r(gss):
    spec = specify(gss, response="hours")
    theory = assume(spec, "t")
    with pytest.raises(ValueError):
        theory.get_confidence_interval(point_estimate=2.0)  # needs calculate() output
    with pytest.raises(ValueError):
        theory.get_confidence_interval(type="percentile", point_estimate=spec.calculate("mean"))
    with pytest.raises(ValueError):
        theory.get_confidence_interval(point_estimate=spec.calculate("median"))


# ============================ default order ====================================


@pytest.mark.parametrize(
    ("key", "formula", "stat", "success", "data"),
    [
        ("diff_in_means", "hours ~ college", "diff in means", None, "gss"),
        ("diff_in_props", "college ~ sex", "diff in props", "degree", "gss"),
        ("t", "hours ~ college", "t", None, "gss"),
        ("z", "college ~ sex", "z", "degree", "gss"),
        ("promotions", "decision ~ gender", "diff in props", "promoted", "promotions"),
    ],
)
def test_default_order_warns_and_matches_r(gss, key, formula, stat, success, data):
    df = gss if data == "gss" else md.load_promotions()
    with pytest.warns(UserWarning, match="order"):
        out = observe(df, formula=formula, stat=stat, success=success)
    _close(float(out), R["default_order"][key])


def test_order_given_for_a_stat_without_order_warns(gss):
    with pytest.warns(UserWarning, match="ignored"):
        specify(gss, response="hours").calculate(stat="mean", order=("a", "b"))


# ============================ test wrappers ====================================


def _frame_matches(out: pl.DataFrame, ref: dict):
    assert out.columns == list(ref), (out.columns, list(ref))
    for col, values in ref.items():
        if col == "alternative":
            assert out[col].to_list() == [values]
        else:
            _close(out[col].to_list(), values)


@pytest.mark.parametrize("alt", ["two-sided", "less", "greater"])
def test_t_test_matches_r(gss, alt):
    one = t_test(gss, response="hours", mu=40, alternative=alt, conf_level=0.9)
    _frame_matches(one, R["wrappers"][f"t_one_{alt}"])
    two = t_test(
        gss, formula="hours ~ college", order=("degree", "no degree"), alternative=alt, mu=1
    )
    _frame_matches(two, R["wrappers"][f"t_two_{alt}"])


@pytest.mark.parametrize("alt", ["two-sided", "less", "greater"])
def test_prop_test_matches_r(gss, alt):
    one = _quiet(prop_test, gss, response="college", success="degree", alternative=alt)
    _frame_matches(one, R["wrappers"][f"prop_one_{alt}"])
    two = prop_test(
        gss, formula="college ~ sex", order=("female", "male"), success="degree", alternative=alt
    )
    _frame_matches(two, R["wrappers"][f"prop_two_{alt}"])


def test_wrapper_variants_match_r(gss):
    w = R["wrappers"]
    _frame_matches(
        t_test(gss, formula="hours ~ college", order=("degree", "no degree"), conf_int=False),
        w["t_two_noci"],
    )
    _frame_matches(prop_test(gss, response="college", success="degree", p=0.4), w["prop_one_p"])
    _frame_matches(
        prop_test(gss, response="college", success="degree", p=0.4, z=True), w["prop_one_z"]
    )
    two = {"formula": "college ~ sex", "order": ("female", "male"), "success": "degree"}
    _frame_matches(prop_test(gss, **two, z=True), w["prop_two_z"])
    _frame_matches(prop_test(gss, **two, correct=False), w["prop_two_nocorrect"])
    _frame_matches(_quiet(prop_test, gss, response="college"), w["prop_default_success"])
    _frame_matches(
        _quiet(prop_test, gss, formula="college ~ partyid", success="degree"), w["prop_k_groups"]
    )
    _frame_matches(chisq_test(gss, formula="college ~ sex"), w["chisq_2x2"])
    _frame_matches(
        chisq_test(gss, formula="college ~ sex", correct=False), w["chisq_2x2_nocorrect"]
    )
    _frame_matches(_quiet(chisq_test, gss, formula="college ~ partyid"), w["chisq_rxc"])
    _frame_matches(
        chisq_test(gss, response="partyid", p={"dem": 0.4, "ind": 0.3, "rep": 0.2, "other": 0.1}),
        w["chisq_gof"],
    )


# ============================ fit() ==============================================


@pytest.mark.parametrize(
    ("key", "formula", "success"),
    [
        ("linear", "hours ~ age + college", None),
        ("numeric_first", "hours ~ college + age", None),
        ("interaction", "hours ~ age * college", None),
        ("logistic_success", "college ~ age + hours", "degree"),
        ("logistic_default", "college ~ age + hours", None),
    ],
)
def test_fit_matches_r(gss, key, formula, success):
    out = specify(gss, formula=formula, success=success).fit().data
    ref = R["fit"][key]
    assert out["term"].to_list() == ref["term"]
    _close(out["estimate"].to_list(), ref["estimate"], rel=1e-6, abs_=1e-9)


@pytest.fixture(scope="module")
def fixed_fit():
    return FitResult(data=pl.read_csv(FIX / "fixed_fit.csv"))


@pytest.fixture(scope="module")
def obs_fit(gss):
    return specify(gss, formula="hours ~ age + college").fit()


@pytest.mark.parametrize(
    ("key", "type_"), [("percentile", None), ("se", "se"), ("bias_corrected", "bias-corrected")]
)
def test_fit_intervals_match_r(fixed_fit, obs_fit, key, type_):
    out = fixed_fit.get_confidence_interval(level=0.9, type=type_, point_estimate=obs_fit)
    ref = R["fit_intervals"][key]
    assert out["term"].to_list() == ref["term"]
    _close(out["lower_ci"].to_list(), ref["lower_ci"])
    _close(out["upper_ci"].to_list(), ref["upper_ci"])


@pytest.mark.parametrize("direction", ["both", "right", "left"])
def test_fit_p_values_match_r(fixed_fit, obs_fit, direction):
    out = _quiet(fixed_fit.get_p_value, obs_fit, direction)
    ref = R["fit_p_values"][direction]
    assert out["term"].to_list() == ref["term"]
    _close(out["p_value"].to_list(), ref["p_value"])


def test_fit_p_value_needs_matching_terms(fixed_fit, gss):
    other = specify(gss, formula="hours ~ age").fit()
    with pytest.raises(ValueError):
        fixed_fit.get_p_value(other, "both")


# ============================ regression tables and summaries ====================


def _table(key):
    pdf = {
        "MA_schools": md.load_MA_schools,
        "evals": md.load_evals,
        "house_prices": md.load_house_prices,
        "un": md.load_un_member_states_2024,
        "gss": md.load_gss,
    }
    cases = {
        "numeric_then_factor": ("ols", "average_sat_math ~ perc_disadvan + size", "MA_schools"),
        "interaction": ("ols", "score ~ bty_avg * gender", "evals"),
        "factor_condition": ("ols", "price ~ condition", "house_prices"),
        "income_group": ("ols", "life_expectancy_2022 ~ income_group_2024", "un"),
    }
    kind, formula, data = cases[key]
    return smf.ols(formula, data=pdf[data]().to_pandas()).fit()


@pytest.mark.parametrize(
    "key", ["numeric_then_factor", "interaction", "factor_condition", "income_group"]
)
def test_regression_table_terms_and_values_match_r(key):
    out = md.get_regression_table(_table(key))
    ref = R["regression"][key]
    assert out["term"].to_list() == ref["term"]
    for col in ("estimate", "std_error", "statistic", "p_value", "lower_ci", "upper_ci"):
        _close(out[col].to_list(), ref[col], rel=0, abs_=1e-9)


@pytest.mark.parametrize(
    ("key", "formula", "family", "kwargs"),
    [
        ("logistic", "college ~ age + hours", "binomial", {}),
        ("logistic_exp", "college ~ age + hours", "binomial", {"exponentiate": True}),
        ("logistic_level90", "college ~ age + sex", "binomial", {"conf_level": 0.9}),
        ("gaussian_glm", "hours ~ age", "gaussian", {}),
        ("poisson_glm", "hompop ~ age", "poisson", {}),
    ],
)
def test_glm_profile_intervals_match_r(gss, key, formula, family, kwargs):
    import statsmodels.api as sm

    pdf = gss.to_pandas()
    if family == "binomial":
        pdf["college"] = (pdf["college"] == "degree").astype(int)
    fam = {"binomial": sm.families.Binomial(), "gaussian": sm.families.Gaussian()}.get(
        family, sm.families.Poisson()
    )
    model = smf.glm(formula, data=pdf, family=fam).fit()
    out = md.get_regression_table(model, digits=6, **kwargs)
    ref = R["regression"][key]
    assert out["term"].to_list() == ref["term"]
    for col in ("estimate", "p_value", "lower_ci", "upper_ci"):
        _close(out[col].to_list(), ref[col], rel=0, abs_=1.5e-6)
    # R's glm() stops its fitting loop one step before statsmodels does and takes
    # the standard errors from that step, so for the Poisson model they differ in
    # the sixth significant digit (R with glm.control(epsilon = 1e-14) gives the
    # statsmodels values). The 3-digit default table is identical.
    rel = 5e-5 if family == "poisson" else 0
    for col in ("std_error", "statistic"):
        _close(out[col].to_list(), ref[col], rel=rel, abs_=1.5e-6)
    plain = md.get_regression_table(model, **kwargs)
    for col in ("std_error", "statistic", "lower_ci", "upper_ci"):
        _close(plain[col].to_list(), np.round(ref[col], 3), rel=0, abs_=1e-12)


def test_regression_summaries_match_r(gss):
    pdf = gss.to_pandas()
    lm = md.get_regression_summaries(smf.ols("hours ~ age", data=pdf).fit())
    ref = R["summaries"]["lm"]
    assert lm.columns == list(ref)
    _close([lm[c][0] for c in ref], list(ref.values()), rel=1e-9, abs_=1e-9)
    import statsmodels.api as sm

    pdf["college"] = (pdf["college"] == "degree").astype(int)
    glm = smf.glm("college ~ age + hours", data=pdf, family=sm.families.Binomial()).fit()
    out = md.get_regression_summaries(glm)
    ref = R["summaries"]["glm"]
    assert out.columns == list(ref)
    _close([out[c][0] for c in ref], list(ref.values()), rel=1e-9, abs_=1e-9)


# ============================ tidy_summary ===================================


@pytest.mark.parametrize("key", ["gss", "some"])
def test_tidy_summary_matches_r(gss, key):
    out = (
        md.tidy_summary(gss)
        if key == "gss"
        else md.tidy_summary(gss, columns=["college", "hours", "sex"])
    )
    ref = R["tidy_summary"][key]
    assert out.columns == list(ref)
    for col in ("column", "group", "type"):
        assert ["NA" if v is None else v for v in out[col].to_list()] == ref[col]
    for col in ("n", "min", "Q1", "mean", "median", "Q3", "max", "sd"):
        _close(out[col].to_list(), ref[col], rel=1e-12, abs_=1e-12)


# ============================ grouped get_correlation =========================


def test_grouped_correlation_matches_r(gss):
    two = md.get_correlation(gss.group_by("college", "sex"), "hours ~ age")
    ref = R["correlation"]["two_keys"]
    assert two.columns == list(ref)
    assert two["college"].cast(pl.String).to_list() == ref["college"]
    assert two["sex"].cast(pl.String).to_list() == ref["sex"]
    _close(two["cor"].to_list(), ref["cor"])

    long = md.get_correlation(gss.group_by("college"), "hours ~ age + year", quiet=True)
    ref = R["correlation"]["long"]
    assert long.columns == list(ref)
    assert long["predictor"].to_list() == ref["predictor"]
    _close(long["cor"].to_list(), ref["cor"])

    for data in (gss.group_by("college"), gss.to_pandas().groupby("college", observed=True)):
        wide = md.get_correlation(data, "hours ~ age + year", wide=True, quiet=True)
        ref = R["correlation"]["wide"]
        assert wide.columns == list(ref)
        assert wide["college"].cast(pl.String).to_list() == ref["college"]
        _close(wide["age"].to_list(), ref["age"])
        _close(wide["year"].to_list(), ref["year"])


# ============================ geom_parallel_slopes(formula=) ===================


@pytest.mark.parametrize(("key", "formula"), [("curve", "y ~ x + I(x**2)"), ("straight", "y ~ x")])
def test_parallel_slopes_formula_matches_r(key, formula):
    evals = md.load_evals()
    pdf, levels = M._prepare(evals, ["score", "age", "gender"], "gender")
    bands = M._parallel_slopes_bands(pdf, "score", "age", "gender", levels, formula=formula)
    ref = R["parallel_slopes"][key]
    _close(bands["age"].to_numpy(), ref["x"])
    _close(bands["score"].to_numpy(), ref["y"], rel=1e-9, abs_=1e-9)
    _close(bands["md_ymin"].to_numpy(), ref["ymin"], rel=1e-9, abs_=1e-9)
    _close(bands["md_ymax"].to_numpy(), ref["ymax"], rel=1e-9, abs_=1e-9)


def test_versions_recorded():
    assert R["versions"]["infer"] == "1.1.0"
    assert R["versions"]["moderndive"].startswith("0.8")
