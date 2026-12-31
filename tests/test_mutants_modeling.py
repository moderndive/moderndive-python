"""Rules pinned after the mutation run on modeling, correlation, and sampling.

Each test names the rule it pins. The R values come from R 4.6.1 (``confint()``,
``spline()``, ``approx()``) on the small inline datasets below.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import moderndive as md
from moderndive._messaging import ModernDiveMessage
from moderndive.modeling import _approx, _fmm_spline

# Eight rows: a Gamma outcome, Poisson counts with an exposure and weights.
SMALL = pd.DataFrame(
    {
        "x": [1, 2, 3, 4, 5, 6, 7, 8],
        "yg": [2.1, 3.9, 3.2, 7.5, 5.1, 9.8, 6.0, 14.2],
        "cnt": [2, 3, 6, 7, 8, 9, 10, 12],
        "expo": [10, 12, 20, 18, 25, 22, 30, 28],
        "w": [1, 3, 2, 1, 4, 2, 1, 3],
        "yb": [0, 0, 0, 1, 0, 1, 1, 1],
    }
)


def _ci(model, **kwargs) -> list[float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = md.get_regression_table(model, digits=10, **kwargs)
    return table["lower_ci"].to_list() + table["upper_ci"].to_list()


# ============================ profile-likelihood intervals ============================


def test_gamma_profile_interval_steps_use_r_f_quantile():
    # Estimated dispersion: R steps zmax / 5 with zmax = sqrt(qf(1 - alpha, 1, n - p)).
    model = smf.glm("yg ~ x", SMALL, family=sm.families.Gamma(sm.families.links.Log())).fit()
    r_95 = [0.259556377119127, 0.12504208153914, 1.25472380136645, 0.323175965904438]
    r_80 = [0.420489286437997, 0.159272884784296, 1.07049752638994, 0.288652637558158]
    assert _ci(model) == pytest.approx(r_95, abs=5e-8)
    assert _ci(model, conf_level=0.8) == pytest.approx(r_80, abs=5e-8)


def test_profile_interval_keeps_the_model_offset():
    # R's profile.glm adds model.offset() to every refit.
    model = smf.glm(
        "cnt ~ x", SMALL, family=sm.families.Poisson(), offset=np.log(SMALL["expo"])
    ).fit()
    r = [-2.22906190256704, -0.0520205830349272, -0.74714341446971, 0.19987531175737]
    assert _ci(model) == pytest.approx(r, abs=5e-8)


def test_profile_interval_keeps_the_prior_weights():
    # R's profile.glm refits with the model weights, with and without other terms.
    pois = sm.families.Poisson()
    model = smf.glm("cnt ~ x", SMALL, family=pois, freq_weights=SMALL["w"]).fit()
    r = [0.473961566241838, 0.113441389248727, 1.47141460280265, 0.279236155673855]
    assert _ci(model) == pytest.approx(r, abs=5e-8)
    only = smf.glm("cnt ~ 1", SMALL, family=pois, freq_weights=SMALL["w"]).fit()
    assert _ci(only) == pytest.approx([1.82322280153297, 2.17273342052372], abs=5e-8)


def test_profile_interval_of_a_flat_profile_matches_r():
    # A near-separated logistic fit: R takes at most 9 steps a side.
    model = smf.glm("yb ~ x", SMALL, family=sm.families.Binomial()).fit()
    r = [-19.3065753353022, 0.188230487436401, -0.554102786294563, 4.18768188288355]
    assert _ci(model) == pytest.approx(r, abs=5e-8)


# ============================ R's spline() and approx() ==============================


def test_fmm_spline_matches_r_spline():
    # R spline(x, y, n) method "fmm": the end conditions reproduce a cubic
    # through four points exactly; two points give a straight line.
    _, four = _fmm_spline(np.array([0.0, 1, 3, 4]), np.array([0.0, 1, 27, 64]), 9)
    assert four == pytest.approx(np.linspace(0, 4, 9) ** 3, abs=1e-12)
    _, two = _fmm_spline(np.array([0.0, 2.0]), np.array([1.0, 5.0]), 3)
    assert two == pytest.approx([1.0, 3.0, 5.0], abs=1e-12)
    x6 = np.array([0, 1, 2.5, 3, 4, 6.0])
    y6 = np.array([1, -2, 0.5, 4, 3, 7.0])
    r6 = [1, -1.02771402238315, -2.33023094140882, -2.3389935483871, -0.145526267281106, 4]
    r6 += [4.42818591178407, 2.15239499670836, 0.230767610269914, 1.06492165898617, 7]
    assert _fmm_spline(x6, y6, 11)[1] == pytest.approx(r6, abs=1e-12)


def test_approx_keeps_the_end_points_and_averages_ties():
    # R: approx(c(0, 1, 1, 2), c(0, 2, 4, 3), xout = c(0, 1, 2, -0.5, 2.5)).
    out = _approx(
        np.array([0, 1, 1, 2.0]), np.array([0, 2, 4, 3.0]), np.array([0, 1, 2, -0.5, 2.5])
    )
    assert out[:3] == pytest.approx([0.0, 3.0, 3.0])
    assert np.isnan(out[3]) and np.isnan(out[4])


# ============================ regression points and models ===========================


@pytest.fixture(scope="module")
def ols():
    data = pd.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [1, 3, 2, 5, 4], "who": list("abcde")})
    return smf.ols("y~x", data).fit()  # no spaces around ~ on purpose


def test_regression_points_default_rounds_to_3_digits(ols):
    # R moderndive's digits = 3; an integer outcome keeps its integer column.
    out = md.get_regression_points(ols)
    assert out["y"].dtype == pl.Int64
    assert out["y_hat"].to_list() == [1.4, 2.2, 3.0, 3.8, 4.6]
    data = pd.DataFrame({"x": [0.0, 1, 2], "y": [0.0, 1.0, 1.0]})
    third = md.get_regression_points(smf.ols("y ~ x", data).fit())
    assert third["y_hat"].to_list() == [0.167, 0.667, 1.167]


def test_regression_points_reads_a_formula_without_spaces(ols):
    out = md.get_regression_points(ols)
    assert out.columns == ["ID", "y", "x", "y_hat", "residual"]
    new = md.get_regression_points(ols, newdata=pl.DataFrame({"x": [6.0, 7.0]}))
    assert new.columns == ["ID", "x", "y_hat"]


def test_newdata_ids_count_from_one_or_come_from_the_id_column(ols):
    newdata = pl.DataFrame({"name": ["p", "q", "r"], "x": [6.0, 7.0, 8.0]})
    plain = md.get_regression_points(ols, newdata=newdata)
    assert plain["ID"].to_list() == [1, 2, 3] and plain["ID"].dtype == pl.Int64
    named = md.get_regression_points(ols, newdata=newdata, ID="name")
    assert named["name"].to_list() == ["p", "q", "r"]
    assert named["y_hat"].to_list() == [5.4, 6.2, 7.0]


def test_object_with_params_but_no_model_is_refused():
    class ParamsOnly:
        params = [1.0]

    msg = (
        "Expected a fitted statsmodels model, got ParamsOnly.\n"
        '  → Fit one first, e.g. smf.ols("y ~ x", data).fit() or smf.glm(...).fit().'
    )
    with pytest.raises(TypeError) as err:
        md.get_regression_table(ParamsOnly())
    assert str(err.value) == msg


def test_id_and_newdata_errors_give_full_hints(ols):
    with pytest.raises(ValueError) as err:
        md.get_regression_points(ols, ID="nope")
    assert str(err.value) == (
        "ID column 'nope' is not in the model's data.\n  → Available columns: x, y, who."
    )
    arr = sm.OLS(np.array([1.0, 2, 4]), sm.add_constant(np.array([1.0, 2, 3]))).fit()
    with pytest.raises(TypeError) as err:
        md.get_regression_points(arr, ID="who")
    assert str(err.value).endswith(
        '\n  → Refit with smf.ols("y ~ x", data).fit(), or pass newdata=.'
    )
    with pytest.raises(ValueError) as err:
        md.get_regression_points(ols, newdata=pl.DataFrame({"z": [1.0]}))
    assert str(err.value) == ("newdata is missing predictor column(s): x.\n  → newdata has: z.")
    with pytest.raises(ValueError) as err:
        md.get_regression_points(ols, newdata=pl.DataFrame({"x": [1.0]}), ID="who")
    assert str(err.value) == "ID column 'who' is not in newdata.\n  → newdata has: x."


# ============================ tidy_summary and count_missing ==========================


def test_summary_tables_keep_their_schema_when_columns_are_empty():
    # R gives typed columns: group is character even when every row is numeric.
    numeric = md.tidy_summary(pl.DataFrame({"z": [1.0, 2.0, 4.0]}))
    assert numeric.schema["group"] == pl.Utf8
    assert numeric.schema["n"] == pl.Int64
    dates = md.tidy_summary(pl.DataFrame({"d": [pl.date(2020, 1, 1)]}).select(pl.col("d")))
    assert dates.height == 0 and dates.columns[0] == "column" and len(dates.columns) == 11
    none = md.count_missing(pl.DataFrame())
    assert dict(none.schema) == {"column": pl.Utf8, "n_missing": pl.Int64}


# ============================ get_correlation =========================================


@pytest.fixture(scope="module")
def cor_df():
    return pl.DataFrame(
        {
            "y": [1.0, 2.0, 4.0, 3.0, 6.0, 5.0],
            "x": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0],
            "z": [2.0, 1.0, 4.0, 3.0, 6.0, 5.0],
            "g": ["a", "a", "a", "b", "b", "b"],
            "h": ["u", "v", "u", "v", "u", "v"],
        }
    )


def _message(fn, *args, **kwargs) -> str:
    with pytest.raises(ValueError) as err:
        fn(*args, **kwargs)
    return str(err.value)


def test_correlation_argument_errors_give_full_hints(cor_df):
    assert _message(md.get_correlation, cor_df, "y ~ x", method="nope") == (
        "method must be one of ('pearson', 'spearman', 'kendall'), got 'nope'.\n"
        "  → Use 'pearson' (linear), 'spearman' (rank), or 'kendall'."
    )
    # a formula plus only one of x=/y= is still both
    assert _message(md.get_correlation, cor_df, "y ~ x", x="x") == (
        "Pass either a formula or x=/y=, not both.\n"
        "  → Use a formula ('y ~ x') for one or more predictors, or x=/y= for one."
    )
    # x= without y= (or y= without x=) is not enough
    for kwargs in ({"x": "x"}, {"y": "y"}):
        assert _message(md.get_correlation, cor_df, **kwargs) == (
            "Provide a formula ('y ~ x') or both x= and y=.\n"
            "  → For several predictors use a formula: 'y ~ x1 + x2'."
        )
    assert _message(md.get_correlation, cor_df, "y ~ w") == (
        "Column(s) not found in the data: w.\n  → Columns of the data: y, x, z, g, h."
    )
    assert _message(md.get_correlation, cor_df, "y x") == (
        "formula must look like 'y ~ x' (or 'y ~ x1 + x2'), got 'y x'.\n"
        "  → Put the outcome on the left of ~ and one or more predictors on the right."
    )
    assert _message(md.get_correlation, cor_df, "y ~ ") == (
        "formula must name an outcome and at least one predictor, got 'y ~ '.\n"
        "  → Example: 'mpg ~ wt' or 'mpg ~ wt + hp'."
    )


def test_correlation_formula_splits_at_the_first_tilde(cor_df):
    # Everything after the first ~ is the right-hand side.
    assert "not found in the data: x ~ z." in _message(md.get_correlation, cor_df, "y ~ x ~ z")


def test_correlation_note_only_for_several_predictors(cor_df):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        md.get_correlation(cor_df, "y ~ x")
    with pytest.warns(ModernDiveMessage) as rec:
        md.get_correlation(cor_df, "y ~ x + z")
    assert str(rec[0].message) == (
        "Computing correlations of `y` against 2 predictors.\n"
        "  → For a full pairwise matrix (incl. predictor–predictor correlations), "
        "use `df.to_pandas().corr()`.\n"
        "  → Pass quiet=True to silence this message."
    )


def test_correlation_by_several_pandas_groups(cor_df):
    pdf = pd.DataFrame(
        {
            "g": ["a"] * 6 + ["b"] * 6,
            "h": (["u"] * 3 + ["v"] * 3) * 2,
            "x": [1.0, 2.0, 3.0] * 4,
            "y": [1.0, 3.0, 2.0, 2.0, 4.0, 7.0, 5.0, 1.0, 0.0, 1.0, 1.5, 3.0],
        }
    )
    out = md.get_correlation(pdf.groupby(["g", "h"]), "y ~ x")
    assert out.columns == ["g", "h", "cor"] and out.height == 4
    assert not out["cor"].is_nan().any()
    with pytest.raises(TypeError) as err:
        md.get_correlation(cor_df.group_by(pl.col("g")), "y ~ x")
    assert str(err.value) == (
        "get_correlation() needs grouping by column names.\n"
        '  → Use df.group_by("col") or df.group_by("col1", "col2").'
    )


# ============================ rep_slice_sample / rep_sample_n =========================


@pytest.fixture(scope="module")
def bowl():
    return pl.DataFrame({"ball": list(range(10))})


def test_rep_sampling_defaults_one_rep_without_replacement(bowl):
    # R: reps = 1, replace = FALSE; replicate is an integer column.
    for out in (md.rep_slice_sample(bowl, n=10, seed=1), md.rep_sample_n(bowl, 10, seed=1)):
        assert out["replicate"].unique().to_list() == [1]
        assert out["replicate"].dtype == pl.Int64
        assert sorted(out["ball"].to_list()) == list(range(10))


def test_rep_sampling_weights_need_not_sum_to_one(bowl):
    weights = [0.0] * 9 + [5.0]
    out = md.rep_slice_sample(bowl, n=3, replace=True, weight_by=weights, seed=2)
    assert out["ball"].to_list() == [9, 9, 9]
    out = md.rep_sample_n(bowl, size=2, replace=True, prob=[3] + [0] * 9, seed=2)
    assert out["ball"].to_list() == [0, 0]


def test_rep_sampling_size_errors_give_full_hints(bowl):
    assert _message(md.rep_slice_sample, bowl) == (
        "Specify exactly one of n= (a count) or prop= (a fraction).\n"
        "  → e.g. rep_slice_sample(df, n=50) or rep_slice_sample(df, prop=0.5)."
    )
    assert _message(md.rep_sample_n, bowl) == (
        "Give the sample size once, as size= (R's name) or n=.\n"
        "  → e.g. rep_sample_n(df, size=50, reps=33)."
    )


# ============================ known gaps against R (bugs) =============================


def test_gamma_inverse_link_profile_interval_matches_r():
    # R: confint(glm(yg ~ x, family = Gamma())). statsmodels refits at the far
    # steps land where 1 / eta < 0, so the profile jumps (z = 23 at 6 steps up).
    model = smf.glm("yg ~ x", SMALL, family=sm.families.Gamma()).fit()
    r = [0.228564401638639, -0.053061272354869, 0.479796941923161, -0.0159980382124462]
    assert _ci(model) == pytest.approx(r, abs=5e-8)


def test_tidy_summary_of_one_row_gives_missing_sd():
    # R moderndive 0.8.1: tidy_summary(data.frame(z = 1)) has sd NA.
    out = md.tidy_summary(pl.DataFrame({"z": [1.0]}))
    assert out["sd"].to_list() == [None] and out["mean"].to_list() == [1.0]


def test_tidy_summary_of_an_all_missing_column_is_an_error():
    # R stops as well (quantile() refuses missing values).
    data = pl.DataFrame(
        {"z": [None, None], "w": [1.0, 2.0]}, schema={"z": pl.Float64, "w": pl.Float64}
    )
    with pytest.raises(ValueError, match="^Column `z` has only missing values"):
        md.tidy_summary(data)
