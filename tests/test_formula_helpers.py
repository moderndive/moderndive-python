"""md.ols(), md.logit(), md.glm(): smf's formula functions that also take polars.

A polars frame with a text column stops smf with a TypeError; the helpers convert
to pandas first and must give exactly what smf gives on the pandas copy.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import moderndive as md


@pytest.fixture(scope="module")
def evals():
    return md.load_evals()


def test_polars_text_column_fails_in_smf(evals):
    # The reason for the helpers; if statsmodels changes, revisit the docs.
    with pytest.raises(TypeError):
        smf.ols("score ~ age + gender", data=evals).fit()


@pytest.mark.parametrize("formula", ["score ~ age", "score ~ age + gender", "score ~ age * gender"])
def test_ols_matches_smf_on_pandas(evals, formula):
    got = md.ols(formula, data=evals).fit()
    want = smf.ols(formula, data=evals.to_pandas()).fit()
    assert list(got.params.index) == list(want.params.index)
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got.bse.values, want.bse.values, rtol=0, atol=1e-12)


def test_ols_returns_unfitted_model_and_passes_kwargs(evals):
    model = md.ols("score ~ age", data=evals)
    assert isinstance(model, sm.regression.linear_model.OLS)
    # A keyword goes to smf unchanged: missing="raise" stops on a missing score.
    gap = evals.with_columns(
        score=pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise(pl.col("score"))
    )
    assert md.ols("score ~ age", data=gap, quiet=True).fit().nobs == evals.height - 1
    with pytest.raises(Exception, match="NaN|missing|nan"):
        md.ols("score ~ age", data=gap, missing="raise", quiet=True)


def test_ols_accepts_pandas_unchanged(evals):
    pdf = evals.to_pandas()
    got = md.ols("score ~ gender", data=pdf).fit()
    want = smf.ols("score ~ gender", data=pdf).fit()
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-12)


def test_ols_feeds_regression_table(evals):
    table = md.get_regression_table(md.ols("score ~ age + gender", data=evals).fit())
    assert isinstance(table, pl.DataFrame)
    assert table["term"].to_list() == ["intercept", "age", "gender-male"]


def test_logit_matches_smf(evals):
    data = evals.with_columns(is_male=(pl.col("gender") == "male").cast(pl.Int64))
    got = md.logit("is_male ~ score + ethnicity", data=data).fit(disp=0)
    want = smf.logit("is_male ~ score + ethnicity", data=data.to_pandas()).fit(disp=0)
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-10)


def test_glm_matches_smf_with_family(evals):
    data = evals.with_columns(is_male=(pl.col("gender") == "male").cast(pl.Int64))
    fam = sm.families.Binomial()
    got = md.glm("is_male ~ score + ethnicity", data=data, family=fam).fit()
    want = smf.glm(
        "is_male ~ score + ethnicity", data=data.to_pandas(), family=sm.families.Binomial()
    ).fit()
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-10)


def test_glm_default_family_is_gaussian(evals):
    got = md.glm("score ~ age + gender", data=evals).fit()
    want = smf.ols("score ~ age + gender", data=evals.to_pandas()).fit()
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-10)


@pytest.mark.parametrize("fn", [md.ols, md.logit, md.glm])
def test_formula_must_be_a_string(evals, fn):
    with pytest.raises(TypeError, match="formula string"):
        fn(["score", "age"], data=evals)


# ============================ messages for novices ============================

import datetime as dt  # noqa: E402
import warnings  # noqa: E402

from moderndive._messaging import ModernDiveMessage  # noqa: E402
from moderndive.modeling import _formula_names  # noqa: E402


def _binary(evals):
    return evals.with_columns(is_male=(pl.col("gender") == "male").cast(pl.Int64))


@pytest.mark.parametrize(
    "formula,names",
    [
        ("score ~ age", ["score", "age"]),
        ("np.log10(score) ~ C(rank, Treatment('tenured')) + I(age**2)", ["score", "rank", "age"]),
        ('Q("my score") ~ age + age:gender', ["my score", "age", "gender"]),
        ("score ~ age - 1", ["score", "age"]),
    ],
)
def test_formula_names(formula, names):
    assert _formula_names(formula) == names


@pytest.mark.parametrize(
    "formula,match",
    [
        ("score = age", r"no `~`[\s\S]*not `=`"),
        ("score age", "no `~`"),
        ("score ~ age ~ gender", "more than one `~`"),
    ],
)
def test_formula_tilde_messages(evals, formula, match):
    with pytest.raises(ValueError, match=match):
        md.ols(formula, data=evals)


def test_tilde_message_without_equals_has_one_hint(evals):
    with pytest.raises(ValueError) as info:
        md.ols("score age", data=evals)
    assert "not `=`" not in str(info.value)


@pytest.mark.parametrize(
    "make,match",
    [
        (lambda e: e.lazy(), r"LazyFrame[\s\S]*\.collect\(\)"),
        (lambda e: e["score"], r"not a Series[\s\S]*whole table"),
        (lambda e: [1, 2, 3], r"not a list[\s\S]*polars or pandas"),
    ],
)
def test_data_must_be_a_frame(evals, make, match):
    with pytest.raises(TypeError, match=match):
        md.ols("score ~ age", data=make(evals))


def test_pandas_frame_is_checked_too(evals):
    with pytest.raises(ValueError, match="Did you mean `age`"):
        md.ols("score ~ agee", data=evals.to_pandas())


def test_empty_data(evals):
    with pytest.raises(ValueError, match="no rows"):
        md.ols("score ~ age", data=evals.head(0))


def test_misspelled_column_suggests_and_lists(evals):
    with pytest.raises(ValueError) as info:
        md.ols("score ~ agee + gender", data=evals)
    text = str(info.value)
    assert "`agee` is not a column" in text
    assert "Did you mean `age` for `agee`?" in text
    assert "Columns of the data: ID, prof_ID, score" in text


def test_several_missing_columns_without_a_close_match(evals):
    with pytest.raises(ValueError) as info:
        md.ols("score ~ zzz + qqq", data=evals)
    text = str(info.value)
    assert "`zzz`, `qqq` are not columns" in text
    assert "Did you mean" not in text


def test_column_with_space_gets_q_hint_and_many_columns_are_cut():
    wide = pl.DataFrame({f"c{i}": [1.0, 2.0, 3.0] for i in range(20)}).with_columns(
        pl.col("c0").alias("my score")
    )
    with pytest.raises(ValueError) as info:
        md.ols("my_score ~ c1", data=wide)
    text = str(info.value)
    assert 'Q("my score")' in text
    assert "c14, ...." in text and "c15" not in text
    # And Q() then works.
    assert md.ols('Q("my score") ~ c1', data=wide).fit().nobs == 3


def test_text_outcome_in_ols(evals):
    with pytest.raises(ValueError, match=r"`gender` holds text[\s\S]*md\.logit\(\)"):
        md.ols("gender ~ age", data=evals)


def test_text_outcome_in_logit(evals):
    with pytest.raises(ValueError, match=r'is_female=\(pl\.col\("gender"\) == "female"\)'):
        md.logit("gender ~ age", data=evals)


def test_text_outcome_in_binomial_glm(evals):
    with pytest.raises(ValueError, match="outcome of 0 and 1"):
        md.glm("gender ~ age", data=evals, family=sm.families.Binomial())


def test_logit_outcome_not_zero_one(evals):
    with pytest.raises(ValueError, match=r"values other than 0 and 1 \(2\.3, 2\.4"):
        md.logit("score ~ age", data=evals)


def test_logit_boolean_outcome_is_fine(evals):
    data = evals.with_columns(is_male=pl.col("gender") == "male")
    got = md.logit("is_male ~ score", data=data).fit(disp=0)
    want = md.logit("is_male ~ score", data=_binary(evals)).fit(disp=0)
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-12)


@pytest.mark.parametrize("value", [dt.date(2020, 1, 1), dt.datetime(2020, 1, 1, 12)])
def test_date_explanatory(evals, value):
    with pytest.raises(ValueError, match=r"`d` is a date[\s\S]*dt\.year\(\)"):
        md.ols("score ~ d", data=evals.with_columns(d=pl.lit(value)))


def test_text_column_with_one_value(evals):
    with pytest.raises(ValueError, match=r"only one value \('a'\)"):
        md.ols("score ~ age + g", data=evals.with_columns(g=pl.lit("a")))


def _with_missing_age(evals, k):
    return evals.with_columns(
        age=pl.when(pl.int_range(pl.len()) < k).then(None).otherwise(pl.col("age"))
    )


def test_missing_rows_note(evals):
    with pytest.warns(ModernDiveMessage, match=r"leaves out 3 of 463 rows[\s\S]*age \(3\)"):
        model = md.ols("score ~ age", data=_with_missing_age(evals, 3)).fit()
    assert model.nobs == evals.height - 3


def test_missing_rows_note_quiet(evals):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModernDiveMessage)
        md.ols("score ~ age", data=_with_missing_age(evals, 3), quiet=True)


def test_every_row_missing(evals):
    with pytest.raises(ValueError, match="no row is left"):
        md.ols("score ~ age", data=_with_missing_age(evals, evals.height))


@pytest.mark.parametrize(
    "family,match",
    [
        ("binomial", r"is text[\s\S]*sm\.families\.Binomial\(\)"),
        (sm.families.Binomial, r"Add the brackets"),
        (3, r"not a int"),
    ],
)
def test_glm_family_messages(evals, family, match):
    with pytest.raises(TypeError, match=match):
        md.glm("is_male ~ score", data=_binary(evals), family=family)


def test_statsmodels_error_is_explained(evals):
    with pytest.raises(
        ValueError, match=r"could not set up ols\(\)[\s\S]*Its message:[\s\S]*A formula that works"
    ):
        md.ols("score ~ age +", data=evals)


def test_user_function_in_formula_is_found(evals):
    def centered(x):
        return x - x.mean()

    try:
        got = md.ols("score ~ centered(age)", data=evals).fit()
    except Exception as err:  # report plainly; pytest cannot show the chained error
        pytest.fail(f"the user's function was not found: {str(err).splitlines()[0]}")
    want = smf.ols("score ~ centered(age)", data=evals.to_pandas()).fit()
    np.testing.assert_allclose(got.params.values, want.params.values, rtol=0, atol=1e-12)


def test_explicit_eval_env_is_passed_through(evals):
    from patsy import EvalEnvironment

    env = EvalEnvironment([{"double": lambda x: 2 * x}])
    model = md.ols("score ~ double(age)", data=evals, eval_env=env).fit()
    assert "double(age)" in model.params.index
