"""Novice mistakes across the package: each one stops with a summary and a
``→`` hint (the R infer style), or gives the right answer with a note.

The cases came from an audit that called every public function with the
mistakes a newcomer makes (a typo in a column name, a percentage for a
proportion, a text column where numbers belong, a missing step in a pipeline).
Before the audit, 18 gave a raw polars, numpy, patsy, or plotly error and 23
gave no message at all; several of those returned a wrong number (a
proportion of 0, NaN interval ends).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest

import moderndive as md
from moderndive import get_confidence_interval, get_p_value, specify
from moderndive._messaging import ModernDiveMessage, closest_name


@pytest.fixture(scope="module")
def evals():
    return md.load_evals()


@pytest.fixture(scope="module")
def boot(evals):
    return specify(evals, response="score").generate(reps=50, seed=1).calculate(stat="mean")


@pytest.fixture(scope="module")
def null(evals):
    return (
        specify(evals, response="score")
        .hypothesize(null="point", mu=4)
        .generate(reps=50, seed=1)
        .calculate(stat="mean")
    )


def _hinted(err) -> str:
    text = str(err.value)
    assert "\n  → " in text, f"no hint in: {text}"
    return text


# --- shared helpers -------------------------------------------------------


def test_closest_name_prefers_a_prefix_then_a_close_spelling():
    cols = ["score", "age", "bty_avg", "gender", "income"]
    assert closest_name("bty", cols) == "bty_avg"
    assert closest_name("scor", cols) == "score"
    assert closest_name("gendr", cols) == "gender"
    assert closest_name("nope", cols) is None  # ratio 0.6 with "income": not offered
    assert closest_name("a", cols) is None  # one letter is not a prefix match


# --- specify() ------------------------------------------------------------


def test_specify_column_typo_suggests_the_column(evals):
    with pytest.raises(ValueError, match="column 'scor' not found in data") as err:
        specify(evals, response="scor")
    assert "Did you mean `score` for `scor`?" in _hinted(err)
    with pytest.raises(ValueError, match="column 'gendr' not found") as err:
        specify(evals, formula="score ~ gendr")
    assert "`gender`" in _hinted(err)


def test_specify_wrong_kinds_of_input(evals):
    with pytest.raises(TypeError, match="a polars LazyFrame") as err:
        specify(evals.lazy(), response="score")
    assert ".collect()" in _hinted(err)
    with pytest.raises(TypeError, match="not a Series") as err:
        specify(evals["score"], response="score")
    assert "whole table" in _hinted(err)
    with pytest.raises(TypeError, match="not a list"):
        specify(evals, response=["score"])
    with pytest.raises(TypeError, match="`formula` must be a string"):
        specify(evals, formula=["score ~ age"])
    with pytest.raises(ValueError, match="needs a `response` or a `formula`") as err:
        specify(evals)
    _hinted(err)


def test_specify_formula_with_equals_sign(evals):
    with pytest.raises(ValueError, match="must contain '~'") as err:
        specify(evals, formula="score = gender")
    assert "not `=`" in _hinted(err)
    with pytest.raises(ValueError, match="must contain '~'") as err:
        specify(evals, formula="score gender")
    assert "not `=`" not in _hinted(err)


def test_specify_pandas_gives_the_same_statistic(evals):
    from_pandas = specify(evals.to_pandas(), response="score").calculate(stat="mean")
    assert float(from_pandas) == pytest.approx(float(evals["score"].mean()), abs=1e-12)


def test_specify_empty_data(evals):
    with pytest.raises(ValueError, match="no rows") as err:
        specify(evals.head(0), response="score")
    _hinted(err)


def test_specify_drops_missing_rows_like_r(evals):
    gap = evals.with_columns(
        score=pl.when(pl.int_range(pl.len()) < 3).then(None).otherwise(pl.col("score")),
        bty_avg=pl.when(pl.int_range(pl.len()) == 5).then(float("nan")).otherwise("bty_avg"),
    )
    with pytest.warns(UserWarning, match="^Removed 3 rows containing missing values.$"):
        obs = specify(gap, response="score").calculate(stat="mean")
    # The answer is the mean of the 460 values that are there, not NaN.
    assert float(obs) == pytest.approx(float(gap["score"].drop_nulls().mean()), abs=1e-12)
    with pytest.warns(UserWarning, match="^Removed 4 rows"):  # a NaN counts as missing
        spec = specify(gap, formula="score ~ bty_avg")
    assert spec.data.height == evals.height - 4
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no missing values: no warning
        specify(evals, response="score")


def test_specify_all_missing_is_an_error(evals):
    blank = evals.with_columns(score=pl.lit(None, pl.Float64))
    with pytest.raises(ValueError, match="Every row has a missing value in `score`") as err:
        specify(blank, response="score")
    assert "count_missing" in _hinted(err)


def test_success_must_be_a_level(evals):
    with pytest.raises(ValueError, match="^Male is not a valid level of gender.") as err:
        specify(evals, response="gender", success="Male")
    text = _hinted(err)
    assert "Did you mean success='male'?" in text and "'female'" in text
    with pytest.raises(ValueError, match="^blue is not a valid level") as err:
        specify(evals, response="gender", success="blue")
    assert "Did you mean" not in _hinted(err)
    # A numeric 0/1 response with success=1 still works.
    flags = pl.DataFrame({"y": [0, 1, 1, 1]})
    assert float(specify(flags, response="y", success=1).calculate(stat="prop")) == 0.75


# --- calculate() ----------------------------------------------------------


def test_prop_without_success_is_an_error_not_zero(evals):
    # It used to return 0.
    with pytest.raises(ValueError, match="needs to be specified for the\n?.*`success`") as err:
        specify(evals, response="gender").calculate(stat="prop")
    assert "success='female'" in _hinted(err)
    with pytest.raises(ValueError, match="not well-defined for a numeric response") as err:
        specify(evals, response="score").calculate(stat="prop")
    _hinted(err)
    # The bootstrap path checks too, before it builds 50 wrong replicates.
    with pytest.raises(ValueError, match="`success`"):
        specify(evals, response="gender").generate(reps=50, seed=1).calculate(stat="prop")


def test_prop_with_success_is_the_share(evals):
    obs = specify(evals, response="gender", success="male").calculate(stat="prop")
    assert float(obs) == pytest.approx(float((evals["gender"] == "male").mean()), abs=1e-12)


def test_mean_of_text_is_an_error(evals):
    with pytest.raises(ValueError, match="stat='mean' needs a numeric response") as err:
        specify(evals, response="gender", success="male").calculate(stat="mean")
    assert 'stat="prop"' in _hinted(err)


def test_stat_typo_and_missing_explanatory(evals):
    with pytest.raises(ValueError, match="^Unknown stat 'maen'") as err:
        specify(evals, response="score").calculate(stat="maen")
    assert 'Did you mean stat="mean"?' in _hinted(err)
    with pytest.raises(ValueError, match="stat 'diff in means' requires an explanatory") as err:
        specify(evals, response="score").calculate(stat="diff in means")
    assert "score ~ group" in _hinted(err)


def test_order_mistakes_name_the_levels(evals):
    spec = specify(evals, formula="score ~ gender")
    with pytest.raises(ValueError, match="Male is not a level") as err:
        spec.calculate(stat="diff in means", order=("Male", "female"))
    assert "'female', 'male'" in _hinted(err)
    with pytest.raises(ValueError, match="only two entries") as err:
        spec.calculate(stat="diff in means", order=("male",))
    assert 'order=("female", "male")' in _hinted(err)


def test_z_on_a_mean_with_sigma_needs_no_success(evals):
    obs = (
        specify(evals, response="score")
        .hypothesize(null="point", mu=4, sigma=0.5)
        .calculate(stat="z")
    )
    n = evals.height
    want = (float(evals["score"].mean()) - 4) / (0.5 / np.sqrt(n))
    assert float(obs) == pytest.approx(want, rel=1e-12)


# --- hypothesize() and generate() -----------------------------------------


def test_hypothesize_checks_like_r(evals):
    spec = specify(evals, response="score")
    with pytest.raises(ValueError, match="exactly one of `p`, `mu`, `med`, or `sigma`") as err:
        spec.hypothesize(null="point")
    _hinted(err)
    with pytest.raises(ValueError, match="explanatory and a response variable") as err:
        spec.hypothesize(null="independence")
    _hinted(err)
    with pytest.raises(ValueError, match="requires that `success` be indicated") as err:
        spec.hypothesize(null="point", p=0.5)
    _hinted(err)
    with pytest.raises(ValueError, match="null must be 'point'") as err:
        spec.hypothesize(null="pointt", mu=4)
    _hinted(err)


def test_hypothesize_values_must_be_numbers(evals):
    spec = specify(evals, response="score")
    with pytest.raises(TypeError, match="`mu` must be a number, not a str") as err:
        spec.hypothesize(null="point", mu="4")
    assert "Leave out the quotes" in _hinted(err)
    with pytest.raises(TypeError, match="`sigma` must be a number"):
        spec.hypothesize(null="point", mu=4, sigma=True)
    gender = specify(evals, response="gender", success="male")
    with pytest.raises(TypeError, match="`p` must be a number between 0 and 1"):
        gender.hypothesize(null="point", p="0.5")
    with pytest.raises(ValueError, match="`p` must be between 0 and 1, not 50") as err:
        gender.hypothesize(null="point", p=50)
    assert "p=0.5" in _hinted(err)
    with pytest.raises(ValueError, match="not 1.5") as err:
        gender.hypothesize(null="point", p=1.5)
    assert "For example p=0.5" in _hinted(err)
    # A dict of proportions (goodness of fit) is not checked as one number.
    rank = specify(evals, response="rank")
    rank.hypothesize(null="point", p={"teaching": 0.3, "tenure track": 0.3, "tenured": 0.4})


def test_generate_reps_and_type(evals):
    spec = specify(evals, response="score")
    for reps in (0, -5, 2.5, True, "100"):
        with pytest.raises(ValueError, match="`reps` must be a whole number, 1 or more") as err:
            spec.generate(reps=reps)
        _hinted(err)
    with pytest.raises(ValueError, match="type must be 'bootstrap'") as err:
        spec.generate(reps=5, type="bootstrapp")
    assert "Did you mean 'bootstrap'?" in _hinted(err)


def test_permute_without_hypothesize_warns_like_r(evals):
    spec = specify(evals, formula="score ~ gender")
    with pytest.warns(UserWarning, match='You have given `type = "permute"`') as rec:
        spec.generate(reps=5, type="permute", seed=1)
    assert "hypothesize(null=" in str(rec[0].message)


# --- get_p_value(), get_confidence_interval(), visualize() ----------------


@pytest.mark.parametrize(
    ("thing", "hint"),
    [
        (lambda E: E, "Build one with specify()"),
        (lambda E: specify(E, response="score"), "the output of specify()"),
        (lambda E: specify(E, response="score").hypothesize(null="point", mu=4), "hypothesize()"),
        (lambda E: specify(E, response="score").generate(reps=5, seed=1), "generate()"),
        (lambda E: specify(E, response="score").calculate(stat="mean"), "one observed statistic"),
    ],
)
def test_a_missing_pipeline_step_is_named(evals, thing, hint):
    obj = thing(evals)
    for call in (
        lambda: get_confidence_interval(obj),
        lambda: get_p_value(obj, 4.1, direction="right"),
        lambda: md.visualize(obj),
    ):
        with pytest.raises(TypeError, match="needs a distribution of statistics") as err:
            call()
        assert hint in _hinted(err)


def test_p_value_argument_mistakes(null):
    with pytest.raises(TypeError, match="needs a `direction`") as err:
        get_p_value(null, 4.17)
    _hinted(err)
    with pytest.raises(TypeError, match="needs a `direction`"):
        null.get_p_value(4.17)
    with pytest.raises(TypeError, match="`obs_stat` must be a number") as err:
        get_p_value(null, "4.17", direction="right")
    _hinted(err)
    with pytest.raises(TypeError, match="`obs_stat` must be a number"):
        get_p_value(null, [4.17], direction="right")
    with pytest.raises(ValueError, match="`direction` is not appropriate") as err:
        get_p_value(null, 4.17, direction="rigth")
    assert "Did you mean 'right'?" in _hinted(err)
    # Right answers are unchanged.
    want = float(np.mean(null.stats >= 4.17))
    assert get_p_value(null, 4.17, direction="right")["p_value"][0] == pytest.approx(want)


def test_interval_argument_mistakes(boot):
    with pytest.raises(ValueError, match="between 0 and 1, non-inclusive") as err:
        get_confidence_interval(boot, level=95)
    assert "level=0.95" in _hinted(err)
    with pytest.raises(ValueError, match="type must be 'percentile'") as err:
        get_confidence_interval(boot, type="percentil")
    assert "Did you mean 'percentile'?" in _hinted(err)
    with pytest.raises(ValueError, match="type must be 'percentile'") as err:
        get_confidence_interval(boot, type=3)
    assert "Did you mean" not in str(err.value)  # no guess for a number
    with pytest.raises(ValueError, match="requires `point_estimate`") as err:
        get_confidence_interval(boot, type="se")
    assert "point_estimate=obs" in _hinted(err)


def test_visualize_argument_mistakes(boot):
    for bins in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="`bins` must be a whole number") as err:
            md.visualize(boot, bins=bins)
        _hinted(err)
    with pytest.raises(ValueError, match="engine must be one of") as err:
        md.visualize(boot, engine="plotnin")
    assert "Did you mean 'plotnine'?" in _hinted(err)


# --- t_test(), prop_test(), chisq_test() ----------------------------------


def test_wrapper_column_typos_and_inputs(evals):
    for call in (
        lambda: md.t_test(evals, formula="score ~ gendr", order=("male", "female")),
        lambda: md.prop_test(evals, formula="gender ~ rnak"),
        lambda: md.chisq_test(evals, formula="gender ~ rnak"),
    ):
        with pytest.raises(ValueError, match="is not a column of the data") as err:
            call()
        assert "Did you mean" in _hinted(err)
    with pytest.raises(TypeError, match="LazyFrame"):
        md.t_test(evals.lazy(), response="score", mu=4)
    with pytest.raises(TypeError, match="`formula` must be a string"):
        md.t_test(evals, formula=1)
    with pytest.raises(ValueError, match="needs a `response` or a `formula`") as err:
        md.chisq_test(evals)
    _hinted(err)


def test_t_test_mistakes(evals):
    with pytest.raises(ValueError, match="needs a numeric response, and `gender`") as err:
        md.t_test(evals, formula="gender ~ age")
    assert "prop_test()" in _hinted(err)
    with pytest.raises(TypeError, match="`mu` must be a number") as err:
        md.t_test(evals, response="score", mu="4")
    _hinted(err)
    with pytest.raises(ValueError, match="needs exactly two levels") as err:
        md.t_test(evals, formula="score ~ rank")
    _hinted(err)
    with pytest.raises(ValueError, match="Male is not a level") as err:
        md.t_test(evals, formula="score ~ gender", order=("Male", "Female"))
    assert "capital letters" in _hinted(err)
    with pytest.raises(ValueError, match="only two entries") as err:
        md.t_test(evals, formula="score ~ gender", order=("male",))
    _hinted(err)
    with pytest.raises(ValueError, match="alternative must be") as err:
        md.t_test(evals, response="score", mu=4, alternative="greter")
    _hinted(err)


def test_prop_test_mistakes(evals):
    with pytest.raises(ValueError, match=r"elements of 'p' must be in \(0,1\); got 50") as err:
        md.prop_test(evals, response="gender", success="male", p=50)
    assert "p=0.5" in _hinted(err)
    with pytest.raises(ValueError, match="got 0") as err:
        md.prop_test(evals, response="gender", success="male", p=0)
    assert "For example p=0.5" in _hinted(err)
    with pytest.raises(TypeError, match="`p` must be a number"):
        md.prop_test(evals, response="gender", success="male", p="0.5")
    with pytest.raises(ValueError, match="is not a valid level of gender") as err:
        md.prop_test(evals, response="gender", success="Male")
    assert "'female', 'male'" in _hinted(err)
    for call in (
        lambda: md.prop_test(evals, response="score"),
        lambda: md.chisq_test(evals, formula="score ~ age"),
    ):
        with pytest.raises(ValueError, match="expected to be categorical") as err:
            call()
        assert "t_test()" in _hinted(err)


# --- regression helpers ---------------------------------------------------


def test_regression_getter_mistakes(evals):
    fit = md.ols("score ~ age + gender", data=evals).fit()
    with pytest.raises(ValueError, match="`conf_level` must be between 0 and 1, not 95") as err:
        md.get_regression_table(fit, conf_level=95)  # it used to give NaN interval ends
    assert "conf_level=0.95" in _hinted(err)
    with pytest.raises(ValueError, match="not 0") as err:
        md.get_regression_table(fit, conf_level=0)
    assert "For example conf_level=0.95" in _hinted(err)
    for digits in (-1, 2.5, "3"):
        for getter in (
            md.get_regression_table,
            md.get_regression_points,
            md.get_regression_summaries,
        ):
            with pytest.raises(ValueError, match="`digits` must be a whole number") as err:
                getter(fit, digits=digits)
            _hinted(err)
    with pytest.raises(TypeError, match="got OLS") as err:
        md.get_regression_table(md.ols("score ~ age", data=evals))
    assert "add .fit()" in _hinted(err)


def test_newdata_with_an_unseen_level(evals):
    fit = md.ols("score ~ age + gender", data=evals).fit()
    bad = evals.head(3).with_columns(gender=pl.lit("Male"))
    with pytest.raises(ValueError, match="could not predict for `newdata`") as err:
        md.get_regression_points(fit, newdata=bad)
    text = _hinted(err)
    assert "`gender` has 'Male'" in text and "'female', 'male'" in text


def test_newdata_failure_with_no_unseen_level_shows_statsmodels(monkeypatch, evals):
    fit = md.ols("score ~ age", data=evals).fit()

    def boom(*a, **k):
        raise RuntimeError("something else went wrong")

    monkeypatch.setattr(fit, "predict", boom)
    with pytest.raises(ValueError, match="could not predict") as err:
        md.get_regression_points(fit, newdata=evals.head(3))
    assert "statsmodels said: something else went wrong" in _hinted(err)


# --- summaries ------------------------------------------------------------


def test_correlation_of_text_is_an_error(evals):
    with pytest.raises(ValueError, match="needs two numeric variables, and `gender` holds") as err:
        md.get_correlation(evals, "score ~ gender")
    _hinted(err)
    with pytest.raises(ValueError, match="`gender`, `rank` hold text"):
        md.get_correlation(evals, "score ~ gender + rank", quiet=True)
    # A Boolean works, as R's cor() takes a logical.
    flagged = evals.with_columns(old=pl.col("age") > 50)
    got = md.get_correlation(flagged, "score ~ old")["cor"][0]
    want = np.corrcoef(flagged["score"].to_numpy(), flagged["old"].to_numpy().astype(float))[0, 1]
    assert got == pytest.approx(want, abs=1e-12)


def test_pop_sd_mistakes(evals):
    with pytest.raises(TypeError, match="not a whole data frame") as err:
        md.pop_sd(evals)
    _hinted(err)
    with pytest.raises(TypeError, match="not a whole data frame"):
        md.pop_sd(evals.to_pandas())
    with pytest.raises(TypeError, match="`gender` holds text") as err:
        md.pop_sd(evals["gender"])
    _hinted(err)
    with pytest.raises(TypeError, match="some values are not numbers") as err:
        md.pop_sd(["a", "b"])
    _hinted(err)
    with pytest.warns(ModernDiveMessage, match="got no values"):
        assert np.isnan(md.pop_sd(pl.Series([], dtype=pl.Float64)))
    assert md.pop_sd([2, 4, 4, 4, 5, 5, 7, 9]) == 2.0  # the textbook example


def test_summary_column_mistakes(evals):
    for fn in (md.tidy_summary, md.count_missing):
        with pytest.raises(ValueError, match="`scor` is not a column of the data") as err:
            fn(evals, columns=["scor"])
        assert "Did you mean `score`" in _hinted(err)
        with pytest.raises(TypeError, match="LazyFrame"):
            fn(evals.lazy())
        with pytest.raises(TypeError, match="as a list of column names, not a int"):
            fn(evals, columns=3)
    # One name as a string is one column, not five letters.
    assert md.tidy_summary(evals, columns="score")["column"].to_list() == ["score"]
    assert md.count_missing(evals, columns=("score", "age"))["column"].to_list() == [
        "score",
        "age",
    ]
    with pytest.raises(ValueError, match="`digits` must be a whole number"):
        md.tidy_summary(evals, digits=-2)


# --- plots ----------------------------------------------------------------


def test_plot_helper_mistakes(evals):
    with pytest.raises(ValueError, match="`scor` is not a column") as err:
        md.gg_parallel_slopes(evals, response="scor", explanatory="age", by="gender")
    assert "`score`" in _hinted(err)
    with pytest.raises(ValueError, match="`gendr` is not a column"):
        md.gg_categorical_model(evals, response="score", explanatory="gendr")
    with pytest.raises(ValueError, match="needs numbers in `gender`") as err:
        md.gg_parallel_slopes(evals, response="gender", explanatory="age", by="rank")
    _hinted(err)
    with pytest.raises(TypeError, match="`by` must be one column name"):
        md.gg_parallel_slopes(evals, response="score", explanatory="age", by=["gender"])
    with pytest.raises(TypeError, match="Series"):
        md.gg_categorical_model(evals["score"], response="score", explanatory="gender")
    with pytest.raises(ValueError, match="`agee` is not a column"):
        md.pairplot(evals, columns=["score", "agee"])
    with pytest.raises(ValueError, match="`gendr` is not a column"):
        md.pairplot(evals, columns=["score", "age"], hue="gendr")
    with pytest.raises(TypeError, match="LazyFrame"):
        md.pairplot(evals.lazy())
    md.pairplot(evals.to_pandas(), columns="score")  # pandas and one name both work


def test_numeric_grouping_variable_gets_a_note(evals):
    with pytest.warns(ModernDiveMessage, match="`bty_avg` is numeric with \\d+ values"):
        md.gg_parallel_slopes(evals, response="score", explanatory="age", by="bty_avg")
    small = evals.with_columns(two=(pl.col("age") > 50).cast(pl.Int64))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ModernDiveMessage)  # a 0/1 group is fine
        md.gg_parallel_slopes(small, response="score", explanatory="bty_avg", by="two")


# --- sampling, Bayes, datasets --------------------------------------------


def test_sampling_mistakes(evals):
    with pytest.raises(ValueError, match="`n` must be a number, 0 or more, not -3") as err:
        md.rep_sample_n(evals, size=-3)
    _hinted(err)
    with pytest.raises(ValueError, match="`prop` must be a number"):
        md.rep_slice_sample(evals, prop="half")
    with pytest.raises(ValueError, match="`n` must be a whole number of rows, not 2.5"):
        md.rep_slice_sample(evals, n=2.5)
    with pytest.raises(ValueError, match="`reps` must be a whole number, 1 or more") as err:
        md.rep_sample_n(evals, size=5, reps=0)
    _hinted(err)
    with pytest.raises(ValueError, match="without replacement from 463 rows") as err:
        md.rep_slice_sample(evals, prop=50)
    assert "prop=0.5 for 50%" in _hinted(err)
    with pytest.raises(ValueError, match="size 1000 without replacement") as err:
        md.rep_sample_n(evals, size=1000)
    assert "replace=True" in _hinted(err) and "prop=" not in str(err.value)
    with pytest.raises(ValueError, match="`wieght` is not a column"):
        md.rep_slice_sample(evals, n=5, weight_by="wieght")
    with pytest.raises(TypeError, match="LazyFrame"):
        md.rep_slice_sample(evals.lazy(), n=5)
    # Pandas in, polars out; n=2.0 counts as 2 rows.
    got = md.rep_slice_sample(evals.to_pandas(), n=2.0, reps=3, seed=1)
    assert isinstance(got, pl.DataFrame) and got.height == 6


def test_beta_prior_must_be_two_numbers():
    with pytest.raises(TypeError, match="`prior` must be two numbers") as err:
        md.beta_posterior(3, 5, prior=1)
    _hinted(err)
    with pytest.raises(TypeError, match="`prior` must be two numbers"):
        md.beta_posterior(3, 5, prior=("a", "b"))


def test_dataset_typo_suggests_the_name():
    with pytest.raises(ValueError, match="Unknown dataset 'evalz'") as err:
        md.load_dataset("evalz")
    assert "Did you mean 'evals'?" in _hinted(err)


def test_pandas_frames_still_work_in_the_wrappers(evals):
    pdf = evals.to_pandas()
    assert isinstance(pdf, pd.DataFrame)
    got = md.t_test(pdf, response="score", mu=4)["statistic"][0]
    want = md.t_test(evals, response="score", mu=4)["statistic"][0]
    assert got == pytest.approx(want, abs=1e-12)
