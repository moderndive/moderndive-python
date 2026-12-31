"""Edge cases and error paths of the December 2026 R-parity changes.

Values that R decides (spline and approx interpolation, an intercept-only GLM
interval, tidy_summary() with missing values, logical and date columns) come
from ``tests/fixtures/parity/r_edge_reference.json``, written by
``tools/parity_reference.R``'s companion script ``tools/edge_reference.R``.
The rest check that each error and warning fires with R's wording and that
returned frames keep their shape in corner cases (no rows, one level, ties).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import moderndive as md
from moderndive import assume, chisq_test, prop_test, specify, t_test
from moderndive._messaging import ModernDiveMessage
from moderndive.infer import core
from moderndive.infer.core import Distribution
from moderndive.infer.intervals import get_confidence_interval
from moderndive.infer.pvalue import get_p_value
from moderndive.modeling import _approx, _fmm_spline

R = json.loads((Path(__file__).parent / "fixtures/parity/r_edge_reference.json").read_text())


def _r(values):
    return np.array([np.nan if v in (None, "NA") else v for v in values], dtype=float)


@pytest.fixture(scope="module")
def gss():
    return md.load_gss()


# ============================ R's spline() and approx() =======================


@pytest.mark.parametrize(
    ("key", "x", "y"),
    [
        ("spline2", [1.0, 2.0], [3.0, 5.0]),
        ("spline3", [0.0, 1.0, 3.0], [1.0, -1.0, 4.0]),
        (
            "spline7",
            [-2, -1.1, 0, 0.4, 1, 2.5, 3],
            list(
                np.sin(np.array([-2, -1.1, 0, 0.4, 1, 2.5, 3]))
                + np.array([-2, -1.1, 0, 0.4, 1, 2.5, 3]) ** 2 / 7
            ),
        ),
    ],
)
def test_fmm_spline_matches_r(key, x, y):
    ref = R[key]
    sx, sy = _fmm_spline(np.asarray(x, float), np.asarray(y, float), len(ref["x"]))
    np.testing.assert_allclose(sx, ref["x"], rtol=1e-12)
    np.testing.assert_allclose(sy, ref["y"], rtol=1e-12, atol=1e-12)


def test_approx_ties_and_range_match_r():
    out = _approx(
        np.array([0, 1, 1, 2.0]), np.array([0, 2, 4, 6.0]), np.array([-1, 0.5, 1, 1.5, 3])
    )
    np.testing.assert_allclose(out, _r(R["approx"]), equal_nan=True)


def test_intercept_only_glm_interval_matches_r():
    df = pd.DataFrame({"y": [1, 0, 0, 1, 1, 1, 0, 1, 1, 1]})
    model = smf.glm("y ~ 1", data=df, family=sm.families.Binomial()).fit()
    out = md.get_regression_table(model, digits=7)
    np.testing.assert_allclose(
        [out["lower_ci"][0], out["upper_ci"][0]], R["glm_intercept"], atol=1e-7
    )


# ============================ tidy_summary =====================================


def _edge_frame() -> pl.DataFrame:
    from datetime import date

    return pl.DataFrame(
        {
            "a": [1.0, None, 3.0, 10.0],
            "b": [True, False, None, True],
            "d": [date(2026, 1, d) for d in range(1, 5)],
            "e": ["x", None, "x", "w"],
            "f": pl.Series(["lo", "hi", "hi", None], dtype=pl.Enum(["lo", "hi", "mid"])),
        }
    )


@pytest.mark.parametrize("key", ["tidy", "tidy_cols"])
def test_tidy_summary_edge_columns_match_r(key):
    df = _edge_frame()
    out = md.tidy_summary(df) if key == "tidy" else md.tidy_summary(df, columns=["f", "e"])
    ref = R[key]
    assert out["column"].to_list() == ref["column"]
    assert ["NA" if v is None else v for v in out["group"].to_list()] == ref["group"]
    assert out["type"].to_list() == ref["type"]
    assert out["n"].to_list() == ref["n"]
    for col in ("min", "Q1", "mean", "median", "Q3", "max", "sd"):
        np.testing.assert_allclose(
            out[col].cast(pl.Float64).to_numpy(), _r(ref[col]), rtol=1e-12, equal_nan=True
        )


def test_tidy_summary_digits_and_no_rows():
    df = pl.DataFrame({"a": [1.0, 2.0, 4.0]})
    assert md.tidy_summary(df, digits=1)["mean"][0] == 2.3
    with pytest.raises(ValueError, match="at least one row"):
        md.tidy_summary(df.clear())
    # pandas input works the same way
    assert md.tidy_summary(df.to_pandas())["n"][0] == 3


# ============================ order checks ====================================


def test_order_errors_like_r(gss):
    spec = specify(gss, formula="hours ~ partyid")  # four levels
    with pytest.raises(ValueError, match="two levels"):
        spec.calculate(stat="diff in means")
    two = specify(gss, formula="hours ~ college")
    with pytest.raises(ValueError, match="only two entries"):
        two.calculate(stat="diff in means", order=("degree", "no degree", "x"))
    with pytest.raises(ValueError, match="is not a level"):
        two.calculate(stat="diff in means", order=("degree", "phd"))


def test_levels_use_category_order_then_sorted():
    enum = pl.Series(["b", "a", "c"], dtype=pl.Enum(["c", "b", "a", "z"]))
    assert core._levels(enum) == ["c", "b", "a"]  # unused "z" dropped
    assert core._levels(["b", None, "a"]) == ["a", "b"]  # plain list, sorted, no null


# ============================ generate() as a table ===========================


def test_to_frame_bootstrap_permute_draw_paired(gss):
    boot = specify(gss, response="hours").generate(reps=3, type="bootstrap", seed=1)
    frame = boot.to_frame()
    assert frame.columns == ["replicate", "hours"]
    assert frame.height == 3 * gss.height == len(boot)
    assert frame["replicate"].unique().sort().to_list() == [1, 2, 3]
    assert set(frame["hours"].to_list()) <= set(gss["hours"].to_list())
    assert boot.head(2).height == 2 and "<table" in boot._repr_html_()

    perm = (
        specify(gss, formula="hours ~ college")
        .hypothesize(null="independence")
        .generate(reps=2, type="permute", seed=1)
        .to_frame()
    )
    assert perm.columns == ["replicate", "hours", "college"]
    # a permutation keeps each replicate's values; the Enum dtype survives
    one = perm.filter(pl.col("replicate") == 1)
    assert sorted(one["hours"].to_list()) == sorted(gss["hours"].to_list())
    assert perm.schema["college"] == gss.schema["college"]

    draw = (
        specify(gss, response="college", success="degree")
        .hypothesize(null="point", p=0.3)
        .generate(reps=2, type="draw", seed=1)
        .to_frame()
    )
    assert set(draw["college"].to_list()) <= {"degree", "no degree"}

    diffs = pl.DataFrame({"d": [1.0, -2.0, 3.0, 0.5]})
    paired = (
        specify(diffs, response="d")
        .hypothesize(null="paired independence")
        .generate(reps=2, type="permute", seed=1)
        .to_frame()
    )
    assert np.allclose(np.abs(paired["d"].to_numpy()), np.tile([1.0, 2.0, 3.0, 0.5], 2))


def test_to_frame_mean_shift_and_multinomial_draw(gss):
    shifted = (
        specify(gss, response="hours")
        .hypothesize(null="point", mu=40)
        .generate(reps=1, type="bootstrap", seed=2)
        .to_frame()
    )
    # R shifts the response so its mean is the null value before resampling
    shift = 40 - gss["hours"].mean()
    assert set(np.round(shifted["hours"].to_numpy() - shift, 8)) <= set(
        np.round(gss["hours"].to_numpy(), 8)
    )
    p = {"dem": 0.4, "ind": 0.3, "rep": 0.2, "other": 0.1}
    draw = (
        specify(gss, response="partyid")
        .hypothesize(null="point", p=p)
        .generate(reps=1, type="draw", seed=1)
        .to_frame()
    )
    assert set(draw["partyid"].to_list()) <= set(p)


def test_zero_replicates_is_an_error(gss):
    # R infer: `reps` must be 'single number not less than 1'.
    for reps in (0, -5, 10.5, True):
        with pytest.raises(ValueError, match="`reps` must be a whole number, 1 or more"):
            specify(gss, response="hours").generate(reps=reps, type="bootstrap", seed=1)


def test_hypothesis_assume_and_fit(gss):
    hyp = specify(gss, response="hours").hypothesize(null="point", mu=40)
    assert hyp.assume("t").df == gss.height - 1
    fit = specify(gss, formula="hours ~ age").hypothesize(null="independence").fit()
    assert fit.data["term"].to_list() == ["intercept", "age"]


def test_response_only_fit_matches_r(gss):
    # R: specify(gss, response = hours) |> fit() gives the intercept, the mean 41.382
    out = specify(gss, response="hours").fit().data
    assert out["term"].to_list() == ["intercept"]
    assert out["estimate"][0] == pytest.approx(41.382)


def test_fit_rejects_many_level_response(gss):
    with pytest.raises(ValueError, match="categorical response"):
        specify(gss, formula="partyid ~ age").fit()


# ============================ intervals and p-values ============================


def test_missing_statistics_warn_and_error():
    dist = Distribution(data=pl.DataFrame({"stat": [1.0, np.nan, 2.0, 3.0]}), stat="mean")
    with pytest.warns(UserWarning, match="1 estimates were missing"):
        ci = dist.get_confidence_interval(level=0.5)
    assert ci["lower_ci"][0] == pytest.approx(1.5)
    with pytest.raises(ValueError, match="1 calculated statistic was `NaN`"):
        dist.get_p_value(2.0, "right")
    two = Distribution(data=pl.DataFrame({"stat": [np.nan, np.nan, 2.0]}), stat="mean")
    with pytest.raises(ValueError, match="2 calculated statistics were"):
        two.get_p_value(2.0, "right")
    none = Distribution(data=pl.DataFrame({"stat": [np.nan, np.nan]}), stat="mean")
    with pytest.raises(ValueError, match="All calculated statistics"):
        none.get_p_value(2.0, "right")


def test_module_functions_dispatch_to_theory_and_fit(gss):
    spec = specify(gss, response="hours")
    theory = assume(spec, "t")
    pe = spec.calculate(stat="mean")
    via_fn = get_confidence_interval(theory, point_estimate=pe)
    assert via_fn.equals(theory.get_confidence_interval(point_estimate=pe))
    assert get_p_value(theory, 2.0, "right").equals(theory.get_p_value(2.0, "right"))
    fit = specify(gss, formula="hours ~ age").generate(reps=20, type="bootstrap", seed=1).fit()
    obs = specify(gss, formula="hours ~ age").fit()
    assert get_confidence_interval(fit, point_estimate=obs).equals(
        fit.get_confidence_interval(point_estimate=obs)
    )


def test_bad_direction_is_an_error():
    dist = Distribution(data=pl.DataFrame({"stat": [1.0, 2.0]}), stat="mean")
    with pytest.raises(ValueError):
        dist.get_p_value(1.0, "sideways")


# ============================ assume() and theory objects =======================


def test_theory_repr_aliases_and_arg_errors(gss):
    assert repr(assume("z")) == "A Z distribution."
    assert "3 and 40 degrees of freedom" in repr(assume("F", df=(3, 40)))
    t = assume("t", df=5)
    assert t.get_pvalue(1.0, "right").equals(t.get_p_value(1.0, "right"))
    with pytest.raises(TypeError):
        assume()
    with pytest.raises(TypeError):
        assume(specify(gss, response="hours"))  # no distribution
    with pytest.raises(TypeError, match="numeric value"):
        assume("t", df="ten")
    with pytest.raises(ValueError, match="requires 2 degrees"):
        assume("F", df=3)
    with pytest.raises(ValueError, match="not well-defined"):
        assume(specify(gss, response="hours"), "z")
    with pytest.raises(ValueError, match="not well-defined"):
        assume(specify(gss, formula="hours ~ college"), "Chisq")


def test_theory_ci_argument_errors(gss):
    spec = specify(gss, response="hours")
    t = assume(spec, "t")
    pe = spec.calculate(stat="mean")
    with pytest.raises(ValueError, match="between 0 and 1"):
        t.get_confidence_interval(level=1.2, point_estimate=pe)
    with pytest.raises(ValueError, match='type = "se"'):
        t.get_ci(type="percentile", point_estimate=pe)
    with pytest.raises(ValueError, match="only allowable statistics"):
        t.get_confidence_interval(point_estimate=spec.calculate(stat="median"))
    assert t.visualise() is not None
    prop_spec = specify(gss, response="college", success="degree")
    with pytest.raises(ValueError, match="not implemented"):
        t.get_confidence_interval(point_estimate=prop_spec.calculate(stat="prop"))


def test_assume_unexpected_df_informs_like_r(gss):
    spec = specify(gss, formula="hours ~ college")
    with pytest.warns(ModernDiveMessage, match="does not match"):
        assume(spec, "t", df=3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # n - 2 is one of R's accepted values
        assume(spec, "t", df=gss.height - 2)


def test_assume_accepts_pandas_data(gss):
    spec = specify(gss.to_pandas(), response="hours")
    assert assume(spec, "t").df == gss.height - 1


# ============================ test wrappers ======================================


def test_wrapper_argument_errors(gss):
    with pytest.raises(ValueError, match="alternative"):
        t_test(gss, response="hours", mu=40, alternative="sideways")
    with pytest.raises(ValueError, match="expected to be categorical"):
        prop_test(gss, response="hours", success=40)
    with pytest.raises(ValueError, match="expected to be categorical"):
        chisq_test(gss, formula="college ~ age")
    with pytest.raises(ValueError, match="more than 2 levels"):
        prop_test(gss, response="partyid")
    with pytest.raises(ValueError, match="not a valid level"):
        prop_test(gss, response="college", success="phd")
    with pytest.raises(ValueError, match="two levels"):
        t_test(gss, formula="hours ~ partyid")


def test_one_value_t_test_is_an_error_like_r():
    # R: t.test() stops with "not enough 'x' observations"
    with pytest.raises(ValueError, match="not enough 'x' observations"):
        t_test(pl.DataFrame({"y": [3.0]}), response="y", mu=1)


def test_prop_test_k_groups_ignores_order_with_warning(gss):
    with pytest.warns(UserWarning, match="will be ignored"):
        out = prop_test(gss, formula="college ~ partyid", success="degree", order=("dem", "rep"))
    assert out.columns == ["statistic", "chisq_df", "p_value"]


def test_prop_test_one_level_response_is_an_error_like_r():
    # R: stats::prop.test() stops with "table 'x' should have 2 entries".
    df = pl.DataFrame({"r": ["yes"] * 20})
    with pytest.raises(ValueError, match="only one level"):
        prop_test(df, response="r", success="yes")


@pytest.mark.parametrize(
    ("x", "n", "alt", "expected"),
    [
        (20, 20, "two-sided", (0.799546654986513, 1.0)),
        (20, 20, "greater", (0.840246145708392, 1.0)),
        # x = n/2: R's correction is min(0.5, |x - n/2|) = 0
        (5, 10, "two-sided", (0.236593090512564, 0.763406909487436)),
    ],
)
def test_wilson_interval_matches_r(x, n, alt, expected):
    # R: prop.test(x, n, alternative = alt)$conf.int
    from moderndive.infer.wrappers import _wilson_cc

    assert _wilson_cc(x, n, 0.95, True, alt) == pytest.approx(expected, abs=1e-12)


def test_small_expected_counts_warn_like_r():
    df = pl.DataFrame({"r": ["yes"] * 2 + ["no"] * 8})
    with pytest.warns(UserWarning, match="approximation may be incorrect"):
        prop_test(df, response="r", success="yes", p=0.2)


# ============================ grouped correlation ================================


def test_grouped_correlation_edge_cases(gss):
    with pytest.raises(TypeError, match="column names"):
        md.get_correlation(gss.group_by(pl.col("college")), "hours ~ age")
    with pytest.raises(ValueError, match="not found"):
        md.get_correlation(gss.group_by("nope"), "hours ~ age")
    # a null group is its own group, listed last, as in R
    df = pl.DataFrame(
        {
            "g": ["a", "a", "a", None, None, None],
            "x": [1.0, 2, 3, 1, 2, 3],
            "y": [1.0, 2, 4, 3, 2, 1],
        }
    )
    out = md.get_correlation(df.group_by("g"), "y ~ x")
    assert out["g"].to_list() == ["a", None]
    assert out["cor"][1] == pytest.approx(-1.0)
    # string groups sort alphabetically, as R's factor() would
    s = pl.DataFrame(
        {"g": ["b", "b", "b", "a", "a", "a"], "x": [1.0, 2, 3] * 2, "y": [1.0, 2, 3] * 2}
    )
    assert md.get_correlation(s.group_by("g"), "y ~ x")["g"].to_list() == ["a", "b"]


# ============================ parallel slopes ====================================


def test_parallel_slopes_r_names_and_errors():
    evals = md.load_evals()
    fig = md.gg_parallel_slopes(evals, y="score", num_x="age", cat_x="gender")
    same = md.gg_parallel_slopes(evals, "score", "age", "gender")
    assert [t.y.tolist() for t in fig.data] == [t.y.tolist() for t in same.data]
    with pytest.raises(TypeError, match="not both"):
        md.gg_parallel_slopes(evals, "score", "age", "gender", y="score")
    with pytest.raises(TypeError, match="Missing the by"):
        md.gg_parallel_slopes(evals, "score", "age")
    with pytest.raises(ValueError, match="y ~ x"):
        md.geom_parallel_slopes(evals, "score", "age", "gender", formula="x + y")
    layers = md.geom_parallel_slopes(evals, "score", "age", "gender", formula="y ~ x + I(x**2)")
    assert len(layers) == 2


# ============================ rep_sample_n and View ==============================


def test_rep_sample_n_size_and_n(gss):
    a = md.rep_sample_n(gss, size=5, reps=2, seed=3)
    b = md.rep_sample_n(gss, n=5, reps=2, seed=3)
    assert a.equals(b) and a.height == 10
    with pytest.raises(ValueError, match="once"):
        md.rep_sample_n(gss, size=5, n=5)
    with pytest.raises(ValueError, match="once"):
        md.rep_sample_n(gss)


def test_view_samples_large_frames(monkeypatch):
    from moderndive import view

    shown = {}
    monkeypatch.setattr(view, "_itables_available", lambda: True)
    monkeypatch.setattr(
        view, "_render_datatable", lambda frame, title: shown.update(frame=frame, title=title)
    )
    big = pl.DataFrame({"i": list(range(1500))})
    with pytest.warns(ModernDiveMessage, match="random sample of 1,000 of 1,500 rows"):
        view.View(big, seed=1)
    assert len(shown["frame"]) == 1000
    assert shown["frame"]["i"].is_sorted()  # original row order kept
    assert shown["title"] == "Data \u2014 random sample of 1,000 of 1,500 rows"
    first = shown["frame"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # quiet=True: no message
        view.View(big, n=10, seed=1, quiet=True, title="T")
    assert len(shown["frame"]) == 10 and shown["title"].startswith("T \u2014")
    view.View(big, seed=1, quiet=True)
    assert shown["frame"].equals(first)  # the seed makes it reproducible
    view.View(big, full=True)
    assert len(shown["frame"]) == 1500
    view.View(big.to_pandas(), n=5, quiet=True)
    assert isinstance(shown["frame"], pd.DataFrame) and len(shown["frame"]) == 5
    view.View(big.head(3))
    assert len(shown["frame"]) == 3  # small frames are shown whole, no message


# ============================ GLM summaries edge =================================


def test_gaussian_glm_p_value_uses_t_like_r():
    # Small sample, so the t and normal p-values differ visibly.
    df = pd.DataFrame({"x": [1.0, 2, 3, 4, 5], "y": [1.2, 1.9, 3.4, 3.8, 5.3]})
    glm = smf.glm("y ~ x", data=df, family=sm.families.Gaussian()).fit()
    ols = smf.ols("y ~ x", data=df).fit()
    g = md.get_regression_table(glm, digits=8)
    o = md.get_regression_table(ols, digits=8)
    assert g["p_value"].to_list() == pytest.approx(o["p_value"].to_list(), abs=1e-8)


# ============================ random small datasets vs R ===========================

RANDOM = json.loads((Path(__file__).parent / "fixtures/parity/r_random_wrappers.json").read_text())


def _run(case: dict, key: str) -> pl.DataFrame:
    d = pl.DataFrame(case["data"], schema_overrides={"y": pl.Float64}, strict=False)
    alt = case["alt"]
    calls = {
        "prop_one": lambda: prop_test(d, response="resp", success="yes", alternative=alt),
        "prop_one_p": lambda: prop_test(d, response="resp", success="yes", p=0.3, alternative=alt),
        "prop_two": lambda: prop_test(
            d, formula="resp ~ grp", success="yes", order=("a", "b"), alternative=alt
        ),
        "prop_two_z": lambda: prop_test(
            d, formula="resp ~ grp", success="yes", order=("a", "b"), z=True
        ),
        "t_one": lambda: t_test(d, response="y", mu=10, alternative=alt),
        "t_two": lambda: t_test(d, formula="y ~ grp", order=("a", "b"), alternative=alt),
        "chisq_2x2": lambda: chisq_test(d, formula="resp ~ grp"),
        "chisq_2x3": lambda: chisq_test(d, formula="resp ~ g3"),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return calls[key]()


_KEYS = [
    "prop_one",
    "prop_one_p",
    "prop_two",
    "prop_two_z",
    "t_one",
    "t_two",
    "chisq_2x2",
    "chisq_2x3",
]


@pytest.mark.parametrize("key", _KEYS)
@pytest.mark.parametrize("i", range(len(RANDOM)))
def test_wrappers_match_r_on_random_small_data(i, key):
    case = RANDOM[i]
    ref = case[key]
    if "error" in ref:  # R stops (a group with one value): so must Python
        with pytest.raises((ValueError, ZeroDivisionError)):
            _run(case, key)
        return
    out = _run(case, key)
    assert out.columns == list(ref)
    for col, value in ref.items():
        if col == "alternative":
            assert out[col][0] == value
        else:
            np.testing.assert_allclose(
                float(out[col][0]), _r([value])[0], rtol=1e-9, atol=1e-12, equal_nan=True
            )
