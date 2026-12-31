"""Rules in moderndive.infer.core that surviving mutants showed no test pinned.

Each test names the rule it pins. They use public behavior: results, the
attributes a pipeline carries, and errors or warnings with their messages.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm

import moderndive as md
from moderndive.infer import core

TWO = pl.DataFrame(
    {
        "y": [1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0, 11.0],
        "g": ["a", "b", "a", "b", "a", "b", "a", "b"],
    }
)
MULTI = pl.DataFrame(
    {
        "y": [1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 8.0, 7.0, 9.0, 12.0],
        "a": [0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 6.0],
        "b": [1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 3.0, 2.0, 1.0],
    }
)


def _quiet(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn()


# --- specify() and its accessor ----------------------------------------------


def test_specify_keeps_the_formula_and_its_parts():
    spec = md.specify(TWO, formula="y ~ g")
    assert (spec.response, spec.explanatory, spec.formula) == ("y", "g", "y ~ g")


def test_specify_error_messages():
    with pytest.raises(ValueError, match="pass either `formula` or `response`/`explanatory`"):
        md.specify(TWO, formula="y ~ g", response="y")
    with pytest.raises(ValueError, match=re.escape("specify() needs a `response` or a `formula`")):
        md.specify(TWO)
    with pytest.raises(ValueError, match="column 'zz' not found in data"):
        md.specify(TWO, response="zz")
    with pytest.raises(ValueError, match="column 'zz' not found in data"):
        md.specify(TWO, response="y", explanatory="zz")
    with pytest.raises(ValueError, match=re.escape("formula 'y' must contain '~'")):
        md.specify(TWO, formula="y")


def test_formula_splits_at_the_first_tilde():
    # "y ~ g ~ x" is response y with explanatory "g ~ x" (not a column).
    with pytest.raises(ValueError, match="column 'g ~ x' not found in data"):
        md.specify(TWO, formula="y ~ g ~ x")


def test_hypothesize_rejects_an_unknown_null():
    msg = "null must be 'point', 'independence', or 'paired independence'"
    with pytest.raises(ValueError, match=re.escape(msg)):
        md.specify(TWO, response="y").hypothesize(null="bogus")


def test_dataframe_accessor_passes_every_argument():
    spec = TWO.specify(response="y", explanatory="g")
    assert (spec.response, spec.explanatory) == ("y", "g")
    pspec = TWO.to_pandas().specify(response="y", explanatory="g")
    assert (pspec.response, pspec.explanatory) == ("y", "g")


def test_register_accessor_sets_a_missing_method_and_keeps_an_existing_one(monkeypatch):
    monkeypatch.delattr(pl.DataFrame, "specify")
    monkeypatch.delattr(pd.DataFrame, "specify")
    core.register_dataframe_accessor()
    assert pl.DataFrame.specify is core._dataframe_specify
    assert pd.DataFrame.specify is core._dataframe_specify

    def mine(self):
        return "mine"

    monkeypatch.setattr(pl.DataFrame, "specify", mine)
    monkeypatch.setattr(pd.DataFrame, "specify", mine)
    core.register_dataframe_accessor()
    assert pl.DataFrame.specify is mine
    assert pd.DataFrame.specify is mine


# --- order (R infer's check_order) -------------------------------------------


def test_default_order_warning_names_the_levels_like_r():
    msg = (
        "The statistic is based on a difference or ratio; by default, for "
        'difference-based statistics, the explanatory variable is subtracted in the order "a" - '
        '"b", or divided in the order "a" / "b" for ratio-based statistics. To '
        'specify this order yourself, supply `order=("a", "b")` to the calculate() '
        "function."
    )
    with pytest.warns(UserWarning, match=re.escape(msg)):
        md.specify(TWO, formula="y ~ g").calculate("diff in means")


def test_a_stat_without_order_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        md.specify(TWO, response="y").calculate("mean")
        md.specify(TWO, response="y").calculate(lambda y, x: float(np.mean(y)), order=("a", "b"))


def test_categorical_levels_follow_category_order():
    # R uses factor-level order, not sorted order, for the default `order`.
    data = pl.DataFrame({"y": TWO["y"], "g": pl.Series(["b", "a"] * 4, dtype=pl.Categorical)})
    with pytest.warns(UserWarning, match='order "b" - "a"'):
        md.specify(data, formula="y ~ g").calculate("diff in means")


def test_order_on_a_multi_term_formula_is_ignored_not_an_error():
    # The right side "a + b" is not one column, so a one-sample t ignores `order`.
    hyp = md.specify(MULTI, formula="y ~ a + b").hypothesize(null="point", mu=0.0)
    with pytest.warns(UserWarning, match="the `order` argument will be ignored"):
        t = hyp.calculate("t", order=("x", "z"))
    assert float(t) == pytest.approx(float(md.specify(MULTI, response="y").calculate("t", mu=0.0)))


def test_generated_calculate_checks_and_uses_order():
    gen = md.specify(TWO, formula="y ~ g").hypothesize("independence").generate(4, seed=3)
    with pytest.warns(UserWarning, match='order "a" - "b"'):
        default = gen.calculate("diff in means")
    flipped = gen.calculate("diff in means", order=("b", "a"))
    np.testing.assert_allclose(flipped.stats, -default.stats)
    with pytest.raises(ValueError, match="c is not a level of the explanatory variable"):
        gen.calculate("diff in means", order=("a", "c"))


# --- observe() and Hypothesis.calculate pass every argument ------------------


def test_observe_passes_explanatory_and_order():
    ab = md.observe(TWO, response="y", explanatory="g", stat="diff in means", order=("a", "b"))
    ba = md.observe(TWO, response="y", explanatory="g", stat="diff in means", order=("b", "a"))
    assert float(ab) == pytest.approx(-1.75) and float(ba) == pytest.approx(1.75)
    hyp_ba = md.observe(
        TWO, formula="y ~ g", stat="diff in means", order=("b", "a"), null="independence"
    )
    assert float(hyp_ba) == pytest.approx(1.75)
    direct = (
        md.specify(TWO, formula="y ~ g")
        .hypothesize("independence")
        .calculate("diff in means", order=("b", "a"))
    )
    assert float(direct) == pytest.approx(1.75)


def test_observe_passes_mu_p_and_sigma():
    y = TWO["y"].to_numpy()
    z = (y.mean() - 4.0) / (2.0 / np.sqrt(y.size))
    t = (y.mean() - 4.0) / (y.std(ddof=1) / np.sqrt(y.size))
    assert float(md.observe(TWO, response="y", stat="z", mu=4.0, sigma=2.0)) == pytest.approx(z)
    assert float(
        md.observe(TWO, response="y", stat="z", null="point", mu=4.0, sigma=2.0)
    ) == pytest.approx(z)
    assert float(md.observe(TWO, response="y", stat="t", mu=4.0)) == pytest.approx(t)
    pz = (0.5 - 0.3) / np.sqrt(0.3 * 0.7 / 8)
    assert float(md.observe(TWO, response="g", success="a", stat="z", p=0.3)) == pytest.approx(pz)


def test_hypothesise_alias_passes_every_value():
    spec = md.specify(TWO, response="y", success=1.0)
    h = spec.hypothesise("point", mu=1.0, med=2.0, p=0.3, sigma=4.0)
    assert (h.null, h.mu, h.med, h.p, h.sigma) == ("point", 1.0, 2.0, 0.3, 4.0)


def test_calculate_labels_a_custom_statistic_stat():
    obs = md.specify(TWO, response="y").calculate(lambda y, x: float(np.max(y)))
    assert obs.stat == "stat" and float(obs) == 11.0


def test_assume_passes_df_from_a_specification_and_a_hypothesis():
    # R's df here is n - 1 = 7, so a given df=5 must survive (with R's message).
    spec = md.specify(TWO, response="y")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert spec.assume("t", df=5).df == 5
        assert spec.hypothesize("point", mu=4.0).assume("t", df=5).df == 5
    assert spec.assume("t").spec is spec


# --- generate() --------------------------------------------------------------


def test_generate_error_messages():
    spec = md.specify(TWO, response="y")
    with pytest.raises(ValueError, match="type must be 'bootstrap', 'permute', 'draw'"):
        spec.generate(2, type="bogus")
    with (
        pytest.warns(UserWarning, match='You have given `type = "permute"`'),
        pytest.raises(ValueError, match="type='permute' requires an explanatory variable"),
    ):
        spec.generate(2, type="permute")
    with pytest.raises(ValueError, match="explanatory and a response variable"):
        spec.hypothesize("independence")
    with pytest.raises(
        ValueError, match=re.escape("type='draw' requires hypothesize(null='point', p=...)")
    ):
        spec.generate(2, type="draw")


def test_permute_works_with_response_and_explanatory_keywords():
    gen = (
        md.specify(TWO, response="y", explanatory="g")
        .hypothesize("independence")
        .generate(3, type="permute", seed=1)
    )
    assert len(gen.calculate("diff in means", order=("a", "b"))) == 3


def test_bootstrap_draws_every_row_including_the_first():
    data = pl.DataFrame({"y": [100.0, 1.0, 2.0]})
    frame = md.specify(data, response="y").generate(40, seed=5).to_frame()
    assert 100.0 in frame["y"].to_list()


def test_bootstrap_keeps_the_explanatory_with_its_rows():
    dist = (
        md.specify(TWO, formula="y ~ g")
        .generate(30, type="bootstrap", seed=2)
        .calculate("diff in means", order=("a", "b"))
    )
    finite = dist.stats[np.isfinite(dist.stats)]
    assert finite.size > 20 and len(np.unique(finite)) > 5


def test_paired_permute_flips_each_difference_on_its_own():
    data = pl.DataFrame({"d": [1.0, 2.0, 3.0, 4.0, 5.0]})
    gen = md.specify(data, response="d").hypothesize("paired independence").generate(40, seed=4)
    stats = gen.calculate("mean").stats
    assert len(np.unique(stats)) > 2  # one sign for all rows gives only +-3
    frame = gen.to_frame()
    assert frame.columns == ["replicate", "d"]
    np.testing.assert_allclose(np.abs(frame["d"].to_numpy()), np.tile(data["d"].to_numpy(), 40))
    means = frame.group_by("replicate", maintain_order=True).agg(pl.col("d").mean())["d"]
    np.testing.assert_allclose(means.to_numpy(), stats)


def test_draw_gives_a_mix_of_levels_matching_calculate():
    data = pl.DataFrame({"x": ["yes", "no"] * 25})
    gen = (
        md.specify(data, response="x", success="yes")
        .hypothesize("point", p=0.5)
        .generate(20, type="draw", seed=6)
    )
    stats = gen.calculate("prop").stats
    assert ((stats > 0) & (stats < 1)).all()
    frame = gen.to_frame()
    assert set(frame["x"].unique().to_list()) == {"yes", "no"}
    shares = frame.group_by("replicate", maintain_order=True).agg((pl.col("x") == "yes").mean())[
        "x"
    ]
    np.testing.assert_allclose(shares.to_numpy(), stats)


def test_draw_frame_with_only_the_success_level_fills_with_null():
    data = pl.DataFrame({"x": ["yes", "yes"]})
    gen = (
        md.specify(data, response="x", success="yes")
        .hypothesize("point", p=0.5)
        .generate(20, type="draw", seed=1)
    )
    frame = gen.to_frame()
    assert frame.height == 40
    assert set(frame["x"].to_list()) == {"yes", None}


def test_multilevel_draw_uses_the_hypothesized_proportions():
    data = pl.DataFrame({"x": ["a", "b"] * 50})
    gen = (
        md.specify(data, response="x")
        .hypothesize("point", p={"a": 0.9, "b": 0.1})
        .generate(20, type="draw", seed=7)
    )
    share_a = (gen.to_frame()["x"] == "a").mean()
    assert 0.85 < share_a < 0.95


def test_bootstrap_under_a_sigma_null_does_not_shift_the_data():
    gen = md.specify(TWO, response="y").hypothesize("point", sigma=2.0).generate(2, seed=1)
    assert gen.shifted_response is None
    assert set(gen.to_frame()["y"].to_list()) <= set(TWO["y"].to_list())


def test_permute_variables_reach_the_generator():
    gen = md.specify(TWO, formula="y ~ g").generate(3, type="permute", variables="g", seed=1)
    assert gen.variables == "g"
    frame = gen.to_frame()
    np.testing.assert_allclose(frame["y"].to_numpy(), np.tile(TWO["y"].to_numpy(), 3))


def test_calculate_permutes_the_named_variables_as_to_frame_shows():
    for variables in ("y", "g"):
        gen = (
            md.specify(TWO, formula="y ~ g")
            .hypothesize("independence")
            .generate(5, variables=variables, seed=8)
        )
        stats = gen.calculate("diff in means", order=("a", "b")).stats
        by_hand = (
            gen.to_frame()
            .group_by("replicate", maintain_order=True)
            .agg(
                pl.col("y").filter(pl.col("g") == "a").mean()
                - pl.col("y").filter(pl.col("g") == "b").mean()
            )["y"]
        )
        np.testing.assert_allclose(stats, by_hand.to_numpy())


def test_to_frame_of_a_multi_term_spec_has_only_the_response():
    frame = md.specify(MULTI, formula="y ~ a + b").generate(2, seed=1).to_frame()
    assert frame.columns == ["replicate", "y"]


def test_replicate_columns_are_int64():
    spec = md.specify(TWO, formula="y ~ g")
    assert spec.generate(2, seed=1).to_frame()["replicate"].dtype == pl.Int64
    assert spec.generate(2, seed=1).fit().data["replicate"].dtype == pl.Int64


def test_head_defaults_to_five_rows():
    gen = md.specify(TWO, response="y").generate(3, seed=1)
    assert gen.head().height == 5
    assert md.specify(MULTI, formula="y ~ a + b").generate(3, seed=1).fit().head().height == 5


# --- Distribution and FitResult carry null and type --------------------------


def test_distributions_carry_their_null_and_type():
    gen = md.specify(TWO, formula="y ~ g").hypothesize("independence").generate(3, seed=1)
    dist = gen.calculate("diff in means", order=("a", "b"))
    assert (dist.null, dist.type) == ("independence", "permute")
    fit = gen.fit()
    assert (fit.null, fit.type) == ("independence", "permute")
    mgen = md.specify(MULTI, formula="y ~ a + b").hypothesize("independence").generate(3, seed=1)
    fl = mgen.fit(permutation="freedman-lane")
    assert (fl.null, fl.type) == ("independence", "permute")


def test_get_ci_alias_passes_level_type_and_point_estimate():
    dist = md.specify(TWO, response="y").generate(200, seed=1).calculate("mean")
    assert dist.get_ci().equals(dist.get_confidence_interval(level=0.95))
    assert dist.get_confidence_interval().equals(dist.get_confidence_interval(level=0.95))
    assert dist.get_ci(level=0.8).equals(dist.get_confidence_interval(level=0.8))
    se = dist.get_ci(type="se", point_estimate=5.0)
    assert se.equals(dist.get_confidence_interval(type="se", point_estimate=5.0))
    assert not se.equals(dist.get_confidence_interval())


def test_visualize_defaults_to_twenty_bins():
    from moderndive.infer.viz import _common as C

    dist = md.specify(TWO, response="y").generate(200, seed=1).calculate("mean")
    calls = []
    real = C.distribution_viz

    def spy(d, bins, method):
        calls.append(bins)
        return real(d, bins, method)

    fit_calls = []
    real_fit = C.fit_viz

    def fit_spy(f, bins):
        fit_calls.append(bins)
        return real_fit(f, bins)

    mp = pytest.MonkeyPatch()
    try:
        mp.setattr(C, "distribution_viz", spy)
        mp.setattr(C, "fit_viz", fit_spy)
        dist.visualize()
        dist.visualise()
        dist.visualise(bins=7)
        md.specify(MULTI, formula="y ~ a + b").generate(20, seed=1).fit().visualize()
        md.specify(MULTI, formula="y ~ a + b").generate(20, seed=1).fit().visualize(bins=9)
    finally:
        mp.undo()
    assert calls == [20, 20, 7]
    assert fit_calls == [20, 9]


# --- fit() ---------------------------------------------------------------------


def test_fit_rejects_a_three_level_response_with_r_message():
    data = pl.DataFrame({"y": ["a", "b", "c", "a", "b", "c"], "x": [1.0, 2, 3, 4, 5, 6]})
    msg = (
        "infer does not support fitting models for categorical response variables "
        "with more than two levels."
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        md.specify(data, formula="y ~ x").fit()


def test_fit_rejects_an_unknown_family_listing_the_names():
    with pytest.raises(
        ValueError, match=re.escape("family must be one of 'gaussian', 'binomial',")
    ):
        md.specify(MULTI, formula="y ~ a").fit(family="bogus")


def test_fit_offset_error_names_offset():
    with pytest.raises(ValueError, match=re.escape("offset='zz' is not a column of the data.")):
        md.specify(MULTI, formula="y ~ a").fit(offset="zz")


def test_zero_weights_are_allowed():
    w = [0.0] + [1.0] * 9
    fit = md.specify(MULTI, formula="y ~ a").fit(weights=w)
    rest = md.specify(MULTI[1:], formula="y ~ a").fit()
    np.testing.assert_allclose(fit.data["estimate"], rest.data["estimate"], atol=1e-8)


LOGIT = pl.DataFrame(
    {
        "y": ["n", "y", "n", "y", "y", "n", "y", "y", "n", "y", "n", "n"],
        "x": [1.0, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0, 6.5, 7.0, 1.5, 3.5],
    }
)


def test_fit_keyword_arguments_reach_the_model():
    # One IRLS step stops short of the maximum-likelihood estimates.
    spec = md.specify(LOGIT, formula="y ~ x")
    full = spec.fit().data["estimate"].to_numpy()
    one = _quiet(lambda: spec.fit(maxiter=1)).data["estimate"].to_numpy()
    assert not np.allclose(one, full)
    hyp_one = _quiet(lambda: spec.hypothesize("independence").fit(maxiter=1))
    np.testing.assert_allclose(hyp_one.data["estimate"], one)
    boot = spec.generate(2, seed=1)
    b_full = _quiet(lambda: boot.fit()).data["estimate"].to_numpy()
    b_one = _quiet(lambda: boot.fit(maxiter=1)).data["estimate"].to_numpy()
    assert not np.allclose(b_one, b_full)


def test_hypothesis_fit_passes_the_offset():
    counts = pl.DataFrame({"y": [1, 3, 2, 6, 5, 9, 8, 12], "x": [1.0, 2, 3, 4, 5, 6, 7, 8]})
    off = np.log([1.0, 2, 1, 2, 1, 2, 1, 2])
    spec = md.specify(counts, formula="y ~ x")
    with_off = spec.hypothesize("independence").fit("poisson", offset=off)
    assert with_off.data.equals(spec.fit("poisson", offset=off).data)
    assert not with_off.data.equals(spec.fit("poisson").data)


def test_fit_on_a_draw_is_an_error():
    data = pl.DataFrame({"x": ["yes", "no"] * 5})
    gen = (
        md.specify(data, response="x", success="yes")
        .hypothesize("point", p=0.5)
        .generate(2, type="draw")
    )
    with pytest.raises(ValueError, match="fit\\(\\) supports type='bootstrap' or 'permute'"):
        gen.fit()


def test_freedman_lane_refuses_an_offset_and_a_non_identity_gaussian():
    gen = md.specify(MULTI, formula="y ~ a + b").hypothesize("independence").generate(2, seed=1)
    with pytest.raises(ValueError, match="does not take weights, offset"):
        gen.fit(permutation="freedman-lane", offset=np.zeros(10))
    log_gauss = sm.families.Gaussian(link=sm.families.links.Log())
    with pytest.raises(ValueError, match="works for linear models only"):
        gen.fit(family=log_gauss, permutation="freedman-lane")


def test_fit_keyword_arguments_reach_a_linear_model_too():
    # With fitting arguments, a numeric response goes to glm(), not plain OLS.
    spec = md.specify(MULTI, formula="y ~ a")
    one_step = _quiet(lambda: spec.fit(start_params=np.array([5.0, 0.0]), method="bfgs", maxiter=1))
    assert not np.allclose(one_step.data["estimate"], spec.fit().data["estimate"])
