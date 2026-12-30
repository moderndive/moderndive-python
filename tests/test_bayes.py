"""Bayesian tools: exact posteriors, grid posteriors, and the Bayesian bootstrap.

None of these is in R moderndive or R infer. Each is checked against a closed
form (scipy), against the grid code that the book teaches, or against the known
moments of the Bayesian bootstrap.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy import stats

import moderndive as md
from moderndive.bayes import GridPosterior, Posterior
from moderndive.infer.statistics import compute_weighted_statistic

WINS, LOSSES = 37, 26
LADDER = np.round(np.arange(0, 1.001, 0.01), 2)


# --- exact posteriors --------------------------------------------------------


def test_beta_posterior_is_scipy_beta():
    post = md.beta_posterior(WINS, LOSSES, prior=(2, 3))
    assert isinstance(post, Posterior)
    assert post.params == {"a": 2 + WINS, "b": 3 + LOSSES}
    ref = stats.beta(2 + WINS, 3 + LOSSES)
    ci = post.credible_interval(0.9)
    assert ci["lower_ci"][0] == pytest.approx(ref.ppf(0.05), rel=1e-12)
    assert ci["upper_ci"][0] == pytest.approx(ref.ppf(0.95), rel=1e-12)
    assert post.prob_above(0.5) == pytest.approx(ref.sf(0.5), rel=1e-12)
    assert post.prob_below(0.5) == pytest.approx(ref.cdf(0.5), rel=1e-12)
    assert post.mean() == pytest.approx((2 + WINS) / (5 + WINS + LOSSES))
    assert post.sd() == pytest.approx(ref.std())
    assert post.to_frame().columns == ["family", "a", "b"]
    assert repr(post) == "Posterior(beta: a=39, b=29)"


def test_beta_posterior_default_prior_is_flat():
    assert md.beta_posterior(3, 4).params == {"a": 4.0, "b": 5.0}


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        ((3, 4), {"prior": (0, 1)}, "greater than 0"),
        ((3, 4), {"prior": (1, -1)}, "greater than 0"),
        ((-1, 4), {}, "0 or more"),
        ((3, -4), {}, "0 or more"),
    ],
)
def test_beta_posterior_rejects_bad_input(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        md.beta_posterior(*args, **kwargs)


def test_normal_posterior_matches_the_closed_form():
    x = np.random.default_rng(3).normal(10, 2, 25)
    post = md.normal_posterior(x, prior_mean=9, prior_sd=1, sigma=2)
    precision = 1 / 1**2 + 25 / 2**2
    mean = (9 / 1 + 25 * x.mean() / 4) / precision
    assert post.params["mean"] == pytest.approx(mean, rel=1e-12)
    assert post.params["sd"] == pytest.approx(1 / np.sqrt(precision), rel=1e-12)
    ci = post.credible_interval()
    assert ci["lower_ci"][0] == pytest.approx(stats.norm.ppf(0.025, mean, 1 / np.sqrt(precision)))


def test_normal_posterior_flat_prior_and_plug_in_sigma():
    x = np.array([1.0, 2.0, 4.0, np.nan, 7.0])
    post = md.normal_posterior(x, prior_mean=0, prior_sd=np.inf)
    clean = x[~np.isnan(x)]
    assert post.params["mean"] == pytest.approx(clean.mean())
    assert post.params["sd"] == pytest.approx(np.std(clean, ddof=1) / 2)
    assert post.prob_above(clean.mean()) == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("values", "kwargs", "match"),
    [
        ([1.0], {}, "at least 2 values"),
        ([], {"sigma": 1.0}, "no values"),
        ([1.0, 2.0], {"sigma": 0.0}, "greater than 0"),
        ([1.0, 2.0], {"sigma": 1.0, "prior_sd": 0.0}, "greater than 0"),
    ],
)
def test_normal_posterior_rejects_bad_input(values, kwargs, match):
    args = {"prior_mean": 0.0, "prior_sd": 1.0} | kwargs
    with pytest.raises(ValueError, match=match):
        md.normal_posterior(values, **args)


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_levels_outside_zero_and_one_are_errors(level):
    grid = md.posterior_grid(LADDER, likelihood=LADDER)
    for obj in (md.beta_posterior(1, 1), grid):
        with pytest.raises(ValueError, match="between 0 and 1"):
            obj.credible_interval(level)


# --- grid posteriors ---------------------------------------------------------


def _book_grid():
    return md.posterior_grid(LADDER, likelihood=lambda p: p**WINS * (1 - p) ** LOSSES)


def test_grid_reproduces_the_book_code():
    # Chapter 8: posterior = prior * likelihood, scaled; the credible interval
    # runs between the first candidates where the running total reaches the tails.
    grid = _book_grid()
    prior = np.full(LADDER.size, 1 / LADDER.size)
    lik = LADDER**WINS * (1 - LADDER) ** LOSSES
    post = prior * lik / np.sum(prior * lik)
    np.testing.assert_allclose(grid.data["posterior"].to_numpy(), post, rtol=1e-12)
    running = np.cumsum(post)
    ci = grid.credible_interval()
    assert ci["lower_ci"][0] == LADDER[np.argmax(running >= 0.025)]
    assert ci["upper_ci"][0] == LADDER[np.argmax(running >= 0.975)]
    assert grid.prob_above(0.5) == pytest.approx(post[LADDER > 0.5].sum(), rel=1e-12)
    assert grid.prob_below(0.5) == pytest.approx(post[LADDER < 0.5].sum(), rel=1e-12)
    assert grid.mean() == pytest.approx(np.sum(LADDER * post), rel=1e-12)
    assert grid.data.columns == ["candidate", "prior", "likelihood", "posterior"]
    assert len(grid) == 101
    assert repr(grid) == "GridPosterior(params=['candidate'], candidates=101)"
    assert "candidate" in grid._repr_html_()


def test_fine_grid_converges_to_the_exact_posterior():
    exact = md.beta_posterior(WINS, LOSSES)
    fine = md.posterior_grid(
        np.linspace(0, 1, 20001),
        log_likelihood=lambda p: stats.binom.logpmf(WINS, WINS + LOSSES, p),
    )
    a, b = exact.credible_interval(), fine.credible_interval()
    assert abs(a["lower_ci"][0] - b["lower_ci"][0]) < 1e-4
    assert abs(a["upper_ci"][0] - b["upper_ci"][0]) < 1e-4
    assert fine.prob_above(0.5) == pytest.approx(exact.prob_above(0.5), abs=1e-4)
    assert fine.mean() == pytest.approx(exact.mean(), abs=1e-6)


def test_prior_array_scalar_and_function_agree_with_the_normal_closed_form():
    x = np.random.default_rng(3).normal(10, 2, 25)
    mus = np.linspace(5, 15, 20001)

    def log_lik(m):
        return stats.norm.logpdf(x[:, None], m, 2).sum(0)

    by_fn = md.posterior_grid(
        {"mu": mus}, log_likelihood=log_lik, prior=lambda m: stats.norm.pdf(m, 9, 1)
    )
    by_array = md.posterior_grid(mus, log_likelihood=log_lik(mus), prior=stats.norm.pdf(mus, 9, 1))
    np.testing.assert_allclose(
        by_fn.data["posterior"].to_numpy(), by_array.data["posterior"].to_numpy()
    )
    exact = md.normal_posterior(x, prior_mean=9, prior_sd=1, sigma=2).credible_interval()
    ci = by_fn.credible_interval()
    assert abs(ci["lower_ci"][0] - exact["lower_ci"][0]) < 1e-3
    assert abs(ci["upper_ci"][0] - exact["upper_ci"][0]) < 1e-3
    flat = md.posterior_grid(mus, log_likelihood=log_lik, prior=2.0)
    assert flat.data["prior"][0] == pytest.approx(1 / mus.size)


def test_two_parameter_grid_and_its_marginals():
    # Chapter 10: a grid of (slope, intercept) pairs, then the weights of the
    # intercepts added up for each slope.
    rng = np.random.default_rng(8)
    x = np.linspace(-2, 2, 30)
    y = 1.0 + 0.5 * x + rng.normal(0, 0.3, x.size)
    slopes = np.linspace(0.2, 0.8, 61)
    intercepts = np.linspace(0.7, 1.3, 41)

    def log_lik(b1, b0):
        resid = y[:, None] - (b0 + b1 * x[:, None])
        return -np.sum(resid**2, axis=0) / (2 * 0.3**2)

    grid = md.posterior_grid({"slope": slopes, "intercept": intercepts}, log_likelihood=log_lik)
    assert grid.params == ("slope", "intercept")
    assert len(grid) == 61 * 41
    by_hand = grid.data.group_by("slope").agg(w=pl.col("posterior").sum()).sort("slope")
    marginal = grid.marginal("slope")
    assert isinstance(marginal, GridPosterior)
    np.testing.assert_allclose(marginal.data["posterior"].to_numpy(), by_hand["w"].to_numpy())
    assert marginal.marginal("slope") is marginal
    running = np.cumsum(by_hand["w"].to_numpy())
    ci = grid.credible_interval(param="slope")
    assert ci["lower_ci"][0] == pytest.approx(slopes[np.argmax(running >= 0.025)])
    assert ci["upper_ci"][0] == pytest.approx(slopes[np.argmax(running >= 0.975)])
    ols = np.polyfit(x, y, 1)[0]
    assert grid.mean(param="slope") == pytest.approx(ols, abs=0.01)
    assert grid.prob_above(0.5, param="slope") == pytest.approx(
        by_hand.filter(pl.col("slope") > 0.5)["w"].sum()
    )
    assert grid.prob_below(1.0, param="intercept") == pytest.approx(
        grid.data.filter(pl.col("intercept") < 1.0)["posterior"].sum()
    )
    assert grid.edge_weight() < 1e-6
    with pytest.raises(ValueError, match="Name one parameter"):
        grid.credible_interval()
    with pytest.raises(ValueError, match="'nope' is not a parameter"):
        grid.marginal("nope")


def test_edge_weight_flags_a_grid_that_is_too_narrow():
    narrow = md.posterior_grid(
        np.linspace(0.75, 0.85, 11), likelihood=lambda p: p**WINS * (1 - p) ** LOSSES
    )
    # The posterior peaks at 37/63 = 0.587, far below the grid: most weight is on its edge.
    assert narrow.edge_weight() > 0.4
    assert narrow.data["posterior"].arg_max() == 0  # the lowest candidate holds the most
    edge = narrow.data.filter(pl.col("candidate").is_in([0.75, 0.85]))["posterior"].sum()
    assert narrow.edge_weight() == pytest.approx(edge)
    assert _book_grid().edge_weight() < 1e-10


def test_a_dataframe_of_grid_points_is_used_as_given():
    points = pl.DataFrame({"a": [0.0, 1.0, 2.0], "b": [5.0, 5.0, 6.0]})
    grid = md.posterior_grid(points, likelihood=[1.0, 2.0, 1.0])
    assert grid.params == ("a", "b")
    np.testing.assert_allclose(grid.data["posterior"].to_numpy(), [0.25, 0.5, 0.25])


def test_a_running_total_exactly_at_a_tail_takes_that_candidate():
    # The book's rule is "reaches" (>=): with weights 0.25 each, the running
    # total is exactly 0.25 at the first candidate and 0.75 at the third.
    grid = md.posterior_grid([10.0, 20.0, 30.0, 40.0], likelihood=[1.0, 1.0, 1.0, 1.0])
    ci = grid.credible_interval(0.5)
    assert (ci["lower_ci"][0], ci["upper_ci"][0]) == (10.0, 30.0)


def test_upper_end_is_the_last_candidate_when_weight_piles_up_there():
    grid = md.posterior_grid([0.0, 1.0, 2.0], likelihood=[0.0, 0.0, 1.0])
    ci = grid.credible_interval(0.99)
    assert (ci["lower_ci"][0], ci["upper_ci"][0]) == (2.0, 2.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"candidates": []}, "no values"),
        ({"candidates": pl.DataFrame({"prior": [1.0]}), "likelihood": [1.0]}, "cannot be named"),
        ({"candidates": [1.0, 2.0]}, "exactly one of"),
        (
            {"candidates": [1.0, 2.0], "likelihood": [1, 1], "log_likelihood": [0, 0]},
            "exactly one of",
        ),
        ({"candidates": [1.0, 2.0], "likelihood": [1.0, 2.0, 3.0]}, "each of the 2 candidates"),
        ({"candidates": [1.0, 2.0], "likelihood": [1.0, -1.0]}, "`likelihood` must be finite"),
        ({"candidates": [1.0, 2.0], "likelihood": [1.0, np.nan]}, "`likelihood` must be finite"),
        ({"candidates": [1.0, 2.0], "likelihood": [1.0, np.inf]}, "`likelihood` must be finite"),
        ({"candidates": [1.0, 2.0], "likelihood": [1, 1], "prior": [1, -1]}, "`prior` must be"),
        ({"candidates": [1.0, 2.0], "likelihood": [0.0, 0.0]}, "weight of 0"),
        ({"candidates": [1.0, 2.0], "log_likelihood": [0.0, np.nan]}, "NaN or infinite"),
        ({"candidates": [1.0, 2.0], "log_likelihood": [0.0, np.inf]}, "NaN or infinite"),
    ],
)
def test_posterior_grid_rejects_bad_input(kwargs, match):
    with pytest.raises(ValueError, match=match):
        md.posterior_grid(**kwargs)


def test_log_likelihood_minus_infinity_is_a_weight_of_zero():
    grid = md.posterior_grid([1.0, 2.0, 3.0], log_likelihood=[-np.inf, -1000.0, -1001.0])
    post = grid.data["posterior"].to_numpy()
    assert post[0] == 0
    assert post[1] / post[2] == pytest.approx(np.e)


# --- Bayesian bootstrap ------------------------------------------------------


def _frame():
    rng = np.random.default_rng(5)
    return pl.DataFrame(
        {
            "y": rng.exponential(2, 30),
            "x": rng.normal(0, 1, 30),
            "g": ["a"] * 12 + ["b"] * 18,
            "ok": rng.choice(["yes", "no"], 30, p=[0.4, 0.6]),
        }
    )


def test_bayesian_bootstrap_weights_are_flat_dirichlet_draws():
    gen = md.specify(_frame(), response="y").generate(reps=5, type="bayesian bootstrap", seed=2)
    weights = np.vstack(gen.plans)
    assert weights.shape == (5, 30)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0)
    assert (weights > 0).all()
    np.testing.assert_allclose(weights[0], np.random.default_rng(2).dirichlet(np.ones(30)))
    frame = gen.to_frame()
    assert frame.columns == ["replicate", "y", "weight"]
    assert frame.height == 150
    np.testing.assert_allclose(frame["y"][:30].to_numpy(), _frame()["y"].to_numpy())


def test_bayesian_bootstrap_mean_has_the_known_moments():
    # Rubin (1981): the draws of the mean have mean xbar and variance
    # (1/n) * sum((x - xbar)^2) / (n + 1).
    df = _frame()
    x = df["y"].to_numpy()
    n = x.size
    boot = (
        md.specify(df, response="y")
        .generate(reps=20000, type="bayesian bootstrap", seed=11)
        .calculate("mean")
    )
    var = np.sum((x - x.mean()) ** 2) / n / (n + 1)
    assert boot.stats.mean() == pytest.approx(x.mean(), abs=4 * np.sqrt(var / 20000))
    assert boot.stats.var() == pytest.approx(var, rel=0.03)
    assert boot.type == "bayesian bootstrap"


@pytest.mark.parametrize(
    ("kwargs", "stat", "order"),
    [
        ({"response": "y"}, "mean", None),
        ({"response": "ok", "success": "yes"}, "prop", None),
        ({"formula": "y ~ g"}, "diff in means", ("a", "b")),
        ({"formula": "ok ~ g", "success": "yes"}, "diff in props", ("b", "a")),
        ({"formula": "y ~ x"}, "slope", None),
        ({"formula": "y ~ x"}, "correlation", None),
    ],
)
def test_each_weighted_statistic_matches_a_hand_computation(kwargs, stat, order):
    df = _frame()
    spec = md.specify(df, **kwargs)
    gen = spec.generate(reps=3, type="bayesian", seed=4)
    boot = gen.calculate(stat, order=order)
    y = spec._response_values
    for w, got in zip(gen.plans, boot.stats, strict=True):
        if stat == "mean":
            want = np.sum(w * y)
        elif stat == "prop":
            want = np.sum(w * (y == "yes"))
        elif stat in ("diff in means", "diff in props"):
            v = (y == "yes").astype(float) if stat == "diff in props" else y
            g = df["g"].to_numpy()
            m = [np.sum(w[g == k] * v[g == k]) / np.sum(w[g == k]) for k in order]
            want = m[0] - m[1]
        else:
            x = df["x"].to_numpy()
            fit = np.polyfit(x, y, 1, w=np.sqrt(w))
            if stat == "slope":
                want = fit[0]
            else:
                cov = np.cov(x, y, aweights=w)
                want = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
        assert got == pytest.approx(want, rel=1e-9)


def test_weights_need_not_add_up_to_one():
    y = np.array([1.0, 3.0])
    assert compute_weighted_statistic(y, None, np.array([1.0, 3.0]), "mean") == 2.5


def test_bayesian_bootstrap_intervals_and_claim_probabilities():
    spec = md.specify(_frame(), response="y")
    boot = spec.generate(reps=500, type="bayesian bootstrap", seed=1).calculate("mean")
    ci = boot.get_confidence_interval()
    lo, hi = np.quantile(boot.stats, [0.025, 0.975])
    assert (ci["lower_ci"][0], ci["upper_ci"][0]) == pytest.approx((lo, hi))
    assert boot.prob_above(2.0) == pytest.approx(np.mean(boot.stats > 2.0))
    assert boot.prob_below(2.0) == pytest.approx(np.mean(boot.stats < 2.0))


def test_bayesian_bootstrap_errors():
    df = _frame()
    spec = md.specify(df, response="y")
    with pytest.raises(ValueError, match="not a null distribution: use it without"):
        spec.hypothesize(null="point", mu=1).generate(reps=5, type="bayesian bootstrap")
    boot = spec.generate(reps=5, type="bayesian bootstrap", seed=1).calculate("mean")
    with pytest.raises(ValueError, match="prob_above\\(\\) or prob_below\\(\\)"):
        md.get_p_value(boot, 1.0, "two-sided")
    with pytest.raises(ValueError, match="'median'"):
        spec.generate(reps=5, type="bayesian bootstrap", seed=1).calculate("median")
    with pytest.raises(ValueError, match="requires an explanatory"):
        compute_weighted_statistic(np.ones(3), None, np.ones(3), "slope")
    with pytest.raises(ValueError, match="fit\\(\\) supports"):
        md.specify(df, formula="y ~ x").generate(reps=2, type="bayesian bootstrap").fit()
    plain = spec.generate(reps=5, type="bootstrap", seed=1).calculate("mean")
    with pytest.raises(ValueError, match="need a posterior"):
        plain.prob_above(1.0)
    with pytest.raises(ValueError, match="'bayesian bootstrap'"):
        spec.generate(reps=5, type="nope")


def test_bayesian_bootstrap_plot_title():
    from moderndive.infer.viz._common import title_for

    assert title_for("simulation", None, None, "bayesian bootstrap", False).startswith(
        "Simulation-Based Bayesian Bootstrap Distribution"
    )


# --- edges found by mutation testing ----------------------------------------


def test_input_checks_allow_zero_counts_and_two_values():
    assert md.beta_posterior(0, 5).params == {"a": 1.0, "b": 6.0}
    assert md.beta_posterior(5, 0).params == {"a": 6.0, "b": 1.0}
    with pytest.raises(ValueError, match="greater than 0"):
        md.beta_posterior(1, 1, prior=(1, 0))
    post = md.normal_posterior([1.0, 3.0], prior_mean=0.0, prior_sd=np.inf)
    assert post.params["sd"] == pytest.approx(np.std([1.0, 3.0], ddof=1) / np.sqrt(2))
    small = md.normal_posterior([1.0, 3.0], prior_mean=0.0, prior_sd=np.inf, sigma=0.5)
    assert small.params["sd"] == pytest.approx(0.5 / np.sqrt(2))


def test_normal_prior_precision_uses_the_square_of_prior_sd():
    # prior_sd = 2 (with 1, a square and a cube agree).
    x = np.array([4.0, 6.0, 5.0, 7.0])
    post = md.normal_posterior(x, prior_mean=0.0, prior_sd=2.0, sigma=1.0)
    precision = 1 / 4 + 4 / 1
    assert post.params["sd"] == pytest.approx(1 / np.sqrt(precision))
    assert post.params["mean"] == pytest.approx(4 * x.mean() / precision)
    assert post.family == "normal"
    assert post.to_frame()["family"][0] == "normal"


def test_wrong_length_errors_name_the_argument():
    for kwargs, name in (
        ({"likelihood": [1.0, 2.0, 3.0]}, "likelihood"),
        ({"log_likelihood": [1.0, 2.0, 3.0]}, "log_likelihood"),
        ({"likelihood": [1.0, 1.0], "prior": [1.0, 2.0, 3.0]}, "prior"),
    ):
        with pytest.raises(ValueError, match=rf"^`{name}` must have one value for each"):
            md.posterior_grid([1.0, 2.0], **kwargs)


def test_marginal_keeps_the_summed_prior():
    grid = md.posterior_grid(
        {"a": [0.0, 1.0], "b": [0.0, 1.0, 2.0]},
        likelihood=lambda a, b: 1 + a + b,
        prior=lambda a, b: 1 + b,
    )
    m = grid.marginal("a")
    assert m.data.columns == ["a", "prior", "posterior"]
    np.testing.assert_allclose(m.data["prior"].to_numpy(), [0.5, 0.5])


def test_interval_end_when_the_running_total_stops_just_short_of_one():
    # Ten weights of 0.1 add up to 0.9999999999999999 in floats: the upper end
    # must still be the last candidate, not an index past the end.
    grid = md.posterior_grid(np.arange(10.0), likelihood=np.full(10, 0.1))
    ci = grid.credible_interval(np.nextafter(1.0, 0.0))
    assert (ci["lower_ci"][0], ci["upper_ci"][0]) == (0.0, 9.0)


def test_claim_probabilities_are_strict():
    spec = md.specify(_frame(), response="y")
    boot = spec.generate(reps=4, type="bayesian bootstrap", seed=1).calculate("mean")
    tied = type(boot)(
        data=pl.DataFrame({"replicate": [1, 2, 3, 4], "stat": [1.0, 2.0, 2.0, 3.0]}),
        stat="mean",
        type="bayesian bootstrap",
    )
    assert tied.prob_above(2.0) == 0.25
    assert tied.prob_below(2.0) == 0.25


def test_weighted_slope_and_correlation_with_weights_that_do_not_add_to_one():
    x = np.array([1.0, 2.0, 4.0, 7.0])
    y = np.array([2.0, 1.0, 5.0, 6.0])
    w = np.array([1.0, 2.0, 3.0, 4.0])
    slope = compute_weighted_statistic(y, x, w, "slope")
    assert slope == pytest.approx(np.polyfit(x, y, 1, w=np.sqrt(w))[0], rel=1e-12)
    cov = np.cov(x, y, aweights=w)
    corr = compute_weighted_statistic(y, x, w, "correlation")
    assert corr == pytest.approx(cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1]), rel=1e-12)


def test_weighted_slope_stays_accurate_far_from_zero():
    # Centered sums keep full accuracy; x + mean would cancel only in exact arithmetic.
    rng = np.random.default_rng(3)
    x = 1e6 + rng.normal(0, 1, 50)
    y = 2 * x + rng.normal(0, 1, 50)
    w = rng.dirichlet(np.ones(50))
    exact = np.polyfit(x - 1e6, y - 2e6, 1, w=np.sqrt(w))[0]
    assert compute_weighted_statistic(y, x, w, "slope") == pytest.approx(exact, rel=1e-10)


def test_unsupported_weighted_statistic_message():
    with pytest.raises(ValueError, match="^A Bayesian bootstrap supports stat 'mean'"):
        compute_weighted_statistic(np.ones(3), None, np.ones(3), "median")
