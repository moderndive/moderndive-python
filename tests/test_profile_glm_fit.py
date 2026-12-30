"""Profile intervals refit the model as R's glm.fit() does (etastart, thresholds,
step-halving), so near separation they still give R's numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

import moderndive as md
from moderndive import modeling as M


def _ci(model):
    table = md.get_regression_table(model, digits=12)
    return [*table["lower_ci"].to_list(), *table["upper_ci"].to_list()]


def test_logistic_profile_past_eta_30_matches_r():
    # One overlap in 24 points: profile refits reach |eta| near 58. R's logit
    # thresholds eta at +-30, so mu stays inside (0, 1); without them the refit
    # leaves (0, 1) and fails. R 4.6.1: confint(glm(y ~ x, binomial)).
    d = pd.DataFrame({"x": range(1, 25), "y": [0] * 11 + [1, 0] + [1] * 11})
    model = smf.glm("y ~ x", d, family=sm.families.Binomial()).fit()
    r = [-52.639321709633, 0.415871372193, -5.04411418321, 4.19700180205]
    assert _ci(model) == pytest.approx(r, abs=1e-8)


def test_r_logit_thresholds():
    link = sm.families.links.Logit()
    eps = np.finfo(float).eps
    mu, mu_eta = M._r_linkinv_mu_eta(link, np.array([-40.0, 0.0, 40.0]))
    assert mu.tolist() == pytest.approx([eps / (1 + eps), 0.5, 1 / (1 + eps)])
    assert mu[2] < 1
    assert mu_eta.tolist() == pytest.approx([eps, 0.25, eps])
    log_mu, log_mu_eta = M._r_linkinv_mu_eta(sm.families.links.Log(), np.array([0.0, 1.0]))
    assert log_mu.tolist() == pytest.approx([1.0, np.e])
    assert log_mu_eta.tolist() == pytest.approx([1.0, np.e])


def test_valid_eta_mu_by_family():
    f = sm.families
    assert not M._valid_eta_mu(f.Gamma(), np.array([1.0]), np.array([np.inf]))
    assert not M._valid_eta_mu(f.Gamma(), np.array([-1.0]), np.array([-1.0]))
    assert M._valid_eta_mu(f.Gamma(), np.array([1.0]), np.array([1.0]))
    assert not M._valid_eta_mu(f.Binomial(), np.array([0.0]), np.array([1.0]))
    assert M._valid_eta_mu(f.Binomial(), np.array([0.0]), np.array([0.5]))
    assert M._valid_eta_mu(f.Gaussian(), np.array([0.0]), np.array([-5.0]))


def _gamma_problem():
    x = np.column_stack([np.ones(4), np.array([1.0, 2.0, 3.0, 4.0])])
    y = np.array([2.0, 3.0, 5.0, 4.0])
    return x, y, np.ones(4), np.zeros(4), sm.families.Gamma()


def test_step_halving_moves_back_toward_the_last_valid_coefficients(monkeypatch):
    # R's glm.fit: when a step leaves the valid region, halve it toward the
    # previous coefficients until it is valid again.
    x, y, w, off, fam = _gamma_problem()
    etastart = np.full(4, 1 / y.mean())
    ref_dev, ref_lp = M._r_glm_fit(x, y, w, off, fam, etastart)
    real = M._valid_eta_mu
    seen = []

    def flaky(f, eta, mu):
        seen.append(eta.copy())
        return real(f, eta, mu) and len(seen) != 2  # refuse the second step once

    monkeypatch.setattr(M, "_valid_eta_mu", flaky)
    dev, lp = M._r_glm_fit(x, y, w, off, fam, etastart)
    assert len(seen) > 3
    # The retry sits halfway between the refused step and the last accepted one.
    np.testing.assert_allclose(seen[2], (seen[0] + seen[1]) / 2, rtol=1e-12)
    assert dev == pytest.approx(ref_dev, rel=1e-6)
    assert lp == pytest.approx(ref_lp, rel=1e-4)


def test_no_valid_coefficients_is_rs_error(monkeypatch):
    x, y, w, off, fam = _gamma_problem()
    etastart = np.full(4, 1 / y.mean())
    # The first step is invalid: there are no earlier coefficients to go back to.
    monkeypatch.setattr(M, "_valid_eta_mu", lambda f, eta, mu: False)
    with pytest.raises(ValueError, match="no valid set of coefficients has been found"):
        M._r_glm_fit(x, y, w, off, fam, etastart)
    # Later steps stay invalid however often they are halved: R stops after maxit.
    calls = {"n": 0}

    def first_only(f, eta, mu):
        calls["n"] += 1
        return calls["n"] == 1

    monkeypatch.setattr(M, "_valid_eta_mu", first_only)
    with pytest.raises(ValueError, match="no valid set of coefficients has been found"):
        M._r_glm_fit(x, y, w, off, fam, etastart, maxit=5)
    assert calls["n"] == 1 + 1 + 5  # first step, second step, then 5 halvings
