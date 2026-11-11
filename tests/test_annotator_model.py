"""Модель меток трёх аннотаторов: границы предложения 2, идентифицируемость (предложение 3), ожидаемое alpha."""

import numpy as np
import pytest

from code.prelim import annotator_model as am


@pytest.mark.parametrize("rule, expected", [("one", 0.1), ("majority", 0.028), ("unanimity", 0.001369863)])
def test_pi_g_at_reference_point(rule, expected):
    # pi = 0,5, eps = beta = 0,1 — числа из текста предложения 2 и ADR-027
    assert am.pi_g(0.5, 0.1, 0.1, rule) == pytest.approx(expected, rel=1e-6)


def test_unanimity_bound_closed_form():
    pi, eps, beta = 0.3, 0.07, 0.12
    bound = pi * eps**3 / ((1 - pi) * (1 - beta) ** 3)
    assert am.pi_g_bound(pi, eps, beta, "unanimity") == pytest.approx(bound)
    assert am.pi_g(pi, eps, beta, "unanimity") <= bound


def test_correlation_breaks_bound():
    # коррелированные ошибки увеличивают gamma_1, и граница при независимости перестаёт выполняться
    assert am.pi_g(0.5, 0.1, 0.1, "unanimity", rho=0.2) > am.pi_g_bound(0.5, 0.1, 0.1, "unanimity")


def test_pool_with_equal_rates_matches_binomial():
    g = am.pool_gammas(np.full(15, 0.1), np.full(15, 0.1), "unanimity")
    assert g == pytest.approx(am.gammas(0.1, 0.1, "unanimity"))


@pytest.mark.parametrize("pi, eps, beta", [(0.2, 0.1, 0.07), (0.05, 0.15, 0.05), (0.5, 0.02, 0.3)])
def test_identifiability_from_exact_pmf(pi, eps, beta):
    pmf = am.vote_pmf(pi, eps, beta)
    assert am.moments_estimate(pmf) == pytest.approx((pi, eps, beta), abs=1e-9)
    fit = am.fit_votes(pmf * 1e6)
    assert (fit.pi, fit.eps, fit.beta) == pytest.approx((pi, eps, beta), abs=1e-5)


def test_em_recovers_parameters_from_simulated_votes():
    rng = np.random.default_rng(0)
    votes, _ = am.simulate_votes(rng, 200_000, 0.2, 0.1, 0.07)
    fit = am.fit_votes(am.vote_counts(votes.sum(axis=1)))
    assert (fit.pi, fit.eps, fit.beta) == pytest.approx((0.2, 0.1, 0.07), abs=0.01)


@pytest.mark.parametrize("rho", [0.0, 0.2])
def test_expected_alpha_matches_simulation(rho):
    from code.annotation.agreement import krippendorff_alpha

    rng = np.random.default_rng(1)
    votes, _ = am.simulate_votes(rng, 20_000, 0.2, 0.1, 0.1, rho=rho)
    assert krippendorff_alpha(votes.T.tolist()) == pytest.approx(am.expected_alpha(0.2, 0.1, 0.1, rho), abs=0.02)


def test_prevalence_paradox():
    # при pi -> 0 ожидаемое alpha стремится к нулю при любом eps > 0, а pi_G — тоже к нулю
    assert am.expected_alpha(1e-6, 0.05, 0.05) == pytest.approx(0.0, abs=1e-4)
    assert am.expected_alpha(0.05, 0.1, 0.1) < 0.3 < am.expected_alpha(0.5, 0.1, 0.1)
