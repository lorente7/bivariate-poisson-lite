"""Comprehensive unit tests for bivariate_poisson.core."""

from __future__ import annotations

import math
import unittest

from bivariate_poisson import (
    OutcomeMarginals,
    bivariate_poisson_pmf,
    empirical_bayes_shrinkage,
    joint_probability_matrix,
    outcome_marginals,
    poisson_pmf,
    total_events_exceeds,
)


class TestPoissonPMF(unittest.TestCase):
    """Tests for univariate poisson_pmf."""

    def test_analytical_values(self) -> None:
        self.assertAlmostEqual(poisson_pmf(0, 2.5), math.exp(-2.5), places=12)
        self.assertAlmostEqual(
            poisson_pmf(3, 2.0), (2.0**3) * math.exp(-2.0) / math.factorial(3), places=12
        )
        self.assertAlmostEqual(
            poisson_pmf(5, 4.2), (4.2**5) * math.exp(-4.2) / math.factorial(5), places=12
        )

    def test_zero_rate_boundary(self) -> None:
        self.assertEqual(poisson_pmf(0, 0.0), 1.0)
        self.assertEqual(poisson_pmf(1, 0.0), 0.0)
        self.assertEqual(poisson_pmf(10, 0.0), 0.0)

    def test_large_rate_numerical_stability(self) -> None:
        # 500! overflows standard 64-bit floats, so log-space lgamma is essential.
        p = poisson_pmf(500, 500.0)
        expected_approx = 1.0 / math.sqrt(2.0 * math.pi * 500.0)  # Stirling approximation
        self.assertTrue(math.isfinite(p))
        self.assertGreater(p, 0.0)
        self.assertAlmostEqual(p, expected_approx, delta=1e-4)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            poisson_pmf(-1, 1.0)
        with self.assertRaises(ValueError):
            poisson_pmf(1, -0.1)
        with self.assertRaises(ValueError):
            poisson_pmf(1, math.nan)
        with self.assertRaises(ValueError):
            poisson_pmf(1, math.inf)
        with self.assertRaises(ValueError):
            poisson_pmf(1.5, 2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            poisson_pmf(True, 2.0)


class TestBivariatePoissonPMF(unittest.TestCase):
    """Tests for exact bivariate_poisson_pmf."""

    def test_independent_case_matches_product(self) -> None:
        lam1, lam2 = 1.7, 2.3
        for x in range(6):
            for y in range(6):
                expected = poisson_pmf(x, lam1) * poisson_pmf(y, lam2)
                actual = bivariate_poisson_pmf(x, y, lam1, lam2, 0.0)
                self.assertAlmostEqual(actual, expected, places=12)

    def test_analytical_correlated_values(self) -> None:
        l1, l2, l3 = 1.2, 0.8, 0.5
        base = math.exp(-(l1 + l2 + l3))

        # P(0, 0) = exp(-(l1 + l2 + l3))
        self.assertAlmostEqual(bivariate_poisson_pmf(0, 0, l1, l2, l3), base, places=12)

        # P(1, 0) = base * l1
        self.assertAlmostEqual(bivariate_poisson_pmf(1, 0, l1, l2, l3), base * l1, places=12)

        # P(1, 1) = base * (l1 * l2 + l3)
        self.assertAlmostEqual(
            bivariate_poisson_pmf(1, 1, l1, l2, l3), base * (l1 * l2 + l3), places=12
        )

        # P(2, 1) = base * (l1^2 * l2 / 2 + l1 * l3)
        self.assertAlmostEqual(
            bivariate_poisson_pmf(2, 1, l1, l2, l3),
            base * (0.5 * (l1**2) * l2 + l1 * l3),
            places=12,
        )

    def test_pure_shared_component(self) -> None:
        # When lam1 = lam2 = 0, X = Y = Z3 ~ Poisson(lam3)
        lam3 = 2.1
        for x in range(5):
            for y in range(5):
                actual = bivariate_poisson_pmf(x, y, 0.0, 0.0, lam3)
                expected = poisson_pmf(x, lam3) if x == y else 0.0
                self.assertAlmostEqual(actual, expected, places=12)

    def test_large_parameters_stability(self) -> None:
        p = bivariate_poisson_pmf(200, 200, 150.0, 150.0, 50.0)
        self.assertTrue(math.isfinite(p))
        self.assertGreater(p, 0.0)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            bivariate_poisson_pmf(-1, 0, 1.0, 1.0, 0.2)
        with self.assertRaises(ValueError):
            bivariate_poisson_pmf(0, -2, 1.0, 1.0, 0.2)
        with self.assertRaises(ValueError):
            bivariate_poisson_pmf(1, 1, -1.0, 1.0, 0.2)
        with self.assertRaises(ValueError):
            bivariate_poisson_pmf(1, 1, 1.0, -1.0, 0.2)
        with self.assertRaises(ValueError):
            bivariate_poisson_pmf(1, 1, 1.0, 1.0, -0.1)


class TestJointProbabilityMatrixAndHelpers(unittest.TestCase):
    """Tests for joint_probability_matrix, outcome_marginals, and total_events_exceeds."""

    def test_matrix_shape_and_normalization(self) -> None:
        max_events = 12
        matrix = joint_probability_matrix(1.8, 1.2, 0.4, max_events=max_events)
        self.assertEqual(len(matrix), max_events + 1)
        for row in matrix:
            self.assertEqual(len(row), max_events + 1)
        total = math.fsum(val for row in matrix for val in row)
        self.assertAlmostEqual(total, 1.0, places=12)

    def test_marginal_distributions_match_univariate_poisson(self) -> None:
        # With large max_events, truncation is negligible so marginals match
        # X ~ Poisson(lam1 + lam3) and Y ~ Poisson(lam2 + lam3).
        l1, l2, l3 = 1.3, 0.9, 0.6
        matrix = joint_probability_matrix(l1, l2, l3, max_events=20)

        for x in range(8):
            row_sum = math.fsum(matrix[x])
            self.assertAlmostEqual(row_sum, poisson_pmf(x, l1 + l3), places=8)

        for y in range(8):
            col_sum = math.fsum(matrix[x][y] for x in range(len(matrix)))
            self.assertAlmostEqual(col_sum, poisson_pmf(y, l2 + l3), places=8)

    def test_outcome_marginals_symmetry_and_covariance_effect(self) -> None:
        # Hold marginal means fixed at E[X] = E[Y] = 1.5
        m_indep = outcome_marginals(joint_probability_matrix(1.5, 1.5, 0.0, max_events=18))
        m_corr = outcome_marginals(joint_probability_matrix(1.0, 1.0, 0.5, max_events=18))

        self.assertIsInstance(m_indep, OutcomeMarginals)
        self.assertAlmostEqual(
            m_indep.p_x_greater + m_indep.p_equal + m_indep.p_y_greater, 1.0, places=12
        )
        self.assertAlmostEqual(
            m_corr.p_x_greater + m_corr.p_equal + m_corr.p_y_greater, 1.0, places=12
        )

        # Equal marginal rates imply symmetric win probabilities
        self.assertAlmostEqual(m_indep.p_x_greater, m_indep.p_y_greater, places=12)
        self.assertAlmostEqual(m_corr.p_x_greater, m_corr.p_y_greater, places=12)

        # Positive covariance (lam3 > 0) increases probability of draws (X == Y)
        self.assertGreater(m_corr.p_equal, m_indep.p_equal)

    def test_total_events_exceeds_independent_analytical(self) -> None:
        # When lam3 = 0, X + Y ~ Poisson(lam1 + lam2)
        l1, l2 = 1.4, 1.1
        matrix = joint_probability_matrix(l1, l2, 0.0, max_events=22)

        p_over_2_5 = total_events_exceeds(matrix, 2.5)
        expected = 1.0 - math.fsum(poisson_pmf(k, l1 + l2) for k in range(3))
        self.assertAlmostEqual(p_over_2_5, expected, places=9)

        # Integer threshold 2 also means strictly greater than 2 (i.e. >= 3)
        self.assertAlmostEqual(total_events_exceeds(matrix, 2), p_over_2_5, places=12)
        self.assertAlmostEqual(total_events_exceeds(matrix, -1.0), 1.0, places=12)
        self.assertEqual(total_events_exceeds(matrix, 44.0), 0.0)

    def test_invalid_matrix_and_threshold(self) -> None:
        with self.assertRaises(ValueError):
            joint_probability_matrix(1.0, 1.0, 0.0, max_events=-1)
        with self.assertRaises(ValueError):
            outcome_marginals([])
        with self.assertRaises(ValueError):
            outcome_marginals([[0.5, 0.5], [1.0]])  # ragged
        with self.assertRaises(ValueError):
            outcome_marginals([[0.5, -0.1], [0.3, 0.3]])
        with self.assertRaises(ValueError):
            total_events_exceeds([[1.0]], math.nan)


class TestEmpiricalBayesShrinkage(unittest.TestCase):
    """Tests for Gamma-Poisson empirical_bayes_shrinkage."""

    def test_exact_posterior_mean(self) -> None:
        # (1.5 * 10 + 25) / (10 + 10) = 40 / 20 = 2.0
        est = empirical_bayes_shrinkage(
            observed_events=25, exposure=10.0, prior_rate=1.5, prior_strength=10.0
        )
        self.assertAlmostEqual(est, 2.0, places=12)

    def test_converges_to_prior_when_exposure_near_zero(self) -> None:
        prior_rate = 1.35
        est_zero = empirical_bayes_shrinkage(
            observed_events=0, exposure=0.0, prior_rate=prior_rate, prior_strength=8.0
        )
        self.assertAlmostEqual(est_zero, prior_rate, places=12)

        est_tiny = empirical_bayes_shrinkage(
            observed_events=0, exposure=1e-6, prior_rate=prior_rate, prior_strength=8.0
        )
        self.assertAlmostEqual(est_tiny, prior_rate, places=6)

    def test_converges_to_observed_rate_when_exposure_large(self) -> None:
        observed_rate = 2.4
        exposure = 1_000_000.0
        observed_events = int(observed_rate * exposure)
        est = empirical_bayes_shrinkage(
            observed_events=observed_events,
            exposure=exposure,
            prior_rate=1.0,
            prior_strength=10.0,
        )
        self.assertAlmostEqual(est, observed_rate, places=4)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            empirical_bayes_shrinkage(-1, 5.0, 1.2, 10.0)
        with self.assertRaises(ValueError):
            empirical_bayes_shrinkage(5, -1.0, 1.2, 10.0)
        with self.assertRaises(ValueError):
            empirical_bayes_shrinkage(5, 5.0, -0.5, 10.0)
        with self.assertRaises(ValueError):
            empirical_bayes_shrinkage(5, 5.0, 1.2, -1.0)
        with self.assertRaises(ValueError):
            empirical_bayes_shrinkage(0, 0.0, 1.2, 0.0)


if __name__ == "__main__":
    unittest.main()
