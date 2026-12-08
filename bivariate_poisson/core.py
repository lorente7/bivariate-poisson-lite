"""Core statistical functions for zero-dependency bivariate Poisson modeling."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

__all__ = [
    "OutcomeMarginals",
    "poisson_pmf",
    "bivariate_poisson_pmf",
    "joint_probability_matrix",
    "outcome_marginals",
    "total_events_exceeds",
    "empirical_bayes_shrinkage",
]


@dataclass(frozen=True)
class OutcomeMarginals:
    """Summary probabilities derived from a joint discrete probability matrix.

    Attributes:
        p_x_greater: Probability that X > Y.
        p_equal: Probability that X == Y.
        p_y_greater: Probability that Y > X.
    """

    p_x_greater: float
    p_equal: float
    p_y_greater: float


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")
    return value


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative real number, got {value!r}.")
    fval = float(value)
    if math.isnan(fval) or math.isinf(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}.")
    return fval


def _validate_matrix(matrix: Sequence[Sequence[float]]) -> tuple[int, int]:
    if not matrix:
        raise ValueError("matrix must be a non-empty 2D sequence.")
    n_rows = len(matrix)
    n_cols = len(matrix[0])
    if n_cols == 0:
        raise ValueError("matrix rows must be non-empty.")
    for r_idx, row in enumerate(matrix):
        if len(row) != n_cols:
            raise ValueError(
                f"matrix must be rectangular: row {r_idx} has length {len(row)}, expected {n_cols}."
            )
        for val in row:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"matrix entries must be real numbers, got {val!r}.")
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval) or fval < 0.0:
                raise ValueError(f"matrix entries must be finite non-negative numbers, got {val!r}.")
    return n_rows, n_cols


def _log_poisson_pmf_unchecked(k: int, lam: float) -> float:
    """Compute log P(K = k) for validated k >= 0 and lam >= 0.

    Returns -math.inf when the probability is exactly zero.
    """
    if lam == 0.0:
        return 0.0 if k == 0 else -math.inf
    return k * math.log(lam) - lam - math.lgamma(k + 1)


def _logsumexp(log_values: Sequence[float]) -> float:
    """Numerically stable log(sum(exp(x))) for a sequence of log-probabilities."""
    finite_vals = [v for v in log_values if not math.isinf(v)]
    if not finite_vals:
        return -math.inf
    max_val = max(finite_vals)
    return max_val + math.log(math.fsum(math.exp(v - max_val) for v in finite_vals))


def _log_bivariate_poisson_pmf_unchecked(
    x: int,
    y: int,
    lam1: float,
    lam2: float,
    lam3: float,
) -> float:
    """Compute log P(X = x, Y = y) via convolution of three independent Poissons."""
    limit = min(x, y)
    log_terms: list[float] = []
    for k in range(limit + 1):
        lp1 = _log_poisson_pmf_unchecked(x - k, lam1)
        if math.isinf(lp1):
            continue
        lp2 = _log_poisson_pmf_unchecked(y - k, lam2)
        if math.isinf(lp2):
            continue
        lp3 = _log_poisson_pmf_unchecked(k, lam3)
        if math.isinf(lp3):
            continue
        log_terms.append(lp1 + lp2 + lp3)
    return _logsumexp(log_terms)


def poisson_pmf(k: int, lam: float) -> float:
    """Compute the univariate Poisson probability mass function P(K = k).

    Uses log-space evaluation via ``math.lgamma`` to prevent floating-point
    overflow for large counts or rate parameters.

    Args:
        k: Non-negative integer event count.
        lam: Non-negative Poisson rate parameter (lambda >= 0).

    Returns:
        Probability P(K = k) in [0.0, 1.0].

    Raises:
        ValueError: If ``k`` is not a non-negative integer or ``lam`` is negative/non-finite.
    """
    k_val = _validate_non_negative_int(k, "k")
    lam_val = _validate_non_negative_float(lam, "lam")
    log_p = _log_poisson_pmf_unchecked(k_val, lam_val)
    return 0.0 if math.isinf(log_p) else math.exp(log_p)


def bivariate_poisson_pmf(
    x: int,
    y: int,
    lam1: float,
    lam2: float,
    lam3: float,
) -> float:
    """Compute the exact bivariate Poisson joint probability P(X = x, Y = y).

    Models ``X = Z1 + Z3`` and ``Y = Z2 + Z3`` where ``Z1 ~ Poisson(lam1)``,
    ``Z2 ~ Poisson(lam2)``, and ``Z3 ~ Poisson(lam3)`` are mutually independent.
    Under this formulation, ``E[X] = lam1 + lam3``, ``E[Y] = lam2 + lam3``,
    and ``Cov(X, Y) = lam3``.

    Args:
        x: Non-negative integer count for X.
        y: Non-negative integer count for Y.
        lam1: Non-negative idiosyncratic rate for X.
        lam2: Non-negative idiosyncratic rate for Y.
        lam3: Non-negative shared covariance rate parameter.

    Returns:
        Joint probability P(X = x, Y = y) in [0.0, 1.0].

    Raises:
        ValueError: If counts are invalid or any rate parameter is negative/non-finite.
    """
    x_val = _validate_non_negative_int(x, "x")
    y_val = _validate_non_negative_int(y, "y")
    l1 = _validate_non_negative_float(lam1, "lam1")
    l2 = _validate_non_negative_float(lam2, "lam2")
    l3 = _validate_non_negative_float(lam3, "lam3")

    log_p = _log_bivariate_poisson_pmf_unchecked(x_val, y_val, l1, l2, l3)
    return 0.0 if math.isinf(log_p) else math.exp(log_p)


def joint_probability_matrix(
    lam1: float,
    lam2: float,
    lam3: float = 0.0,
    max_events: int = 10,
) -> list[list[float]]:
    """Compute a normalized (max_events + 1) x (max_events + 1) joint probability grid.

    Each entry ``matrix[x][y]`` represents the truncated and renormalized joint
    probability ``P(X = x, Y = y)`` for ``0 <= x, y <= max_events``.

    Args:
        lam1: Non-negative idiosyncratic rate for X.
        lam2: Non-negative idiosyncratic rate for Y.
        lam3: Non-negative shared covariance rate parameter (default 0.0).
        max_events: Maximum event count N along each axis (default 10).

    Returns:
        A list of ``max_events + 1`` rows, each of length ``max_events + 1``,
        normalized so all entries sum to 1.0.

    Raises:
        ValueError: If any rate parameter is invalid or ``max_events`` is negative.
    """
    l1 = _validate_non_negative_float(lam1, "lam1")
    l2 = _validate_non_negative_float(lam2, "lam2")
    l3 = _validate_non_negative_float(lam3, "lam3")
    n = _validate_non_negative_int(max_events, "max_events")

    size = n + 1
    log_grid: list[list[float]] = [
        [_log_bivariate_poisson_pmf_unchecked(x, y, l1, l2, l3) for y in range(size)]
        for x in range(size)
    ]

    flat_logs = [lp for row in log_grid for lp in row]
    log_total = _logsumexp(flat_logs)
    if math.isinf(log_total):
        raise ValueError(
            "Truncated probability mass is zero for the given parameters and max_events."
        )

    return [
        [0.0 if math.isinf(lp) else math.exp(lp - log_total) for lp in row]
        for row in log_grid
    ]


def outcome_marginals(matrix: Sequence[Sequence[float]]) -> OutcomeMarginals:
    """Aggregate a joint probability matrix into X > Y, X == Y, and Y > X probabilities.

    Args:
        matrix: A rectangular 2D sequence of non-negative probabilities where
            ``matrix[x][y]`` corresponds to ``P(X = x, Y = y)``.

    Returns:
        An ``OutcomeMarginals`` instance containing ``p_x_greater``, ``p_equal``,
        and ``p_y_greater``.

    Raises:
        ValueError: If ``matrix`` is empty, ragged, or contains invalid entries.
    """
    n_rows, n_cols = _validate_matrix(matrix)

    x_greater_terms: list[float] = []
    equal_terms: list[float] = []
    y_greater_terms: list[float] = []

    for x in range(n_rows):
        row = matrix[x]
        for y in range(n_cols):
            val = float(row[y])
            if x > y:
                x_greater_terms.append(val)
            elif x == y:
                equal_terms.append(val)
            else:
                y_greater_terms.append(val)

    return OutcomeMarginals(
        p_x_greater=math.fsum(x_greater_terms),
        p_equal=math.fsum(equal_terms),
        p_y_greater=math.fsum(y_greater_terms),
    )


def total_events_exceeds(matrix: Sequence[Sequence[float]], threshold: float) -> float:
    """Compute P(X + Y > threshold) from a joint probability matrix.

    Args:
        matrix: A rectangular 2D sequence of non-negative probabilities where
            ``matrix[x][y]`` corresponds to ``P(X = x, Y = y)``.
        threshold: Real-valued cutoff (e.g., ``2.5`` for strictly more than 2 total events).

    Returns:
        Sum of probabilities for all cells satisfying ``x + y > threshold``.

    Raises:
        ValueError: If ``matrix`` is invalid or ``threshold`` is not a finite real number.
    """
    n_rows, n_cols = _validate_matrix(matrix)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError(f"threshold must be a real number, got {threshold!r}.")
    thresh = float(threshold)
    if math.isnan(thresh):
        raise ValueError("threshold must not be NaN.")

    terms = [
        float(matrix[x][y])
        for x in range(n_rows)
        for y in range(n_cols)
        if (x + y) > thresh
    ]
    return math.fsum(terms)


def empirical_bayes_shrinkage(
    observed_events: int,
    exposure: float,
    prior_rate: float,
    prior_strength: float,
) -> float:
    """Compute the Gamma-Poisson conjugate posterior mean rate estimate.

    Given a Gamma prior parameterized by mean ``prior_rate`` and pseudo-exposure
    ``prior_strength`` (so ``alpha = prior_rate * prior_strength`` and
    ``beta = prior_strength``), updates with ``observed_events`` over ``exposure``:

        posterior_rate = (prior_rate * prior_strength + observed_events) / (prior_strength + exposure)

    Args:
        observed_events: Non-negative integer count of observed events.
        exposure: Non-negative exposure (e.g., time, trials, matches).
        prior_rate: Non-negative prior mean event rate per unit exposure.
        prior_strength: Non-negative prior weight expressed in units of exposure.

    Returns:
        Stabilized posterior mean event rate.

    Raises:
        ValueError: If inputs are negative/non-finite or ``prior_strength + exposure == 0``.
    """
    k = _validate_non_negative_int(observed_events, "observed_events")
    exp = _validate_non_negative_float(exposure, "exposure")
    mu0 = _validate_non_negative_float(prior_rate, "prior_rate")
    m0 = _validate_non_negative_float(prior_strength, "prior_strength")

    denom = m0 + exp
    if denom == 0.0:
        raise ValueError("prior_strength + exposure must be strictly positive.")

    return (mu0 * m0 + k) / denom
