# bivariate-poisson-lite

A lightweight, **zero-dependency** Python 3.10+ statistical library for discrete bivariate event modeling, joint probability matrix computation, and Gamma-Poisson empirical Bayes rate shrinkage.

## Motivation

Standard Python statistical workflows often pull in hundreds of megabytes of compiled scientific dependencies (`numpy`, `scipy`) just to evaluate discrete probability distributions or perform simple conjugate Bayesian shrinkage. In **serverless functions** (AWS Lambda, Cloud Functions, Cloudflare Python Workers), **edge runtimes**, **minimal Docker images**, and **embedded analytics pipelines**, cold-start latency and package size matter.

`bivariate-poisson-lite` implements numerically stable, exact bivariate Poisson computations and empirical Bayes rate estimation using **only the Python standard library** (`math`, `dataclasses`, `typing`). All factorial and PMF calculations are evaluated in log-space via `math.lgamma` and log-sum-exp to prevent floating-point overflow on large counts or rate parameters.

## Mathematical Formulation

### 1. Univariate Poisson PMF

For count $k \in \mathbb{Z}_{\ge 0}$ and rate $\lambda \ge 0$, evaluated in log-space:

$$\log P(K = k) = k \ln \lambda - \lambda - \ln \Gamma(k + 1)$$

### 2. Bivariate Poisson Distribution

Let $Z_1 \sim \text{Poisson}(\lambda_1)$, $Z_2 \sim \text{Poisson}(\lambda_2)$, and $Z_3 \sim \text{Poisson}(\lambda_3)$ be mutually independent random variables. Defining:

$$X = Z_1 + Z_3, \qquad Y = Z_2 + Z_3$$

yields marginal distributions $X \sim \text{Poisson}(\lambda_1 + \lambda_3)$ and $Y \sim \text{Poisson}(\lambda_2 + \lambda_3)$ with covariance $\text{Cov}(X, Y) = \lambda_3 \ge 0$. The exact joint PMF is computed via log-space convolution:

$$P(X = x, Y = y) = \sum_{k=0}^{\min(x, y)} P(Z_1 = x - k)\, P(Z_2 = y - k)\, P(Z_3 = k)$$

When $\lambda_3 = 0$, $X$ and $Y$ are independent and the joint PMF reduces to $P(X=x)P(Y=y)$.

### 3. Gamma-Poisson Empirical Bayes Shrinkage

Given a Gamma prior with mean $\mu_0$ (`prior_rate`) and pseudo-exposure $m_0$ (`prior_strength`), so $\alpha_0 = \mu_0 m_0$ and $\beta_0 = m_0$, observing $k$ events over exposure $E$ yields the conjugate posterior mean:

$$\hat{\lambda} = \frac{\mu_0 m_0 + k}{m_0 + E}$$

When $E \to 0$, $\hat{\lambda} \to \mu_0$ (shrinks toward the prior); when $E \to \infty$, $\hat{\lambda} \to k / E$ (converges to the observed maximum-likelihood rate).

## Installation

Install locally in editable mode (Python 3.10+ required, zero runtime dependencies):

```bash
pip install -e .
```

## Quickstart

```python
from bivariate_poisson import (
    bivariate_poisson_pmf,
    empirical_bayes_shrinkage,
    joint_probability_matrix,
    outcome_marginals,
    total_events_exceeds,
)

# 1. Stabilize noisy small-sample event rates with empirical Bayes shrinkage
rate_x = empirical_bayes_shrinkage(
    observed_events=9, exposure=5.0, prior_rate=1.4, prior_strength=10.0
)
rate_y = empirical_bayes_shrinkage(
    observed_events=5, exposure=5.0, prior_rate=1.2, prior_strength=10.0
)

# 2. Build a normalized joint probability grid with positive covariance (lam3 = 0.25)
lam3 = 0.25
matrix = joint_probability_matrix(
    lam1=rate_x - lam3,
    lam2=rate_y - lam3,
    lam3=lam3,
    max_events=10,
)

# 3. Extract outcome marginals and total-event tail probabilities
marginals = outcome_marginals(matrix)
p_over_2_5 = total_events_exceeds(matrix, threshold=2.5)

print(f"P(X > Y)  = {marginals.p_x_greater:.4f}")
print(f"P(X == Y) = {marginals.p_equal:.4f}")
print(f"P(Y > X)  = {marginals.p_y_greater:.4f}")
print(f"P(X + Y > 2.5) = {p_over_2_5:.4f}")
print(f"Exact P(X=2, Y=1) = {bivariate_poisson_pmf(2, 1, rate_x - lam3, rate_y - lam3, lam3):.4f}")
```

## API Reference

| Symbol | Signature | Description |
| --- | --- | --- |
| `poisson_pmf` | `(k: int, lam: float) -> float` | Log-space numerically stable univariate Poisson PMF $P(K = k)$. |
| `bivariate_poisson_pmf` | `(x: int, y: int, lam1: float, lam2: float, lam3: float) -> float` | Exact bivariate Poisson joint probability $P(X = x, Y = y)$ with shared covariance rate $\lambda_3$. |
| `joint_probability_matrix` | `(lam1: float, lam2: float, lam3: float = 0.0, max_events: int = 10) -> list[list[float]]` | Normalized $(N+1) \times (N+1)$ joint probability grid truncated at `max_events`. |
| `outcome_marginals` | `(matrix: Sequence[Sequence[float]]) -> OutcomeMarginals` | Returns frozen dataclass with `p_x_greater`, `p_equal`, and `p_y_greater`. |
| `total_events_exceeds` | `(matrix: Sequence[Sequence[float]], threshold: float) -> float` | Computes $P(X + Y > \text{threshold})$ from a joint probability matrix. |
| `empirical_bayes_shrinkage` | `(observed_events: int, exposure: float, prior_rate: float, prior_strength: float) -> float` | Gamma-Poisson conjugate posterior mean estimator. |

All functions strictly validate inputs and raise `ValueError` on negative counts, negative or non-finite rates, or malformed probability matrices.

## Running Tests

Run the built-in `unittest` suite with no external test runner required:

```bash
python -m unittest discover -v
```

## License

MIT License — Copyright (c) 2026 Diego Lorente. See [LICENSE](LICENSE) for details.
