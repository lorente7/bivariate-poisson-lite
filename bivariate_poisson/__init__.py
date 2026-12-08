"""bivariate-poisson-lite: Zero-dependency bivariate Poisson & empirical Bayes toolkit."""

from .core import (
    OutcomeMarginals,
    bivariate_poisson_pmf,
    empirical_bayes_shrinkage,
    joint_probability_matrix,
    outcome_marginals,
    poisson_pmf,
    total_events_exceeds,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "OutcomeMarginals",
    "poisson_pmf",
    "bivariate_poisson_pmf",
    "joint_probability_matrix",
    "outcome_marginals",
    "total_events_exceeds",
    "empirical_bayes_shrinkage",
]
