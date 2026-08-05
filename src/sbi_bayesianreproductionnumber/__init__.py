"""Paper-faithful SBI for epidemic reproduction-number inference."""

__version__ = "0.2.0"

from .posterior import (
    BayesFlowEstimator,
    ConditionalFlowMatchingPosterior,
    evaluate_posterior,
    load_posterior,
)
from .simulation import simulate_epidemics
from .types import EpidemicBatch, EpidemicConfig, EvaluationResult, PosteriorSamples

__all__ = [
    "BayesFlowEstimator",
    "ConditionalFlowMatchingPosterior",
    "EpidemicBatch",
    "EpidemicConfig",
    "EvaluationResult",
    "PosteriorSamples",
    "evaluate_posterior",
    "load_posterior",
    "simulate_epidemics",
    "__version__",
]
