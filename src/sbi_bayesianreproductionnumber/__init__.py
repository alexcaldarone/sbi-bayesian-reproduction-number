"""Paper-faithful SBI for epidemic reproduction-number inference."""

__version__ = "0.2.0"

from .posterior import (
    BayesFlowEstimator,
    ConditionalFlowMatchingPosterior,
    evaluate_posterior,
    load_posterior,
)
from .simulation import (
    simulate_epidemics,
    simulate_variable_length_epidemics,
    variable_length_simulation_quality,
)
from .types import (
    EpidemicBatch,
    EpidemicConfig,
    EpidemicTrajectory,
    EvaluationResult,
    PosteriorSamples,
)

__all__ = [
    "BayesFlowEstimator",
    "ConditionalFlowMatchingPosterior",
    "EpidemicBatch",
    "EpidemicConfig",
    "EpidemicTrajectory",
    "EvaluationResult",
    "PosteriorSamples",
    "evaluate_posterior",
    "load_posterior",
    "simulate_epidemics",
    "simulate_variable_length_epidemics",
    "variable_length_simulation_quality",
    "__version__",
]
