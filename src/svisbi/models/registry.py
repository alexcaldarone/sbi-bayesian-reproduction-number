from __future__ import annotations

from typing import Any, Mapping

from .epidemic import EpidemicRelaxedMultinomialModel
from .ssm import DelayedPoissonSSM, HawkesCountModel, PoissonARSSM


_REGISTRY = {
    EpidemicRelaxedMultinomialModel.name: EpidemicRelaxedMultinomialModel,
    PoissonARSSM.name: PoissonARSSM,
    DelayedPoissonSSM.name: DelayedPoissonSSM,
    HawkesCountModel.name: HawkesCountModel,
}


def list_models() -> list[str]:
    return sorted(_REGISTRY)


def get_model(config: Mapping[str, Any]):
    name = config.get("name")
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Available: {list_models()}")
    return _REGISTRY[name](config)

