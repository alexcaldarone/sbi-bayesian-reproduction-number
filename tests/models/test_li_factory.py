from sbi_bayesianreproductionnumber.models.sbi import LIFlow, TransformerLIFlow
from sbi_bayesianreproductionnumber.models.sbi.li_factory import (
    build_li_flow,
    li_ctor_from_config,
)


def test_li_factory_builds_baseline_flow():
    method, ctor = li_ctor_from_config({
        "method": "li_flow",
        "lstm_hidden": 8,
        "gru_hidden": 9,
    })
    model = build_li_flow(method, ctor)
    assert method == "li_flow"
    assert ctor["lstm_hidden"] == 8
    assert ctor["gru_hidden"] == 9
    assert isinstance(model, LIFlow)


def test_li_factory_builds_transformer_flow():
    method, ctor = li_ctor_from_config({
        "method": "li_transformer_flow",
        "d_model": 16,
        "n_heads": 4,
        "n_encoder_layers": 1,
        "n_cross_layers": 1,
        "dim_feedforward": 32,
        "dropout": 0.0,
        "use_delay_bias": False,
        "gru_hidden": 8,
    })
    model = build_li_flow(method, ctor)
    assert method == "li_transformer_flow"
    assert ctor["d_model"] == 16
    assert ctor["use_delay_bias"] is False
    assert isinstance(model, TransformerLIFlow)


def test_li_ctor_from_config_carries_rolling_geometry():
    method, ctor = li_ctor_from_config({
        "method": "li_transformer_flow",
        "observation_length": 42,
        "k_m": 28,
        "n_dyn": 69,
    })
    assert method == "li_transformer_flow"
    assert ctor["observation_length"] == 42
    assert ctor["k_m"] == 28
    assert ctor["n_dyn"] == 69
