"""Named intervention scenarios shared by intervention experiments.

Keeping the scenario catalogue in a dependency-free module is intentional: the
MCMC preparation stage only needs the deterministic intervention definitions and
must not import the training/SBI stack (which is expensive and may not be
installed on a data-preparation node).
"""

from __future__ import annotations


# Two scenario families:
#   type="scripted"        -> deterministic L (used by the original OOD script)
#   type="ou_intervention" -> stochastic OU L with an intervention-specific mean.
SCENARIOS: dict[str, dict] = {
    "S1": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 1.6, "post_value": 0.7, "change_day": 50},
           "change_day": 50, "direction": "down"},
    "S2": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 1.6, "post_value": 0.7, "change_day": 85},
           "change_day": 85, "direction": "down"},
    "S3": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 0.8, "post_value": 1.6, "change_day": 50},
           "change_day": 50, "direction": "up"},
    "S4": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 2.0, "post_value": 1.2, "change_day": 50},
           "change_day": 50, "direction": "down"},
    "S5": {"type": "scripted", "kind": "pulse",
           "params": {"base": 1.0, "spike": 2.5, "start_day": 45, "width": 10, "shape": "rect"},
           "change_day": 45, "direction": "pulse"},
    "S6": {"type": "scripted", "kind": "piecewise",
           "params": {"segments": [{"start": 0, "value": 0.9}, {"start": 18, "value": 1.3},
                                   {"start": 36, "value": 1.7}, {"start": 55, "value": 0.75}]},
           "change_day": 55, "direction": "down"},
    "O1": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 6, "direction": "down"},
    "O2": {"type": "ou_intervention", "mode": "transient",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 6, "hold": 14, "decay": 14,
           "direction": "down"},
    "O3": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 3, "direction": "down"},
    "O4": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 1, "direction": "down"},
    "O5": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.6, "R_post": 0.5, "change_day": 50, "ramp": 1, "direction": "down"},
    "O6": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 2.0, "R_post": 0.4, "change_day": 50, "ramp": 1, "direction": "down"},
    "O7": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 2.5, "R_post": 0.35, "change_day": 50, "ramp": 1, "direction": "down"},
    "O8": {"type": "ou_intervention", "mode": "transient",
           "R_pre": 2.0, "R_post": 0.5, "change_day": 50, "ramp": 1, "hold": 10, "decay": 3,
           "direction": "down"},
}


__all__ = ["SCENARIOS"]
