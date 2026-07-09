---
name: project-variable-length-requirement
description: Variable-length time-series inference is a core thesis requirement; the FM (L,I) model is the vehicle for it
metadata:
  type: project
---

The user stated that supporting varying-length observed time series is "a very important requirement." The variable-length-native model is `LIFlowMatchingPosterior` (`src/sbi_bayesianreproductionnumber/models/sbi/flow_matching_li.py`), trained by `scripts/train_flow_matching_ou_li.py` with `simulate_variable_li_set(min_T=60, max_T=140)`.

**Why:** The older fixed-length path (`JointLISequenceEstimator`, sbi SNPE over flat 254-dim theta) is locked to `N_DYN=127` and cannot do variable length. The FM model's whole justification is variable-length support, so the thesis needs *evidence* it does this well (calibration/sharpness as a function of T), not just "the architecture accepts it."

**How to apply:** When designing length experiments, always tie back to the SNPE-vs-FM comparison at the one length SNPE can handle (T=100) as the controlled baseline, and frame length experiments as interpolation (within [60,140]) vs extrapolation (T<60, T>140). See [[reference-fm-positional-encoding]] and [[project-evaluate-pools-across-t]].
