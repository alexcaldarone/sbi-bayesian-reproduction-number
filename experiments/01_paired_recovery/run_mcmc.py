#!/usr/bin/env python3
"""Fit Table 2 or the four separate Figure 3 examples (--examples)."""

from pathlib import Path

from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
