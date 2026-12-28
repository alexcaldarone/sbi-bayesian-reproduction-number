#!/usr/bin/env python3
"""Fit the fixed-length reference to the shared inputs created by run.py prepare."""

from pathlib import Path

from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
