#!/usr/bin/env python3
"""Fit the 30 European country series prepared by run.py."""

from pathlib import Path

from sbi_bayesianreproductionnumber.evaluation.paper_mcmc import run

if __name__ == "__main__":
    run(Path(__file__).resolve().parent)
