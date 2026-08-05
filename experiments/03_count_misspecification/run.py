#!/usr/bin/env python3
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments._runner import run_experiment
run_experiment(Path(__file__).parent)
