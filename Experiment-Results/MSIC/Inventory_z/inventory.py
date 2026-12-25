"""Compatibility import for the T20 offline audit. The project owns the only policy implementation."""
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / 'GenSO' / 'run.py').is_file())))
from GenSO.problems.msic.msic import MSIC
from GenSO.methods.LPBS_v2.individual import Individual
DATA=Path(__file__).resolve().parents[1]/'00_Data'
