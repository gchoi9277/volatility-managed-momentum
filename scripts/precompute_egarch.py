"""Fit the walk-forward EGARCH forecasts once and cache them in results/egarch_cache.

Usage: python scripts/precompute_egarch.py WML|SMB|HML [--refit]
Takes roughly 10 to 20 minutes per factor on a laptop.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vmm import data
from vmm.volatility import egarch_forecasts

factor = sys.argv[1]
daily = data.ff_momentum("daily") if factor == "WML" else data.ff3("daily")[factor]
s = egarch_forecasts(daily, factor, refit="--refit" in sys.argv)
print(factor, len(s), s.index.min().date(), s.index.max().date())
