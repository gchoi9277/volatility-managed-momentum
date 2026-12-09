"""Performance statistics for monthly return series."""
import numpy as np
import pandas as pd


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def perf_stats(r: pd.Series) -> pd.Series:
    """Annualized stats for a monthly excess-return series (decimals in, percent out)."""
    r = pd.Series(r).dropna()
    return pd.Series({
        "Start": r.index.min().strftime("%Y-%m"),
        "End": r.index.max().strftime("%Y-%m"),
        "Months": len(r),
        "Max (%)": r.max() * 100,
        "Min (%)": r.min() * 100,
        "Mean (%/yr)": r.mean() * 12 * 100,
        "SD (%/yr)": r.std(ddof=1) * np.sqrt(12) * 100,
        "Sharpe": r.mean() / r.std(ddof=1) * np.sqrt(12),
        "Skewness": r.skew(),
        "Excess kurtosis": r.kurt(),
        "Max drawdown (%)": max_drawdown(r) * 100,
    })


def stats_table(series: dict) -> pd.DataFrame:
    return pd.DataFrame({k: perf_stats(v) for k, v in series.items()}).T
