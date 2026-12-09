"""Volatility scaling of a monthly factor return."""
from typing import Optional

import pandas as pd


def scale(monthly: pd.Series, vol: pd.Series, target: float = 0.12,
          cap: Optional[float] = None) -> pd.DataFrame:
    """Scale next month's factor return by target / forecast volatility.

    `vol` is stamped with its formation month-end. Its date is moved forward by one
    calendar month before it is matched to returns, so the weight for month t only
    uses data up to the end of month t-1. No transaction costs.
    """
    w = (target / vol).rename("weight")
    w.index = w.index + pd.offsets.MonthEnd(1)
    if cap is not None:
        w = w.clip(upper=cap)
    df = pd.concat([monthly.rename("raw"), w], axis=1, join="inner").dropna()
    df["managed"] = df["weight"] * df["raw"]
    return df
