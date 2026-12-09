"""Volatility forecasts used to scale factor exposure.

Convention used everywhere in this repo: a forecast is stamped with the calendar
month-end of the month whose data it uses (the "formation month"). It is only ever
applied to the return of the following month (see strategy.scale).
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parents[2] / "results" / "egarch_cache"


def _to_month_end(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.to_period("M").to_timestamp(how="end").normalize()


def realized_vol(daily: pd.Series, window: int = 126, downside: bool = False) -> pd.Series:
    """Annualized realized volatility over the last `window` trading days, sampled at each month-end.

    Uses the sum of squared daily returns (no demeaning), as in Barroso and Santa-Clara (2015).
    With downside=True only negative returns count (semivariance).
    """
    r = daily.clip(upper=0) if downside else daily
    var = (r ** 2).rolling(window, min_periods=window).mean() * 252
    vol = np.sqrt(var).groupby(_to_month_end(daily.index)).last()
    vol.index.name = "formation_month"
    return vol.dropna().rename("vol")


def egarch_forecasts(daily: pd.Series, name: str, min_obs: int = 756, refit: bool = False) -> pd.Series:
    """Walk-forward EGARCH(1,1) volatility forecasts with Student-t errors.

    At the last trading day of each month the model is re-estimated on all daily returns
    available up to that day (expanding window, at least `min_obs` days) and the
    one-day-ahead variance forecast is annualized. Results are cached because the full
    sample needs roughly 1,200 model fits.
    """
    from arch import arch_model

    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"egarch_{name}_{daily.index.min():%Y%m%d}_{daily.index.max():%Y%m%d}.csv"
    if path.exists() and not refit:
        s = pd.read_csv(path, index_col=0, parse_dates=True)["vol"]
        s.index.name = "formation_month"
        return s

    daily = daily.dropna()
    last_days = daily.groupby(_to_month_end(daily.index)).apply(lambda x: x.index.max())
    out = {}
    for month_end, last_day in last_days.items():
        y = daily.loc[:last_day] * 100  # percent units help the optimizer
        if len(y) < min_obs:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(y, mean="Zero", vol="EGARCH", p=1, o=1, q=1,
                             dist="t", rescale=False).fit(disp="off")
        var_1d = res.forecast(horizon=1, reindex=False).variance.iloc[-1, 0]
        out[month_end] = np.sqrt(var_1d) / 100 * np.sqrt(252)
    s = pd.Series(out, name="vol")
    s.index.name = "formation_month"
    s.to_csv(path)
    return s


def egarch_full_sample_fit(daily: pd.Series):
    """Single EGARCH fit on a whole sample, for parameter estimates and diagnostics only."""
    from arch import arch_model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return arch_model(daily.dropna() * 100, mean="Zero", vol="EGARCH", p=1, o=1, q=1,
                          dist="t", rescale=False).fit(disp="off")
