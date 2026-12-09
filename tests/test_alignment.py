"""Checks that volatility forecasts never use data from the month they are applied to."""
import numpy as np
import pandas as pd

from vmm.strategy import scale
from vmm.volatility import realized_vol


def test_weight_uses_previous_month_only():
    # Month-ends that are not trading days (e.g. 2021-01-31 is a Sunday) were the
    # source of the original look-ahead bug.
    vol = pd.Series([0.10, 0.20, 0.40],
                    index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31"]))
    monthly = pd.Series([0.01, 0.02, 0.03, 0.04],
                        index=pd.to_datetime(["2021-01-31", "2021-02-28", "2021-03-31", "2021-04-30"]))
    out = scale(monthly, vol, target=0.12)
    assert list(out.index.strftime("%Y-%m")) == ["2021-02", "2021-03", "2021-04"]
    assert np.allclose(out["weight"], [1.2, 0.6, 0.3])


def test_realized_vol_is_stamped_with_calendar_month_end():
    days = pd.bdate_range("2021-01-01", "2021-03-31")  # Jan 29 is the last business day of Jan
    daily = pd.Series(0.01, index=days)
    vol = realized_vol(daily, window=5)
    assert pd.Timestamp("2021-01-31") in vol.index
    assert pd.Timestamp("2021-01-29") not in vol.index
    assert np.isclose(vol.iloc[0], 0.01 * np.sqrt(252))


def test_future_shock_does_not_change_past_weights():
    days = pd.bdate_range("2020-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    daily = pd.Series(rng.normal(0, 0.01, len(days)), index=days)
    monthly = daily.groupby(daily.index.to_period("M").to_timestamp(how="end").normalize()).sum()
    base = scale(monthly, realized_vol(daily, window=21))
    shocked_daily = daily.copy()
    shocked_daily.loc["2020-09-01":] *= 10  # crash starting in September
    shocked = scale(monthly, realized_vol(shocked_daily, window=21))
    # Weights through September only use data through August, so they must not move.
    assert np.allclose(base.loc[:"2020-09-30", "weight"], shocked.loc[:"2020-09-30", "weight"])
    assert not np.isclose(base.loc["2020-10-31", "weight"], shocked.loc["2020-10-31", "weight"])
