"""Loaders for the raw data files in data/raw.

All returns are converted to decimals (0.01 = 1%). Monthly series are indexed by
calendar month-end dates. Daily series are indexed by trading dates.
"""
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"


def _read_french_csv(path: Path, freq: str) -> pd.DataFrame:
    """Read a Kenneth French Data Library CSV and keep only the requested frequency block."""
    lines = path.read_text().splitlines()
    header_idx = next(i for i, line in enumerate(lines) if line.lstrip().startswith(","))
    df = pd.read_csv(path, skiprows=header_idx, index_col=0)
    df.columns = [c.strip() for c in df.columns]
    df.index = df.index.astype(str).str.strip()
    n = 8 if freq == "daily" else 6
    df = df[df.index.str.fullmatch(rf"\d{{{n}}}")]  # drops annual rows, notes, blank lines
    if freq == "daily":
        df.index = pd.to_datetime(df.index, format="%Y%m%d")
    else:
        df.index = pd.to_datetime(df.index, format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.apply(pd.to_numeric, errors="coerce").dropna() / 100.0
    df.index.name = "date"
    return df


def ff_momentum(freq: str = "monthly") -> pd.Series:
    """Fama-French momentum factor (UMD / WML) from the Kenneth French library."""
    name = "F-F_Momentum_Factor_daily.csv" if freq == "daily" else "F-F_Momentum_Factor.csv"
    df = _read_french_csv(RAW / name, freq)
    return df.iloc[:, 0].rename("WML")


def ff3(freq: str = "monthly") -> pd.DataFrame:
    """Fama-French three factors plus the risk-free rate."""
    name = "F-F_Research_Data_Factors_daily.csv" if freq == "daily" else "F-F_Research_Data_Factors.csv"
    df = _read_french_csv(RAW / name, freq)
    return df.rename(columns={"Mkt-RF": "RMRF"})


def dm_wml(freq: str = "monthly") -> pd.Series:
    """Winners minus losers built from Daniel and Moskowitz (2016) NYSE decile portfolios.

    WML = decile 10 return minus decile 1 return. This is the construction used for
    the replication tables.
    """
    name = "d_m_pt_nyse_tot.txt" if freq == "daily" else "m_m_pt_nyse_tot.txt"
    df = pd.read_csv(RAW / name, sep=r"\s+", header=None,
                     names=["date", "decile", "ret", "mktcap", "count"], na_values=".")
    wide = df.pivot(index="date", columns="decile", values="ret")
    wml = (wide[10] - wide[1]).rename("WML")
    wml.index = pd.to_datetime(wml.index.astype(str), format="%Y%m%d")
    if freq == "monthly":
        wml.index = wml.index + pd.offsets.MonthEnd(0)
    wml.index.name = "date"
    return wml.dropna()
