# Data

All files are public and unchanged from their sources. They are included so the analysis runs offline and gives the same numbers.

| File | Content | Source |
|---|---|---|
| `F-F_Momentum_Factor.csv`, `F-F_Momentum_Factor_daily.csv` | Momentum factor (UMD), monthly to Nov 2025 and daily to Dec 2025 | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) |
| `F-F_Research_Data_Factors.csv`, `F-F_Research_Data_Factors_daily.csv` | Market, size and value factors and the risk-free rate | Kenneth R. French Data Library |
| `m_m_pt_nyse_tot.txt`, `d_m_pt_nyse_tot.txt` | Momentum decile portfolios (NYSE breakpoints), monthly and daily, 1927 to March 2013 | Kent Daniel's data page for Daniel and Moskowitz (2016), "Momentum Crashes" |

The Daniel and Moskowitz files have one row per date and decile: date, decile (1 = losers, 10 = winners), return, market cap, number of firms. WML is decile 10 minus decile 1. They are used only for the replication tables (Part A). Everything that runs past 2011 uses the Fama-French momentum factor.

Rights to the data belong to the original providers. Please cite them if you reuse it.
