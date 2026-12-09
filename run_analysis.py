"""Rebuild every table and figure in the README from the raw data.

Usage:
    python run_analysis.py            # uses cached EGARCH forecasts if present
    python run_analysis.py --refit    # re-estimates all walk-forward EGARCH models (slow)

Outputs go to results/tables/*.md, results/summary.md and figures/*.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from vmm import data  # noqa: E402
from vmm.metrics import perf_stats, stats_table  # noqa: E402
from vmm.strategy import scale  # noqa: E402
from vmm.volatility import egarch_forecasts, egarch_full_sample_fit, realized_vol  # noqa: E402

REFIT = "--refit" in sys.argv
TABLES, FIGS = ROOT / "results" / "tables", ROOT / "figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)
TARGET = 0.12
PAPER_SAMPLE = ("1927-03-01", "2011-12-31")   # Barroso and Santa-Clara (2015) sample
COMMON = ("1930-01-01", "2011-12-31")         # first months where every forecast exists
POST = ("2012-01-01", "2025-11-30")           # after the paper's sample, to the end of the data
summary = []


def save(df: pd.DataFrame, name: str, title: str, note: str = "", digits: int = 2):
    md = df.round(digits).to_markdown()
    (TABLES / f"{name}.md").write_text(f"### {title}\n\n{md}\n\n{note}\n")
    summary.append(f"### {title}\n\n{md}\n\n{note}\n")
    print(f"\n== {title}\n{df.round(digits).to_string()}")


# ---------------------------------------------------------------- data
dm_m, dm_d = data.dm_wml("monthly"), data.dm_wml("daily")
ff_m, ff_d = data.ff3("monthly"), data.ff3("daily")
mom_m, mom_d = data.ff_momentum("monthly"), data.ff_momentum("daily")

# ================================================================ PART A: replication
a = PAPER_SAMPLE
t1 = pd.concat([ff_m[["RMRF", "SMB", "HML"]], dm_m], axis=1).loc[a[0]:a[1]].dropna()
save(stats_table({c: t1[c] for c in t1.columns}),
     "a1_descriptive_stats", "A1. Descriptive statistics, 1927:03 to 2011:12",
     "Paper (Table 1) for WML: mean 14.46, SD 27.53, Sharpe 0.53, min -78.96, skewness -2.47, "
     "excess kurtosis 18.24. WML here is decile 10 minus decile 1 from Daniel and Moskowitz data.")

X = sm.add_constant(t1[["RMRF", "SMB", "HML"]] * 100)
ols = sm.OLS(t1["WML"] * 100, X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
save(pd.DataFrame({"coef": ols.params, "t-stat (HAC, 12 lags)": ols.tvalues}),
     "a2_ff3_regression", "A2. WML regressed on Fama-French 3 factors (monthly %, 1927:03 to 2011:12)",
     f"R-squared {ols.rsquared:.3f}. The constant is the monthly alpha in percent.", 3)

# Volatility predictability: AR(1) on monthly realized variance, in and out of sample
rv_daily = pd.concat([ff_d[["RMRF", "SMB", "HML"]], dm_d], axis=1, join="inner")
rv = (rv_daily ** 2).groupby(rv_daily.index.to_period("M").to_timestamp(how="end").normalize()).sum()


def ar1_row(s: pd.Series, start: str, end: str, burn: int = 240) -> pd.Series:
    s = s.loc[start:end].dropna()
    df = pd.concat([s, s.shift(1)], axis=1, keys=["y", "x"]).dropna()
    fit = sm.OLS(df["y"], sm.add_constant(df["x"])).fit()
    err_m, err_b = [], []
    for t in range(burn, len(s)):  # expanding window, benchmark = historical mean
        tr = s.iloc[:t]
        d = pd.concat([tr, tr.shift(1)], axis=1, keys=["y", "x"]).dropna()
        f = sm.OLS(d["y"], sm.add_constant(d["x"])).fit()
        err_m.append(s.iloc[t] - (f.params["const"] + f.params["x"] * s.iloc[t - 1]))
        err_b.append(s.iloc[t] - tr.mean())
    vol = np.sqrt(s * 12) * 100
    return pd.Series({"rho": fit.params["x"], "t(rho)": fit.tvalues["x"], "R2 (%)": fit.rsquared * 100,
                      "OOS R2 (%)": (1 - np.sum(np.square(err_m)) / np.sum(np.square(err_b))) * 100,
                      "Mean vol (%/yr)": vol.mean(), "SD of vol": vol.std()})


panel_a = pd.DataFrame({f: ar1_row(rv[f], *a) for f in ["RMRF", "WML"]}).T
panel_b = pd.DataFrame({f: ar1_row(rv[f], "1963-07-01", a[1]) for f in ["RMRF", "SMB", "HML", "WML"]}).T
save(panel_a, "a3_vol_predictability_1927", "A3a. AR(1) of monthly realized variance, 1927:03 to 2011:12",
     "OOS R2 uses an expanding window with a 240-month start and the historical mean as benchmark.")
save(panel_b, "a3_vol_predictability_1963", "A3b. AR(1) of monthly realized variance, 1963:07 to 2011:12")

rep = scale(dm_m, realized_vol(dm_d, 126), TARGET).loc[a[0]:a[1]]
save(stats_table({"WML": rep["raw"], "WML* (6-month realized vol, 12% target)": rep["managed"]}),
     "a4_risk_managed_momentum", "A4. Risk-managed momentum, replication of Table 3",
     "Paper (Table 3): WML* mean 16.50, SD 16.95, Sharpe 0.97, min -28.40. Same months for both rows.")

# Lookback robustness on the Fama-French momentum factor
look = {}
for w in [21, 63, 126, 252, 504]:
    s = scale(mom_m, realized_vol(mom_d, w), TARGET).loc[COMMON[0]:COMMON[1]]
    look[f"{w} days"] = perf_stats(s["managed"])[["Sharpe", "Max drawdown (%)"]]
look_df = pd.DataFrame(look).T.astype(float)
look_df.loc["Unmanaged WML"] = perf_stats(mom_m.loc[COMMON[0]:COMMON[1]])[["Sharpe", "Max drawdown (%)"]].astype(float)
save(look_df, "a5_lookback_robustness", "A5. Sensitivity to the realized-vol lookback window (1930:01 to 2011:12)")

# Semivariance extension (Dobrynskaya 2020): scale by downside volatility only
semi = pd.concat({
    "WML": rep["raw"],
    "WML* total vol, 12% target, no cap": rep["managed"],
    "WML* total vol, 12% target, 2x cap": scale(dm_m, realized_vol(dm_d, 126), TARGET, cap=2.0)["managed"],
    "WML* downside vol, 9% target, 2x cap": scale(dm_m, realized_vol(dm_d, 126, downside=True), 0.09, cap=2.0)["managed"],
}, axis=1).loc[a[0]:a[1]].dropna()
save(stats_table({c: semi[c] for c in semi.columns}), "a6_semivariance",
     "A6. Extension: scaling by downside (semi) volatility",
     "Downside target set lower (9%) so average leverage is comparable. Same months for all rows.")

# ================================================================ PART B: EGARCH extension
roll_vol = realized_vol(mom_d, 126)
eg_vol = egarch_forecasts(mom_d, "WML", refit=REFIT)
roll = scale(mom_m, roll_vol, TARGET)
eg = scale(mom_m, eg_vol, TARGET)
both = pd.concat({"WML": roll["raw"], "Rolling vol WML*": roll["managed"], "EGARCH WML*": eg["managed"],
                  "w_roll": roll["weight"], "w_eg": eg["weight"]}, axis=1).dropna()

main = both.loc[COMMON[0]:COMMON[1]]
t_main = stats_table({c: main[c] for c in ["WML", "Rolling vol WML*", "EGARCH WML*"]})
t_main["Max weight"] = [1.0, main["w_roll"].max(), main["w_eg"].max()]
save(t_main, "b1_egarch_vs_rolling", "B1. Unmanaged vs rolling-vol vs EGARCH scaling, 1930:01 to 2011:12",
     "Fama-French momentum factor. Same months for all rows. 12% target, no leverage cap, no transaction costs.")

post = both.loc[POST[0]:POST[1]]
t_post = stats_table({c: post[c] for c in ["WML", "Rolling vol WML*", "EGARCH WML*"]})
save(t_post, "b2_post_publication", "B2. After the paper's sample, 2012:01 to 2025:11",
     "Same walk-forward models, no re-tuning. This period was not used for any design choice.")

# Forecast accuracy against the next month's realized volatility
month_key = mom_d.index.to_period("M").to_timestamp(how="end").normalize()
realized_next = np.sqrt((mom_d ** 2).groupby(month_key).mean() * 252)
fc = pd.concat({"realized": realized_next,
                "Rolling 126d": roll_vol.set_axis(roll_vol.index + pd.offsets.MonthEnd(1)),
                "EGARCH": eg_vol.set_axis(eg_vol.index + pd.offsets.MonthEnd(1))}, axis=1).dropna()
acc = {}
for label, (s, e) in {"1930-2011": COMMON, "2012-2025": ("2012-01-01", "2025-12-31")}.items():
    sub = fc.loc[s:e]
    for m in ["Rolling 126d", "EGARCH"]:
        err = sub[m] - sub["realized"]
        acc[(label, m)] = {"RMSE (vol pts)": np.sqrt((err ** 2).mean()) * 100,
                           "MAE (vol pts)": err.abs().mean() * 100,
                           "Corr with realized": sub[m].corr(sub["realized"])}
save(pd.DataFrame(acc).T, "b3_forecast_accuracy",
     "B3. How well each forecast predicts next month's realized volatility",
     "Realized vol = annualized root mean square of daily momentum returns within the month.", 3)

sens = {}
for tv in [0.08, 0.10, 0.12, 0.15]:
    s = scale(mom_m, eg_vol, tv, cap=2.0).loc[COMMON[0]:COMMON[1]]
    sens[f"{tv:.0%}"] = perf_stats(s["managed"])[["Mean (%/yr)", "SD (%/yr)", "Sharpe", "Max drawdown (%)"]]
    sens[f"{tv:.0%}"]["Months at 2x cap"] = int((s["weight"] >= 2.0).sum())
save(pd.DataFrame(sens).T.astype(float), "b4_target_vol",
     "B4. EGARCH WML* by target volatility with a 2x leverage cap (1930:01 to 2011:12)",
     "Without a cap the target only rescales returns and Sharpe would not move. The cap is what makes the target matter.")

uni = {}
for f in ["SMB", "HML"]:
    r = scale(ff_m[f], realized_vol(ff_d[f], 126), TARGET)
    e = scale(ff_m[f], egarch_forecasts(ff_d[f], f, refit=REFIT), TARGET)
    u = pd.concat({"raw": r["raw"], "roll": r["managed"], "eg": e["managed"]}, axis=1).dropna().loc[COMMON[0]:COMMON[1]]
    uni[f] = {"Unmanaged": perf_stats(u["raw"])["Sharpe"], "Rolling vol": perf_stats(u["roll"])["Sharpe"],
              "EGARCH": perf_stats(u["eg"])["Sharpe"]}
uni["WML"] = {"Unmanaged": t_main.loc["WML", "Sharpe"], "Rolling vol": t_main.loc["Rolling vol WML*", "Sharpe"],
              "EGARCH": t_main.loc["EGARCH WML*", "Sharpe"]}
save(pd.DataFrame(uni).T.astype(float), "b5_other_factors", "B5. Sharpe ratios when the same scaling is applied to size and value (1930:01 to 2011:12)")

fit = egarch_full_sample_fit(mom_d.loc[a[0]:a[1]])
params = pd.DataFrame({"estimate": fit.params, "t-stat": fit.tvalues})
lb = pd.concat({"std. residuals": acorr_ljungbox(fit.std_resid.dropna(), lags=[10, 20]),
                "squared std. residuals": acorr_ljungbox(fit.std_resid.dropna() ** 2, lags=[10, 20])})
save(params, "b6_egarch_params", "B6. EGARCH(1,1) with t errors, one fit on daily WML 1927:03 to 2011:12",
     "gamma[1] is the asymmetry term. A negative value means negative shocks raise volatility more than positive ones.", 3)
save(lb, "b7_ljung_box", "B7. Ljung-Box tests on the EGARCH residuals", "", 3)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"figure.dpi": 130, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                     "axes.spines.right": False})
colors = {"WML": "#9a9a9a", "Rolling vol WML*": "#1f5fa8", "EGARCH WML*": "#d1495b"}

fig, ax = plt.subplots(figsize=(9, 4.5))
for c in colors:
    ax.plot((1 + main[c]).cumprod(), label=c, color=colors[c], lw=1.6 if c != "WML" else 1.2)
ax.set_yscale("log")
ax.set_title("Growth of $1, 1930 to 2011 (log scale)", loc="left")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "wealth_1930_2011.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.5))
for c in colors:
    ax.plot((1 + post[c]).cumprod(), label=c, color=colors[c], lw=1.6 if c != "WML" else 1.2)
ax.set_title("Growth of $1 after the paper's sample, 2012 to 2025", loc="left")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "wealth_2012_2025.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(main["w_roll"], label="Rolling vol weight", color=colors["Rolling vol WML*"], lw=1)
ax.plot(main["w_eg"], label="EGARCH weight", color=colors["EGARCH WML*"], lw=1, alpha=0.8)
ax.axhline(1, color="black", lw=0.8)
ax.set_title("Exposure to momentum set each month (1 = unmanaged)", loc="left")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "weights.png"); plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(9, 6))
crash = pd.concat([ff_m["RMRF"], dm_m.rename("WML"), rep["managed"].rename("WML*")], axis=1)
for ax, (s, e, t) in zip(axes, [("1930", "1939", "1930s"), ("2000", "2009", "2000s")]):
    sub = crash.loc[s:e].dropna()
    for c, col in [("RMRF", "#2a9d8f"), ("WML", "#9a9a9a"), ("WML*", "#1f5fa8")]:
        ax.plot((1 + sub[c]).cumprod(), label=c, color=col)
    ax.set_title(f"Momentum crashes in the {t}: growth of $1", loc="left")
axes[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(FIGS / "crash_decades.png"); plt.close(fig)

(ROOT / "results" / "summary.md").write_text(
    "# All results\n\nGenerated by `python run_analysis.py`. Do not edit by hand.\n\n" + "\n".join(summary))
print("\nDone. Tables in results/tables, figures in figures/.")
