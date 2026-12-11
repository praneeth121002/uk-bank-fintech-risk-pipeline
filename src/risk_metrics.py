"""RQ1 risk and return measures per firm: rolling and full-period."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def returns_wide(prices: pd.DataFrame) -> pd.DataFrame:
    wide = prices.pivot(index="date", columns="ticker", values="close").sort_index()
    wide.index = pd.to_datetime(wide.index)
    return np.log(wide).diff().iloc[1:]


def historical_var(r: pd.Series, conf: float) -> float:
    return -np.nanpercentile(r.dropna(), (1 - conf) * 100)


def max_drawdown(r: pd.Series) -> float:
    wealth = np.exp(r.fillna(0).cumsum())
    return float((wealth / wealth.cummax() - 1).min())


def summary(rets: pd.DataFrame, bench: str, sectors: dict, conf: float = 0.95) -> pd.DataFrame:
    """Full-period table for RQ1 (one row per firm)."""
    rows = []
    b = rets[bench]
    for t in rets.columns.drop(bench):
        r = rets[t].dropna()
        aligned = pd.concat([r, b], axis=1).dropna()
        beta = aligned.cov().iloc[0, 1] / aligned.iloc[:, 1].var() if len(aligned) > 30 else np.nan
        cvar = -r[r <= -historical_var(r, conf)].mean()
        ann_ret = r.mean() * TRADING_DAYS
        ann_vol = r.std() * np.sqrt(TRADING_DAYS)
        rows.append({"ticker": t, "sector": sectors.get(t), "ann_return": ann_ret, "ann_vol": ann_vol,
                     "sharpe_ex_rf": ann_ret / ann_vol if ann_vol else np.nan,
                     f"var_{int(conf*100)}": historical_var(r, conf), f"cvar_{int(conf*100)}": cvar,
                     "beta": beta, "max_drawdown": max_drawdown(r), "n_days": len(r)})
    return pd.DataFrame(rows)


def rolling(rets: pd.DataFrame, bench: str, window: int, conf: float = 0.95) -> pd.DataFrame:
    """Daily firm-level rolling metrics for the dashboard and alerts."""
    out = []
    b = rets[bench]
    for t in rets.columns.drop(bench):
        r = rets[t]
        wealth = np.exp(r.fillna(0).cumsum())
        df = pd.DataFrame({
            "ret": r,
            "vol_20d": r.rolling(20).std() * np.sqrt(TRADING_DAYS),
            "vol_250d_avg": (r.rolling(20).std() * np.sqrt(TRADING_DAYS)).rolling(250, min_periods=60).mean(),
            f"var_{window}d": -r.rolling(window).quantile(1 - conf),
            f"beta_{window}d": r.rolling(window).cov(b) / b.rolling(window).var(),
            "drawdown": wealth / wealth.cummax() - 1,
        })
        df["ticker"] = t
        out.append(df.reset_index().rename(columns={"index": "date"}))
    res = pd.concat(out, ignore_index=True)
    res["date"] = pd.to_datetime(res["date"]).dt.strftime("%Y-%m-%d")
    return res


def sector_tests(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Bank vs fintech comparison: Welch t-test and Mann-Whitney U on each metric."""
    from scipy import stats
    rows = []
    metrics = [c for c in summary_df.columns if c not in ("ticker", "sector", "n_days")]
    for m in metrics:
        a = summary_df.loc[summary_df.sector == "bank", m].dropna()
        f = summary_df.loc[summary_df.sector == "fintech", m].dropna()
        if len(a) < 2 or len(f) < 2:
            continue
        rows.append({"metric": m, "bank_mean": a.mean(), "fintech_mean": f.mean(),
                     "welch_p": stats.ttest_ind(a, f, equal_var=False).pvalue,
                     "mannwhitney_p": stats.mannwhitneyu(a, f).pvalue})
    return pd.DataFrame(rows)
