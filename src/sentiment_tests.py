"""RQ2: does FinBERT sentiment explain (same day) or predict (next day) returns?

Tests
1. Panel OLS with firm fixed effects and clustered SEs:
   r_{i,t}   = a_i + b * sent_{i,t}   + c * r_mkt_t + e   (contemporaneous, "explains")
   r_{i,t+1} = a_i + b * sent_{i,t}   + c * r_{i,t} + e  (predictive)
   run on all firms and separately for banks and fintechs.
2. Per-firm Granger causality (sentiment -> returns), lags 1..3.
Only days since live news collection began are used (settings: rq2_start). Within that period, days
without news are set to sentiment 0 (neutral) with a no-news flag. Earlier days are left out: no news was
collected then, which is not the same as there being none. The tests stay off until enough firm-days
have news (settings: rq2_min_firm_days); rq2_status says where that stands.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import InfeasibleTestError
from statsmodels.tsa.stattools import grangercausalitytests


def build_panel(rets: pd.DataFrame, bench: str, daily_sent: pd.DataFrame, sectors: dict,
                start: str | None = None) -> pd.DataFrame:
    long = rets.drop(columns=bench).stack().rename("ret").reset_index()
    long.columns = ["date", "ticker", "ret"]
    long["date"] = pd.to_datetime(long["date"]).dt.strftime("%Y-%m-%d")
    mkt = rets[bench].rename("mkt").reset_index()
    mkt.columns = ["date", "mkt"]
    mkt["date"] = pd.to_datetime(mkt["date"]).dt.strftime("%Y-%m-%d")
    p = long.merge(mkt, on="date").merge(daily_sent, on=["ticker", "date"], how="left")
    p["no_news"] = p["sent_mean"].isna().astype(int)
    p["sent_mean"] = p["sent_mean"].fillna(0.0)
    p["n_headlines"] = p["n_headlines"].fillna(0)
    p = p.sort_values(["ticker", "date"])
    p["ret_next"] = p.groupby("ticker")["ret"].shift(-1)
    p["sector"] = p["ticker"].map(sectors)
    if start:
        p = p[p["date"] >= start]
    return p.dropna(subset=["ret", "mkt"])


def panel_regressions(panel: pd.DataFrame) -> pd.DataFrame:
    specs = {"contemporaneous": "ret ~ sent_mean + mkt + C(ticker)",
             "predictive_t+1": "ret_next ~ sent_mean + ret + mkt + C(ticker)"}
    rows = []
    for group, d in [("all", panel)] + list(panel.groupby("sector")):
        for name, f in specs.items():
            dd = d.dropna(subset=["ret_next"]) if "ret_next" in f else d
            if dd["ticker"].nunique() < 2 or len(dd) < 50:
                continue
            m = smf.ols(f, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd["date"].astype("category").cat.codes})
            rows.append({"group": group, "model": name, "beta_sent": m.params["sent_mean"],
                         "se": m.bse["sent_mean"], "t": m.tvalues["sent_mean"],
                         "p": m.pvalues["sent_mean"], "r2": m.rsquared, "n": int(m.nobs),
                         "n_news": int((dd["no_news"] == 0).sum()), "n_days": dd["date"].nunique()})
    return pd.DataFrame(rows, columns=["group", "model", "beta_sent", "se", "t", "p", "r2", "n", "n_news", "n_days"])


def granger(panel: pd.DataFrame, maxlag: int = 3) -> pd.DataFrame:
    rows = []
    for t, d in panel.groupby("ticker"):
        news_days = (d["no_news"] == 0).sum()
        d = d[["ret", "sent_mean"]].dropna()
        if len(d) < 60 or news_days < 30:  # too little news history for a meaningful test
            continue
        try:
            res = grangercausalitytests(d[["ret", "sent_mean"]], maxlag=maxlag)
        except InfeasibleTestError:
            continue
        for lag, r in res.items():
            rows.append({"ticker": t, "lag": lag, "f_p": r[0]["ssr_ftest"][1]})
    return pd.DataFrame(rows, columns=["ticker", "lag", "f_p"])


def run_all(rets, bench, daily_sent, sectors, start=None, min_firm_days=200) -> dict[str, pd.DataFrame]:
    panel = build_panel(rets, bench, daily_sent, sectors, start)
    have = int((panel["no_news"] == 0).sum())
    ready = have >= min_firm_days
    status = pd.DataFrame([{"rq2_start": start, "trading_days": panel["date"].nunique(), "firm_days_with_news": have,
                            "firm_days_needed": min_firm_days, "tests_run": ready}])
    usable = panel if ready else panel.iloc[0:0]
    return {"rq2_panel": panel, "rq2_status": status, "rq2_regressions": panel_regressions(usable),
            "rq2_granger": granger(usable)}
