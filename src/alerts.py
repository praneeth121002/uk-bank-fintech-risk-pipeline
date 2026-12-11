"""RQ3 rule-based alerts. Each alert row is shown in the Power BI alert table."""
from __future__ import annotations

import pandas as pd


def build(roll: pd.DataFrame, daily_sent: pd.DataFrame, thresholds: dict, window: int) -> pd.DataFrame:
    df = roll.copy()
    var_col = f"var_{window}d"
    df["prev_var"] = df.groupby("ticker")[var_col].shift(1)  # use yesterday's VaR, no look-ahead
    alerts = []

    if thresholds.get("var_breach"):
        hit = df[df["ret"] < -df["prev_var"]]
        alerts.append(hit.assign(alert="VaR breach", value=hit["ret"], threshold=-hit["prev_var"]))

    df["prev_dd"] = df.groupby("ticker")["drawdown"].shift(1)
    first_dd = df[(df["drawdown"] <= thresholds["drawdown_pct"]) & (df["prev_dd"] > thresholds["drawdown_pct"])]
    alerts.append(first_dd.assign(alert="Drawdown threshold crossed", value=first_dd["drawdown"],
                                  threshold=thresholds["drawdown_pct"]))

    spike = df[df["vol_20d"] > thresholds["vol_spike_ratio"] * df["vol_250d_avg"]]
    alerts.append(spike.assign(alert="Volatility spike", value=spike["vol_20d"],
                               threshold=thresholds["vol_spike_ratio"] * spike["vol_250d_avg"]))

    if not daily_sent.empty:
        s = daily_sent.sort_values("date").copy()
        g = s.groupby("ticker")["sent_mean"]
        mu = g.transform(lambda x: x.rolling(60, min_periods=10).mean().shift(1))
        sd = g.transform(lambda x: x.rolling(60, min_periods=10).std().shift(1))
        s["z"] = (s["sent_mean"] - mu) / sd
        neg = s[s["z"] < thresholds["sentiment_z"]]
        alerts.append(neg.assign(alert="Negative news sentiment", value=neg["z"],
                                 threshold=thresholds["sentiment_z"]))

    cols = ["date", "ticker", "alert", "value", "threshold"]
    out = pd.concat([a[cols] for a in alerts if not a.empty], ignore_index=True) if any(
        not a.empty for a in alerts) else pd.DataFrame(columns=cols)
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)
