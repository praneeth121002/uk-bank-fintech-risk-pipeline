"""RQ3 rule-based alerts. Each alert row is shown in the Power BI alert table."""
from __future__ import annotations

import pandas as pd


def _enter_with_rearm(dd: pd.Series, thr: float) -> pd.Series:
    """True on the day drawdown first falls below thr; re-arms only after it recovers above thr/2."""
    armed, out = True, []
    for v in dd:
        hit = bool(armed and v <= thr)
        if hit:
            armed = False
        elif v > thr / 2:
            armed = True
        out.append(hit)
    return pd.Series(out, index=dd.index)


def build(roll: pd.DataFrame, daily_sent: pd.DataFrame, thresholds: dict, window: int) -> pd.DataFrame:
    df = roll.copy()
    var_col = f"var_{window}d"
    df["prev_var"] = df.groupby("ticker")[var_col].shift(1)  # use yesterday's VaR, no look-ahead
    alerts = []

    if thresholds.get("var_breach"):
        hit = df[df["ret"] < -df["prev_var"]]
        alerts.append(hit.assign(alert="VaR breach", value=hit["ret"], threshold=-hit["prev_var"]))

    # Regime alerts fire once on entry, not every day the condition holds.
    dd_thr = thresholds["drawdown_pct"]
    df["dd_alert"] = df.groupby("ticker")["drawdown"].transform(lambda x: _enter_with_rearm(x, dd_thr))
    hit = df[df["dd_alert"]]
    alerts.append(hit.assign(alert="Drawdown threshold crossed", value=hit["drawdown"], threshold=dd_thr))

    df["vol_thr"] = thresholds["vol_spike_ratio"] * df["vol_250d_avg"]
    in_spike = df["vol_20d"] > df["vol_thr"]
    prev = in_spike.groupby(df["ticker"]).shift(1, fill_value=False)
    hit = df[in_spike & ~prev]
    alerts.append(hit.assign(alert="Volatility spike", value=hit["vol_20d"], threshold=hit["vol_thr"]))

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
