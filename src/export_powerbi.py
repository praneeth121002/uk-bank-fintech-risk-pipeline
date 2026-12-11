"""Build analysis tables and write tidy CSVs that Power BI reads (star-schema style)."""
from __future__ import annotations

import pandas as pd

from . import alerts, risk_metrics, sentiment_tests
from .common import POWERBI_DIR, firms, get_logger, load_config, read_table
from .sentiment import daily_sentiment

log = get_logger("export")


def run() -> None:
    cfg = load_config()
    s = cfg["settings"]
    bench = cfg["benchmark"]["ticker"]
    dim = firms(cfg)
    sectors = dict(zip(dim.ticker, dim.sector))

    prices = read_table("prices_daily")
    rets = risk_metrics.returns_wide(prices)
    news, sent = read_table("news"), read_table("sentiment")
    dsent = daily_sentiment(news, sent) if not (news.empty or sent.empty) else pd.DataFrame(
        columns=["ticker", "date", "sent_mean", "n_headlines", "share_neg"])

    summary = risk_metrics.summary(rets, bench, sectors, s["var_confidence"])
    roll = risk_metrics.rolling(rets, bench, s["rolling_window_days"], s["var_confidence"])
    out = {
        "dim_firm": dim.drop(columns=["news_query"]),
        "fact_prices": prices,
        "fact_risk_daily": roll,
        "rq1_summary": summary,
        "rq1_sector_tests": risk_metrics.sector_tests(summary),
        "fact_sentiment_daily": dsent,
        "fact_rates": read_table("rates"),
        "alerts": alerts.build(roll, dsent, s["alert_thresholds"], s["rolling_window_days"]),
        "last_refresh": pd.DataFrame({"refreshed_utc": [pd.Timestamp.now(tz="UTC").isoformat()]}),
    }
    if not news.empty and not sent.empty:
        out["fact_headlines"] = news.merge(sent, on="headline_id")
        out.update({k: v for k, v in sentiment_tests.run_all(rets, bench, dsent, sectors).items() if k != "rq2_panel"})

    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(POWERBI_DIR / f"{name}.csv", index=False)
        log.info("Wrote %s (%d rows)", name, len(df))


if __name__ == "__main__":
    run()
