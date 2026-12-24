"""Build analysis tables and write tidy CSVs that Power BI reads (star-schema style)."""
from __future__ import annotations

import pandas as pd

from . import alerts, relevance, risk_metrics, sentiment_tests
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
    if not news.empty:
        news = relevance.flag(news, dict(zip(dim.ticker, dim.aliases)))
    dsent = daily_sentiment(news[news["relevant"]], sent, rets.index) if not (news.empty or sent.empty) else pd.DataFrame(
        columns=["ticker", "date", "sent_mean", "n_headlines", "share_neg"])

    summary = risk_metrics.summary(rets, bench, sectors, s["var_confidence"])
    roll = risk_metrics.rolling(rets, bench, s["rolling_window_days"], s["var_confidence"])
    out = {
        "dim_firm": dim.drop(columns=["news_query", "aliases"]),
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
        rq2 = sentiment_tests.run_all(rets, bench, dsent, sectors, s["rq2_start"], s["rq2_min_firm_days"])
        out.update({k: v for k, v in rq2.items() if k != "rq2_panel"})

    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(POWERBI_DIR / f"{name}.csv", index=False)
        log.info("Wrote %s (%d rows)", name, len(df))


if __name__ == "__main__":
    run()
