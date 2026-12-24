"""Automated tests: python -m pytest -q   (no internet or FinBERT download needed)"""
import numpy as np
import pandas as pd
import pytest

from src import alerts, ingest_news, relevance, risk_metrics, sentiment_tests
from src.common import firms, load_config
from src.sentiment import daily_sentiment

A = dict(zip(firms().ticker, firms().aliases))


@pytest.mark.parametrize("ticker,headline,expected", [
    ("STAN.L", "Referee and match officials announced for Liverpool v Porto", "firm not named"),
    ("INVP.L", "GAME PLAN | Investec Champions Cup", "sport or sponsorship"),
    ("BOKU.L", "Boku No Roblox Remastered codes (December 2026)", "different meaning"),
    ("BARC.L", "Barclays maintains Fastenal at Equal-Weight, raises price target to $52 from $46", "analyst note on another firm"),
    ("HSBA.L", "HSBC MSCI World Value Screened UCITS ETF | IE000LYBU7X5 | A3DUNS", "quote page, fund or promotion"),
    ("PLUS.L", "Plus500 Promo Code ALCOM: Get $20 cash bonus in December 2026", "quote page, fund or promotion"),
    ("PLUS.L", "Mega Fortune stock hits all-time high at 177.76 USD By Investing.com", "firm not named"),
    ("AJB.L", "AJ Bell Confirms Cyber Attack, Shares Fall 3%", "ok"),
    ("INVP.L", "Investec Bank sells UK corporate broking franchise to Barclays", "ok"),
    ("GBG.L", "JPMorgan Chase Cuts Voting Stake in GB Group PLC Below 7% Threshold", "ok"),
    ("WISE.L", "Otherwise engaged: likewise for savers", "firm not named"),
])
def test_relevance(ticker, headline, expected):
    assert relevance.classify(headline, A[ticker]) == expected


def test_every_firm_has_aliases_and_there_are_19():
    f = firms()
    assert f["aliases"].map(bool).all() and f["sector"].value_counts().to_dict() == {"bank": 10, "fintech": 9}


def _news(times):
    n = pd.DataFrame({"headline_id": [str(i) for i in range(len(times))], "ticker": "LLOY.L", "published_utc": times})
    return n, pd.DataFrame({"headline_id": n.headline_id, "score": 0.5, "label": "positive"})


def test_news_moves_to_next_trading_day():
    days = ["2026-12-17", "2026-12-18", "2026-12-21"]          # Thu, Fri, Mon
    n, s = _news(["2026-12-18T10:00:00Z", "2026-12-18T17:00:00Z", "2026-12-20T09:00:00Z", "2026-12-21T18:00:00Z"])
    d = daily_sentiment(n, s, days).set_index("date")["n_headlines"].to_dict()
    assert d == {"2026-12-18": 1, "2026-12-21": 2}             # last one waits for the next trading day


def test_uk_summer_time_close():
    n, s = _news(["2026-07-01T15:29:00Z", "2026-07-01T15:31:00Z"])   # 16:29 and 16:31 in London
    d = daily_sentiment(n, s, ["2026-07-01", "2026-07-02"])
    assert d["date"].tolist() == ["2026-07-01", "2026-07-02"]


def _returns(n=120):
    rng = np.random.default_rng(1)
    return pd.DataFrame(rng.normal(0, .01, (n, 5)), index=pd.bdate_range("2026-01-01", periods=n, name="date"),
                        columns=["A", "B", "C", "D", "M"])


def test_rq2_ignores_days_before_collection_and_waits_for_200_firm_days():
    r = _returns()
    start = r.index[40].strftime("%Y-%m-%d")
    days = r.index[40:].strftime("%Y-%m-%d")
    sec = {"A": "bank", "B": "bank", "C": "fintech", "D": "fintech"}
    sent = pd.DataFrame([{"ticker": t, "date": d, "sent_mean": i % 3 - 1, "n_headlines": 1}
                         for t in sec for i, d in enumerate(days)])
    out = sentiment_tests.run_all(r, "M", sent, sec, start, 200)
    assert out["rq2_panel"]["date"].min() == start and out["rq2_status"]["tests_run"].iloc[0]
    assert out["rq2_regressions"]["n_days"].max() == 80
    few = sentiment_tests.run_all(r, "M", sent.head(100), sec, start, 200)
    assert few["rq2_regressions"].empty and not few["rq2_status"]["tests_run"].iloc[0]


def test_var_alert_uses_previous_day():
    d = pd.DataFrame({"date": ["2026-01-01", "2026-01-02"], "ticker": "A", "ret": [0.0, -0.05], "var_60d": [0.02, 0.09],
                      "vol_20d": .1, "vol_250d_avg": .1, "drawdown": 0.0})
    got = alerts.build(d, pd.DataFrame(), load_config()["settings"]["alert_thresholds"], 60)
    assert got["alert"].tolist() == ["VaR breach"] and got["threshold"].iloc[0] == -0.02


def test_risk_measures():
    r = pd.Series([0.10, -0.20, 0.05])
    assert risk_metrics.max_drawdown(np.log1p(r)) == pytest.approx(-0.20)
    x = _returns()
    x["A"] = 2 * x["M"]
    assert risk_metrics.summary(x, "M", {"A": "bank"}).set_index("ticker").loc["A", "beta"] == pytest.approx(2)


def test_or_search_is_bracketed():
    assert ingest_news._or_query("Wise plc | Wise shares") == '("Wise plc" OR "Wise shares")'
    assert ingest_news._or_query("AJ Bell") == '"AJ Bell"'
