"""Score headlines with FinBERT (ProsusAI/finbert, free on Hugging Face).

Each headline gets P(positive), P(negative), P(neutral), a label and a
score = P(positive) - P(negative) in [-1, 1]. Only unscored headlines are processed.
"""
from __future__ import annotations

import pandas as pd

from .common import get_logger, read_table, upsert

log = get_logger("sentiment")
MODEL_NAME = "ProsusAI/finbert"
_pipe = None


def _model():
    global _pipe
    if _pipe is None:
        from transformers import pipeline  # imported lazily: heavy dependency
        _pipe = pipeline("text-classification", model=MODEL_NAME, top_k=None, truncation=True)
    return _pipe


def score_texts(texts: list[str], batch_size: int = 32) -> pd.DataFrame:
    out = _model()(texts, batch_size=batch_size)
    rows = []
    for res in out:
        p = {d["label"].lower(): d["score"] for d in res}
        label = max(p, key=p.get)
        rows.append({"p_pos": p.get("positive", 0.0), "p_neg": p.get("negative", 0.0),
                     "p_neu": p.get("neutral", 0.0), "label": label,
                     "score": p.get("positive", 0.0) - p.get("negative", 0.0)})
    return pd.DataFrame(rows)


def run() -> None:
    news = read_table("news")
    done = read_table("sentiment")
    if news.empty:
        log.info("No headlines to score")
        return
    todo = news if done.empty else news[~news["headline_id"].isin(done["headline_id"])]
    if todo.empty:
        log.info("All headlines already scored")
        return
    scores = score_texts(todo["headline"].tolist())
    scores.insert(0, "headline_id", todo["headline_id"].values)
    scores["model"] = MODEL_NAME
    log.info("Scored: %d", upsert(scores, "sentiment", ["headline_id"]))


def daily_sentiment(news: pd.DataFrame, sentiment: pd.DataFrame, trading_days) -> pd.DataFrame:
    """Aggregate to firm and trading day. Headlines after the 16:30 London close, at weekends or on
    bank holidays count toward the next trading day; those still waiting for one are held back."""
    df = news.merge(sentiment, on="headline_id")
    ts = pd.to_datetime(df["published_utc"], utc=True).dt.tz_convert("Europe/London")
    after_close = (ts.dt.hour * 60 + ts.dt.minute) >= 16 * 60 + 30
    # Move the calendar date on by a day, not by 24 hours, so clock changes cannot shift it.
    day = ts.dt.tz_localize(None).dt.normalize() + pd.to_timedelta(after_close.astype(int), unit="D")
    tdays = pd.DatetimeIndex(sorted(pd.to_datetime(list(trading_days)).unique()))
    pos = tdays.searchsorted(day)
    df["date"] = [tdays[i].strftime("%Y-%m-%d") if i < len(tdays) else None for i in pos]
    df = df.dropna(subset=["date"])
    g = df.groupby(["ticker", "date"])
    return g.agg(sent_mean=("score", "mean"), n_headlines=("score", "size"),
                 share_neg=("label", lambda s: (s == "negative").mean())).reset_index()


if __name__ == "__main__":
    run()
