"""Collect headlines for each firm from free sources (no API key needed).

Sources
- Google News RSS search (rolling, recent headlines; good for live collection)
- GDELT DOC 2.0 API (free, global news index; useful for back-filling)
Both return headline, URL, source and publish time. Headlines only are stored,
which keeps the dataset secondary and avoids copying full articles.
"""
from __future__ import annotations

import hashlib
import time
import urllib.parse

import feedparser
import pandas as pd
import requests

from .common import firms, get_logger, upsert

log = get_logger("news")
GOOGLE_RSS = "https://news.google.com/rss/search?q={q}&hl=en-GB&gl=GB&ceid=GB:en"
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


def _id(ticker: str, title: str) -> str:
    return hashlib.sha1(f"{ticker}|{title.strip().lower()}".encode()).hexdigest()[:16]


def _or_query(query: str) -> str:
    """'A | B' -> '("A" OR "B")'; a single phrase -> '"A"'."""
    parts = [f'"{p.strip()}"' for p in query.split("|") if p.strip()]
    return parts[0] if len(parts) == 1 else "(" + " OR ".join(parts) + ")"


def google_rss(ticker: str, query: str) -> list[dict]:
    q = urllib.parse.quote(f"{_or_query(query)} when:7d")
    feed = feedparser.parse(GOOGLE_RSS.format(q=q))
    rows = []
    for e in feed.entries:
        title = e.get("title", "")
        source = e.get("source", {}).get("title", "")
        if source and title.endswith(f" - {source}"):
            title = title[: -len(source) - 3]
        rows.append({
            "headline_id": _id(ticker, title), "ticker": ticker, "headline": title,
            "source": source, "url": e.get("link", ""),
            "published_utc": pd.to_datetime(e.get("published"), utc=True, errors="coerce"),
            "provider": "google_rss",
        })
    return rows


def gdelt(ticker: str, query: str, days: int = 30) -> list[dict]:
    params = {"query": f"{_or_query(query)} sourcelang:english", "mode": "ArtList", "format": "json",
              "maxrecords": 250, "timespan": f"{days}d", "sort": "DateDesc"}
    r = requests.get(GDELT_URL, params=params, timeout=60)
    if r.status_code != 200 or not r.text.strip().startswith("{"):
        log.warning("GDELT returned nothing for %s", ticker)
        return []
    rows = []
    for a in r.json().get("articles", []):
        rows.append({
            "headline_id": _id(ticker, a["title"]), "ticker": ticker, "headline": a["title"],
            "source": a.get("domain", ""), "url": a.get("url", ""),
            "published_utc": pd.to_datetime(a.get("seendate"), format="%Y%m%dT%H%M%SZ", utc=True, errors="coerce"),
            "provider": "gdelt",
        })
    return rows


def run(use_gdelt: bool = False) -> pd.DataFrame:
    rows = []
    for f in firms().itertuples():
        try:
            rows += google_rss(f.ticker, f.news_query)
        except Exception as exc:  # keep going if one feed fails
            log.warning("RSS failed for %s: %s", f.ticker, exc)
        if use_gdelt:
            rows += gdelt(f.ticker, f.news_query)
            time.sleep(5)  # GDELT asks for at most one request every 5 seconds
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.dropna(subset=["published_utc"])
    df["published_utc"] = df["published_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["collected_utc"] = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    log.info("Headlines collected: %d", upsert(df, "news", ["headline_id"]))
    return df


if __name__ == "__main__":
    import sys
    run(use_gdelt="--gdelt" in sys.argv)
