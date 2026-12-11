"""Daily (and optional intraday) share prices from Yahoo Finance via yfinance."""
from __future__ import annotations

import argparse

import pandas as pd
import yfinance as yf

from .common import firms, get_logger, load_config, upsert

log = get_logger("prices")


def fetch_daily(tickers: list[str], start: str) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, auto_adjust=True, progress=False, group_by="ticker", threads=True)
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            log.warning("No data for %s", t)
            continue
        d = raw[t].dropna(how="all").reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        d["ticker"] = t
        frames.append(d[["date", "ticker", "open", "high", "low", "close", "volume"]])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    return out


def fetch_intraday(tickers: list[str], interval: str) -> pd.DataFrame:
    raw = yf.download(tickers, period="5d", interval=interval, progress=False, group_by="ticker")
    frames = []
    for t in tickers:
        if t not in raw.columns.get_level_values(0):
            continue
        d = raw[t].dropna(how="all").reset_index()
        d.columns = [str(c).lower() for c in d.columns]
        d = d.rename(columns={"datetime": "timestamp", "date": "timestamp"})
        d["ticker"] = t
        frames.append(d[["timestamp", "ticker", "close", "volume"]])
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not out.empty:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return out


def run(intraday: bool = False) -> None:
    cfg = load_config()
    tickers = firms(cfg)["ticker"].tolist() + [cfg["benchmark"]["ticker"]]
    daily = fetch_daily(tickers, cfg["settings"]["history_start"])
    log.info("Daily rows: %d", upsert(daily, "prices_daily", ["date", "ticker"]))
    if intraday:
        intra = fetch_intraday(tickers, cfg["settings"]["intraday_interval"])
        log.info("Intraday rows: %d", upsert(intra, "prices_intraday", ["timestamp", "ticker"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--intraday", action="store_true")
    run(p.parse_args().intraday)
