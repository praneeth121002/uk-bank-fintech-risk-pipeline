"""Check every ticker still returns recent prices (listings change: delistings, takeovers, moves to the US)."""
import yfinance as yf

from .common import firms, load_config

cfg = load_config()
tickers = firms(cfg)["ticker"].tolist() + [r["ticker"] for r in cfg["reserves"]] + [cfg["benchmark"]["ticker"]]
data = yf.download(tickers, period="10d", progress=False, group_by="ticker")
for t in tickers:
    ok = t in data.columns.get_level_values(0) and data[t]["Close"].notna().any()
    last = data[t]["Close"].dropna().index.max().date() if ok else "-"
    print(f"{t:8s} {'OK ' if ok else 'MISSING'} last price: {last}")
