"""One full refresh: prices -> rates -> news -> FinBERT -> metrics/alerts -> Power BI CSVs.

Usage:
  python run_pipeline.py              # full refresh
  python run_pipeline.py --skip-news  # market data only (fast)
  python run_pipeline.py --intraday   # also pull 15-minute prices
"""
import argparse

from src import export_powerbi, ingest_news, ingest_prices, ingest_rates, sentiment
from src.common import get_logger

log = get_logger("pipeline")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip-news", action="store_true")
    p.add_argument("--intraday", action="store_true")
    p.add_argument("--gdelt", action="store_true", help="also back-fill headlines from GDELT")
    a = p.parse_args()

    steps = [("prices", lambda: ingest_prices.run(a.intraday)), ("rates", ingest_rates.run)]
    if not a.skip_news:
        steps += [("news", lambda: ingest_news.run(a.gdelt)), ("sentiment", sentiment.run)]
    steps += [("export", export_powerbi.run)]
    failed = []
    for name, fn in steps:
        try:
            fn()
        except Exception:
            log.exception("Step %s failed; continuing", name)
            failed.append(name)
    if failed:
        raise SystemExit(f"Failed steps: {failed}")
