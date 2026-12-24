"""One full refresh: prices -> rates -> news -> FinBERT -> metrics/alerts -> Power BI CSVs.

Usage:
  python run_pipeline.py              # full refresh
  python run_pipeline.py --skip-news  # market data only (fast)
  python run_pipeline.py --intraday   # also pull 15-minute prices
"""
import argparse

import pandas as pd

from src import export_powerbi, ingest_news, ingest_prices, ingest_rates, sentiment
from src.common import POWERBI_DIR, get_logger, read_table, upsert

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
    failed, started = [], pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    for name, fn in steps:
        error = ""
        try:
            fn()
        except Exception as exc:
            log.exception("Step %s failed; continuing", name)
            failed.append(name)
            error = f"{type(exc).__name__}: {exc}"[:300]
        # One row per step: evidence for the "95% of runs successful" objective.
        upsert(pd.DataFrame([{"run_utc": started, "step": name, "ok": not error, "error": error}]),
               "pipeline_runs", ["run_utc", "step"])
    POWERBI_DIR.mkdir(parents=True, exist_ok=True)
    read_table("pipeline_runs").to_csv(POWERBI_DIR / "pipeline_runs.csv", index=False)
    if failed:
        raise SystemExit(f"Failed steps: {failed}")
