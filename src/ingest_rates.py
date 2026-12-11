"""Bank Rate, SONIA and 10y gilt yield from the Bank of England IADB (free CSV endpoint)."""
from __future__ import annotations

import io

import pandas as pd
import requests

from .common import get_logger, load_config, upsert

log = get_logger("rates")

IADB_URL = "https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp"
# The BoE site rejects requests without a browser-like User-Agent.
HEADERS = {"User-Agent": "Mozilla/5.0 (academic research pipeline)"}


def fetch(series: list[str], start: str) -> pd.DataFrame:
    params = {
        "csv.x": "yes",
        "Datefrom": pd.Timestamp(start).strftime("%d/%b/%Y"),
        "Dateto": "now",
        "SeriesCodes": ",".join(series),
        "CSVF": "TN",
        "UsingCodes": "Y",
        "VPD": "Y",
        "VFD": "N",
    }
    r = requests.get(IADB_URL, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    wide = pd.read_csv(io.StringIO(r.text))
    wide["DATE"] = pd.to_datetime(wide["DATE"], format="%d %b %Y")
    long = wide.melt(id_vars="DATE", var_name="series", value_name="value").dropna()
    long = long.rename(columns={"DATE": "date"})
    long["date"] = long["date"].dt.strftime("%Y-%m-%d")
    return long


def run() -> None:
    cfg = load_config()
    df = fetch(list(cfg["rates"]), cfg["settings"]["history_start"])
    df["series_name"] = df["series"].map(cfg["rates"])
    log.info("Rate rows: %d", upsert(df, "rates", ["date", "series"]))


if __name__ == "__main__":
    run()
