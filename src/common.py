"""Shared helpers: config loading, paths and the SQLite store."""
from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("PIPELINE_DATA_DIR", ROOT / "data"))
DB_PATH = DATA_DIR / "warehouse.db"
POWERBI_DIR = DATA_DIR / "powerbi"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def load_config() -> dict:
    with open(ROOT / "config" / "universe.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def firms(cfg: dict | None = None) -> pd.DataFrame:
    """One row per firm: ticker, name, sector, news_query."""
    cfg = cfg or load_config()
    rows = [{**f, "sector": "bank"} for f in cfg["banks"]]
    rows += [{**f, "sector": "fintech"} for f in cfg["fintechs"]]
    return pd.DataFrame(rows)


def connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def upsert(df: pd.DataFrame, table: str, keys: list[str]) -> int:
    """Append rows, replacing any existing rows with the same key columns."""
    if df.empty:
        return 0
    with connect() as con:
        try:
            old = pd.read_sql(f"SELECT * FROM {table}", con)
        except Exception:
            old = pd.DataFrame()
        merged = pd.concat([old, df], ignore_index=True)
        for k in keys:
            if k in merged and merged[k].dtype == object:
                merged[k] = merged[k].astype(str)
        merged = merged.drop_duplicates(subset=keys, keep="last")
        merged.to_sql(table, con, if_exists="replace", index=False)
    return len(df)


def read_table(table: str) -> pd.DataFrame:
    with connect() as con:
        try:
            return pd.read_sql(f"SELECT * FROM {table}", con)
        except Exception:
            return pd.DataFrame()
