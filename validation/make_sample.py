"""Step 1 of the FinBERT check: draw 200 headlines for manual labelling.

Stratified so each of the 19 firms contributes about equally (about 10-11 each).
FinBERT scores are NOT written to the labelling sheet, so labels are blind.

  python -m validation.make_sample --n 200 --seed 42
Output: validation/labelling_sheet.csv  -> fill the `manual_label` column with
positive / negative / neutral (judge from an investor's point of view: is this
headline good, bad or neither for the firm's share price?).
"""
import argparse
from pathlib import Path

import pandas as pd

from src import relevance
from src.common import firms, read_table

OUT = Path(__file__).parent / "labelling_sheet.csv"

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--seed", type=int, default=42)
    args = a.parse_args()

    news = read_table("news").drop_duplicates("headline")
    if news.empty:
        raise SystemExit("No headlines yet: run `python -m src.ingest_news --gdelt` first.")
    f = firms()  # label only headlines that the analysis uses
    news = relevance.flag(news, dict(zip(f.ticker, f.aliases)))
    news = news[news["relevant"]]
    per_firm = -(-args.n // news["ticker"].nunique())
    shuffled = news.sample(frac=1, random_state=args.seed)
    sample = shuffled.groupby("ticker").head(per_firm)
    if len(sample) < args.n:  # top up from firms with more headlines
        rest = news.drop(sample.index)
        sample = pd.concat([sample, rest.sample(min(len(rest), args.n - len(sample)), random_state=args.seed)])
    sample = sample.sample(frac=1, random_state=args.seed).head(args.n)
    sample = sample.merge(firms()[["ticker", "sector"]], on="ticker")
    sample["manual_label"] = ""
    sample["second_rater_label"] = ""  # optional: a peer labels the first 50 for inter-rater agreement
    sample[["headline_id", "ticker", "sector", "published_utc", "source", "headline",
            "manual_label", "second_rater_label"]].to_csv(OUT, index=False)
    print(f"Wrote {len(sample)} headlines to {OUT}")
