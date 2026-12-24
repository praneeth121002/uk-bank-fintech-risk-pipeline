# UK Banks & Fintech Real-Time Risk Pipeline

Collects share prices, Bank of England rates and news headlines for 10 UK banks
and 9 LSE-listed fintechs, scores headlines with FinBERT, computes risk metrics
and alerts, and writes tidy CSVs for a Power BI dashboard. Secondary data only.

## Data sources (all free, no paid keys)

| Data | Source | Notes |
|---|---|---|
| Share prices (daily since 2019, 15-min intraday) | Yahoo Finance via `yfinance` | Unofficial API; intraday limited to last 60 days. Prices ~15 min delayed. |
| Benchmark | FTSE All-Share (`^FTAS`) | Used for beta and the market control in RQ2 |
| Interest rates | Bank of England IADB CSV: Bank Rate `IUDBEDR`, SONIA `IUDSOIA`, 10y gilt `IUDMNPY` | Official, free |
| News headlines | Google News RSS (live) + GDELT DOC API (back-fill) | Headlines and links only, no article text |
| Sentiment model | `ProsusAI/finbert` on Hugging Face | Runs on CPU |

## Firms (`config/universe.yaml`)

**Banks:** HSBC, Barclays, Lloyds, NatWest, Standard Chartered, Investec, Close Brothers, OSB Group, Paragon, Secure Trust Bank.
**Fintechs:** Wise, Funding Circle, LendInvest, Plus500, IG Group, CMC Markets, AJ Bell, Boku, GB Group.
**Reserves:** MONY Group (fintech), Shawbrook (bank).

Run `python -m src.check_universe` first. Listings change (Wise is moving its
primary listing to the US), so swap any firm that fails for a reserve and note it in the report.

## Layout

```
config/universe.yaml     tickers, rate series, alert thresholds
src/ingest_prices.py     Yahoo prices -> prices_daily / prices_intraday
src/ingest_rates.py      BoE IADB -> rates
src/ingest_news.py       Google News RSS / GDELT -> news
src/sentiment.py         FinBERT scoring -> sentiment; firm-day aggregation
src/risk_metrics.py      RQ1: return, volatility, VaR/CVaR, beta, drawdown, bank vs fintech tests
src/sentiment_tests.py   RQ2: fixed-effects panel regressions (same-day and next-day), Granger tests
src/alerts.py            RQ3: VaR breach, drawdown, volatility spike, negative-sentiment alerts
src/export_powerbi.py    writes data/powerbi/*.csv
run_pipeline.py          one full refresh
validation/              FinBERT 200-headline check
.github/workflows/       free scheduled cloud run (GitHub Actions)
```

All raw data is kept in `data/warehouse.db` (SQLite). Power BI reads the CSVs.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.check_universe
python run_pipeline.py --gdelt        # first run: history + 30 days of headlines
```

## Tests

`pip install pytest`, then `python -m pytest -q`. The scheduled run does this first and stops if a test fails.

## December milestone: FinBERT check on 200 headlines

1. `python run_pipeline.py --gdelt` to collect headlines.
2. `python -m validation.make_sample --n 200` writes `validation/labelling_sheet.csv`
   (about 10-11 headlines per firm, FinBERT scores hidden so your labels are blind).
3. Fill `manual_label` with positive / neutral / negative, judging the likely effect on the share price.
   For a stronger method, ask a coursemate to label the first 50 in `second_rater_label`.
4. `python -m validation.evaluate` reports accuracy, macro-F1 and Cohen's kappa with 95% bootstrap CIs,
   the confusion matrix, bank vs fintech results, and inter-rater kappa. It also writes `finbert_errors.csv`
   for qualitative discussion.

Don't validate on the Financial PhraseBank: FinBERT was trained on it.

## Power BI

Get Data > Text/CSV (or Folder) on `data/powerbi/`. Tables: `dim_firm` (link on `ticker`),
`fact_prices`, `fact_risk_daily`, `fact_sentiment_daily`, `fact_headlines`, `fact_rates` (link on `date`
via a date table), `rq1_summary`, `rq1_sector_tests`, `rq2_regressions`, `rq2_granger`, `rq2_status`, `alerts`, `pipeline_runs`, `last_refresh`.
If the pipeline runs in the cloud, point Power BI at the hosted CSVs and set scheduled refresh
(Power BI Pro allows 8 refreshes a day).

## Method notes for the report

- Log returns; historical-simulation VaR/CVaR at 95%; beta against FTSE All-Share; rolling window 60 days.
- Headlines after the 16:30 London close, at weekends or on bank holidays count toward the next trading day, so there is no look-ahead.
- Only headlines about the firm itself are analysed (`src/relevance.py`): sponsorship, quote pages and analysts' notes on other companies are kept in the data but flagged `relevant = False`.
- RQ2 uses only days since live news collection began, and runs once 200 firm-days have news.
- RQ2 days with no news get sentiment 0 plus a `no_news` flag; standard errors are clustered by date.
- Alerts use the previous day's VaR, so a breach is judged against a forecast made before the day.
- Yahoo Finance and Google News RSS are unofficial free feeds: cite them as limitations.
