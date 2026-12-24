"""Decide whether a headline is really about the firm it was collected for.

News searches match far more than company news: Standard Chartered sponsors Liverpool FC, Investec
sponsors rugby's Champions Cup, and Barclays and HSBC publish views on hundreds of other companies.
A headline counts only if it names the firm and is not one of these known kinds of noise. Nothing is
deleted: every headline stays in the database, and `relevant` and `reason` show what was decided.
Aliases for each firm are in config/universe.yaml.
"""
from __future__ import annotations

import re

import pandas as pd

SPORT = re.compile(
    r"\b(rugby|champions cup|challenge cup|premiership|pro d2|super sport park|fixtures?|kick-?off|match officials|"
    r"referee|half-?time|full-?time|cricket|test series|golf|birdie|pga|lpga|svns|sevens|world tour finals|badminton|"
    r"liverpool|anfield|football|goalkeeper|striker|midfielder|atl[eé]tico|legia|young boys|wsl|super league|"
    r"marathon|tennis|squad|coach|injury update)\b", re.I)
QUOTE_PAGE = re.compile(
    r"(stock price|share price (today|and)|price and (data|quote|forecast)|stock quote|stock forecast|stock analysis|"
    r"market cap\b|seasonal returns|price, news|components|historical (data|prices)|\binav\b|\betf\b|\bucits\b|"
    r"\b(put|call)s? \(|\bisin\b|structured note|autocall|dividend history|\bcodes\b|"
    r"promo code|bonus code|barrier note|contingent interest|capped point|stock chart|technical analysis)", re.I)
ANIME = re.compile(r"\bboku (no|ga|wa|to|dake|yaba)\b|anime|manga|roblox", re.I)
VERBS = (r"(maintains?|reiterates?|initiates?|starts?|resumes?|upgrades?|downgrades?|raises?|lifts?|hikes?|cuts?|"
         r"lowers?|trims?|adjusts?|boosts?|keeps?|sets?|sees?|expects?|forecasts?|predicts?|says?|previews?)")
RATING = re.compile(r"\b(price target|target price|overweight|underweight|equal-?weight|outperform|underperform|"
                    r"(at|to|from) (buy|sell|hold|neutral|reduce)|pt to|upgraded? (by|as|at)|downgraded? (by|as|at))\b", re.I)


def _alias(aliases: list[str]) -> str:
    return "(?:" + "|".join(re.escape(a) for a in sorted(aliases, key=len, reverse=True)) + ")"


def classify(headline: str, aliases: list[str]) -> str:
    """'ok', or the reason the headline is left out."""
    a = _alias(aliases)
    if not re.search(rf"(?<!\w){a}(?!\w)", headline, re.I):
        return "firm not named"
    if ANIME.search(headline):
        return "different meaning"
    if SPORT.search(headline):
        return "sport or sponsorship"
    if QUOTE_PAGE.search(headline):
        return "quote page, fund or promotion"
    # The firm's analysts talking about another company: "Barclays raises Fastenal price target".
    speaks = re.search(rf"^\W*{a}\W+(?:analysts?\W+)?{VERBS}\b", headline, re.I)
    quoted = re.search(rf"\b(by|at|from|as|per|says?|to)\s+{a}(?!\w)|{a}['’]s?\s+\S*\s*target", headline, re.I)
    if RATING.search(headline) and (speaks or quoted):
        return "analyst note on another firm"
    return "ok"


def flag(news: pd.DataFrame, aliases: dict[str, list[str]]) -> pd.DataFrame:
    """Add `relevant` (True/False) and `reason` columns."""
    out = news.copy()
    out["reason"] = [classify(h, aliases[t]) if t in aliases else "firm not in list"
                     for h, t in zip(out["headline"], out["ticker"])]
    out["relevant"] = out["reason"] == "ok"
    return out
