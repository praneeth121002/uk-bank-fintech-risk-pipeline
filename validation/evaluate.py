"""Step 2 of the FinBERT check: compare FinBERT with the manual labels.

  python -m validation.evaluate [--sheet validation/labelling_sheet.csv]
Reports accuracy, macro-F1, Cohen's kappa (with 95% bootstrap CIs), confusion
matrix, results by sector, inter-rater kappa if a second rater was used, and
the misclassified headlines for qualitative discussion in the report.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score

HERE = Path(__file__).parent
LABELS = ["positive", "neutral", "negative"]


def boot_ci(y, p, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(vals, [2.5, 97.5])


def evaluate(df: pd.DataFrame) -> str:
    y, p = df["manual_label"], df["finbert_label"]
    macro = lambda a, b: f1_score(a, b, labels=LABELS, average="macro", zero_division=0)
    lines = [f"Headlines evaluated: {len(df)}", ""]
    for name, fn in [("Accuracy", accuracy_score), ("Macro-F1", macro), ("Cohen's kappa", cohen_kappa_score)]:
        lo, hi = boot_ci(y, p, fn)
        lines.append(f"{name:14s} {fn(y, p):.3f}  (95% CI {lo:.3f} to {hi:.3f})")
    base = y.value_counts(normalize=True).max()
    lines += [f"Majority-class baseline accuracy: {base:.3f}", "",
              "Confusion matrix (rows = manual, cols = FinBERT):",
              pd.DataFrame(confusion_matrix(y, p, labels=LABELS), index=LABELS, columns=LABELS).to_string(), "",
              classification_report(y, p, labels=LABELS, zero_division=0)]
    for sec, d in df.groupby("sector"):
        lines.append(f"{sec:8s} n={len(d):3d} accuracy={accuracy_score(d.manual_label, d.finbert_label):.3f} "
                     f"macro-F1={macro(d.manual_label, d.finbert_label):.3f}")
    second = df[df["second_rater_label"].isin(LABELS)]
    if len(second) >= 20:
        lines.append(f"\nInter-rater kappa (you vs second rater, n={len(second)}): "
                     f"{cohen_kappa_score(second.manual_label, second.second_rater_label):.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--sheet", default=HERE / "labelling_sheet.csv")
    args = a.parse_args()
    df = pd.read_csv(args.sheet, dtype=str).fillna("")
    df["manual_label"] = df["manual_label"].str.strip().str.lower()
    df["second_rater_label"] = df["second_rater_label"].str.strip().str.lower()
    bad = df[~df["manual_label"].isin(LABELS)]
    if len(bad):
        raise SystemExit(f"{len(bad)} rows have no valid manual_label (use positive/neutral/negative).")

    if "finbert_label" not in df:
        from src.sentiment import score_texts
        s = score_texts(df["headline"].tolist())
        df["finbert_label"], df["finbert_score"] = s["label"].values, s["score"].values

    report = evaluate(df)
    print(report)
    (HERE / "finbert_validation_report.txt").write_text(report)
    df.to_csv(HERE / "finbert_validation_scored.csv", index=False)
    df[df.manual_label != df.finbert_label].to_csv(HERE / "finbert_errors.csv", index=False)
