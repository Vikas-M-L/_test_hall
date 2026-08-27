#!/usr/bin/env python3
"""
Script 04 — Error Analysis (Phase 3)
Per-class F1, confusion matrix, per-hallucination-type accuracy,
per-difficulty accuracy, seen-vs-unseen-drug accuracy.
Pass any number of prediction files to compare B1 / B2 / B3 side by side.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)

import config as C


# ── helpers ──────────────────────────────────────────────────────────────────

def _section(title: str, buf: list[str]):
    buf.append(f"\n{'='*60}")
    buf.append(f"  {title}")
    buf.append(f"{'='*60}\n")


def load_seen_drugs() -> set[str]:
    """Load drugs that appeared in TRAIN to determine seen vs unseen."""
    if C.TRAIN_CSV.exists():
        train = pd.read_csv(C.TRAIN_CSV, dtype=str)
        return set(train[C.COL_DRUG_NAME].dropna().str.lower())
    return set()


def accuracy_table(df: pd.DataFrame, group_col: str, pred_col: str = "predicted_label") -> pd.DataFrame:
    """Compute per-group accuracy."""
    rows = []
    for group, sub in df.groupby(group_col):
        correct = (sub[C.COL_CLAIM_LABEL] == sub[pred_col]).sum()
        rows.append({
            group_col: group,
            "total": len(sub),
            "correct": int(correct),
            "accuracy": round(correct / len(sub), 4) if len(sub) else 0.0,
        })
    return pd.DataFrame(rows).sort_values("accuracy")


def label_confusion(y_true, y_pred, labels):
    """Pretty-print a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = "              " + "  ".join(f"{l:>14}" for l in labels)
    lines = [header]
    for i, row_label in enumerate(labels):
        row = "  ".join(f"{v:>14}" for v in cm[i])
        lines.append(f"{row_label:>14}  {row}")
    return "\n".join(lines)


# ── main analysis ────────────────────────────────────────────────────────────

def analyze(pred_path: Path, seen_drugs: set[str], buf: list[str]):
    """Analyze a single prediction file."""
    df = pd.read_csv(pred_path, dtype=str)
    model_name = pred_path.stem  # e.g. predictions_b1_nli_test

    _section(f"Model: {model_name}  ({len(df):,} rows)", buf)

    LABELS = sorted(df[C.COL_CLAIM_LABEL].dropna().unique())
    y_true = df[C.COL_CLAIM_LABEL].values
    y_pred = df["predicted_label"].values

    # ── Per-class F1 ────────────────────────────────────────────────────
    buf.append("Per-class F1:")
    report = classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0)
    buf.append(report)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    buf.append(f"Macro-F1: {macro_f1:.4f}")

    # ── Confusion matrix ────────────────────────────────────────────────
    buf.append("\nConfusion matrix:")
    buf.append(label_confusion(y_true, y_pred, LABELS))

    # ── Per-hallucination-type accuracy ─────────────────────────────────
    if C.COL_HALLUCINATION_TYPE in df.columns:
        _section("Per-hallucination-type accuracy", buf)
        ht = accuracy_table(df, C.COL_HALLUCINATION_TYPE)
        buf.append(ht.to_string(index=False))

        n_weak = min(3, len(ht))
        buf.append(f"\n  ⚠  {n_weak} weakest hallucination types:")
        for _, r in ht.head(n_weak).iterrows():
            buf.append(f"    {r[C.COL_HALLUCINATION_TYPE]:<30s}  acc={r['accuracy']:.4f}  (n={int(r['total'])})")

    # ── Per-difficulty accuracy ─────────────────────────────────────────
    if C.COL_DIFFICULTY in df.columns:
        _section("Per-difficulty accuracy", buf)
        diff = accuracy_table(df, C.COL_DIFFICULTY)
        buf.append(diff.to_string(index=False))

    # ── Seen vs unseen drugs ────────────────────────────────────────────
    if C.COL_DRUG_NAME in df.columns and seen_drugs:
        _section("Seen vs unseen drug accuracy", buf)
        df["_drug_lower"] = df[C.COL_DRUG_NAME].str.lower()
        df["_drug_split"] = df["_drug_lower"].apply(lambda d: "seen" if d in seen_drugs else "unseen")
        svu = accuracy_table(df, "_drug_split")
        buf.append(svu.to_string(index=False))
        df.drop(columns=["_drug_lower", "_drug_split"], inplace=True)

    return df


# ── entry point ──────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python 04_error_analysis.py <pred_file1> [pred_file2] ...")
        print("  e.g.: python 04_error_analysis.py results/predictions_b1_nli_test.csv results/predictions_b2_test.csv")
        sys.exit(1)

    pred_paths = [Path(p) for p in sys.argv[1:]]
    missing = [p for p in pred_paths if not p.exists()]
    if missing:
        print(f"ERROR: files not found: {', '.join(str(p) for p in missing)}", file=sys.stderr)
        sys.exit(1)

    seen_drugs = load_seen_drugs()
    print(f"Seen drugs (from TRAIN): {len(seen_drugs)}")

    lines: list[str] = []
    lines.append("PharmaConfuse — Error Analysis Report")
    lines.append(f"Prediction files: {', '.join(p.name for p in pred_paths)}")

    for pred_path in pred_paths:
        analyze(pred_path, seen_drugs, lines)

    report = "\n".join(lines)
    print(report)

    out = C.RESULTS_DIR / "04_error_analysis_report.txt"
    out.write_text(report, encoding="utf-8")
    print(f"\n✓ Report saved to {out}")


if __name__ == "__main__":
    main()
