#!/usr/bin/env python3
"""
Steps 3+4 — Compare B1 vs B2 and identify failure modes.
Generates a comprehensive comparison across TEST, CDST_TEST,
per-hallucination-type, per-difficulty, seen-vs-unseen drugs.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, f1_score
from pathlib import Path

import config as C

LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]
BIN_LABELS = ["SUPPORTED", "CONTRADICTED"]  # for binary comparison


def load_predictions(model_tag: str, split: str) -> pd.DataFrame:
    path = C.RESULTS_DIR / f"predictions_{model_tag}_{split}.csv"
    if not path.exists():
        print(f"  ⚠ Missing: {path.name}")
        return pd.DataFrame()
    df = pd.read_csv(path, dtype=str)
    df["model"] = model_tag
    return df


def is_placeholder_evidence(row):
    ev = str(row.get(C.COL_EVIDENCE, ""))
    return "Claim matches ground truth" in ev or "No ground truth" in ev or ev.strip() == ""


def compute_metrics(y_true, y_pred, labels):
    """Return dict of metrics."""
    report = classification_report(y_true, y_pred, labels=labels, digits=4, zero_division=0, output_dict=True)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return {"macro_f1": macro_f1, "report": report}


def per_group_accuracy(df, group_col, pred_col="predicted_label"):
    """Compute accuracy per group."""
    rows = []
    for group, sub in df.groupby(group_col):
        correct = (sub[C.COL_CLAIM_LABEL] == sub[pred_col]).sum()
        rows.append({
            group_col: group,
            "n": len(sub),
            "correct": int(correct),
            "accuracy": round(correct / len(sub), 4) if len(sub) else 0,
        })
    return pd.DataFrame(rows).sort_values("accuracy")


def compare_split(models, split, split_name):
    """Full comparison on one split."""
    print(f"\n{'='*70}")
    print(f"  {split_name}")
    print(f"{'='*70}")

    dfs = {}
    for m in models:
        df = load_predictions(m, split)
        if len(df):
            dfs[m] = df

    if not dfs:
        print("No predictions found.")
        return

    # ── Overall Macro-F1 ────────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("  OVERALL MACRO-F1")
    print(f"{'─'*40}")
    for m, df in dfs.items():
        y_true = df[C.COL_CLAIM_LABEL].values
        y_pred = df["predicted_label"].values
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        report = classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0)
        print(f"\n  {m}:")
        for line in report.split("\n"):
            print(f"  {line}")

    # ── Per-hallucination-type accuracy ─────────────────────────────────
    print(f"\n{'─'*40}")
    print("  PER-HALLUCINATION-TYPE ACCURACY")
    print(f"{'─'*40}")
    if C.COL_HALLUCINATION_TYPE in list(dfs.values())[0].columns:
        # Build comparison table
        all_types = set()
        metrics = {}
        for m, df in dfs.items():
            acc = per_group_accuracy(df, C.COL_HALLUCINATION_TYPE)
            metrics[m] = acc.set_index(C.COL_HALLUCINATION_TYPE)["accuracy"]
            all_types.update(acc[C.COL_HALLUCINATION_TYPE].values)

        comparison = pd.DataFrame()
        for m in models:
            if m in metrics:
                comparison[m] = metrics[m]
        comparison = comparison.fillna(0).sort_index()

        print(f"\n  {'hallucination_type':<30s}", end="")
        for m in models:
            print(f"  {m:>20s}", end="")
        print()
        for ht in comparison.index:
            print(f"  {ht:<30s}", end="")
            for m in models:
                val = comparison.loc[ht, m] if m in comparison.columns else 0
                print(f"  {val:>20.4f}", end="")
            print()

        # Find failure modes
        print(f"\n  ⚠ FAILURE MODES (accuracy < 0.70):")
        for m in models:
            if m in comparison.columns:
                weak = comparison[comparison[m] < 0.70].sort_values(m)
                if len(weak):
                    for ht in weak.index:
                        n_rows = len(dfs[m][dfs[m][C.COL_HALLUCINATION_TYPE] == ht])
                        print(f"    {m}: {ht:<30s} acc={comparison.loc[ht, m]:.4f}  (n={n_rows})")

    # ── Per-difficulty accuracy ─────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("  PER-DIFFICULTY ACCURACY")
    print(f"{'─'*40}")
    if C.COL_DIFFICULTY in list(dfs.values())[0].columns:
        metrics = {}
        for m, df in dfs.items():
            acc = per_group_accuracy(df, C.COL_DIFFICULTY)
            metrics[m] = acc.set_index(C.COL_DIFFICULTY)["accuracy"]

        all_diffs = sorted(set().union(*[set(v.index) for v in metrics.values()]))
        print(f"\n  {'difficulty':<15s}", end="")
        for m in models:
            print(f"  {m:>20s}", end="")
        print()
        for d in all_diffs:
            print(f"  {d:<15s}", end="")
            for m in models:
                val = metrics[m].get(d, 0) if m in metrics else 0
                print(f"  {val:>20.4f}", end="")
            print()

    # ── Seen vs unseen drugs ────────────────────────────────────────────
    print(f"\n{'─'*40}")
    print("  SEEN VS UNSEEN DRUG ACCURACY")
    print(f"{'─'*40}")
    if C.COL_DRUG_NAME in list(dfs.values())[0].columns:
        train_path = C.TRAIN_CSV
        if train_path.exists():
            train = pd.read_csv(train_path, dtype=str)
            seen_drugs = set(train[C.COL_DRUG_NAME].dropna().str.lower())

            for m, df in dfs.items():
                df["_drug_lower"] = df[C.COL_DRUG_NAME].str.lower()
                df["_drug_split"] = df["_drug_lower"].apply(lambda d: "seen" if d in seen_drugs else "unseen")
                svu = per_group_accuracy(df, "_drug_split")
                print(f"\n  {m}:")
                for _, r in svu.iterrows():
                    print(f"    {r['_drug_split']:<8s} n={int(r['n']):>5}  acc={r['accuracy']:.4f}")
                df.drop(columns=["_drug_lower", "_drug_split"], inplace=True)


def main():
    models = ["b1_nli", "b2_fast", "b3_fast"]

    print("PharmaConfuse — B1 vs B2 Comparison & Failure Mode Analysis")
    print(f"Models: {', '.join(models)}")

    # ── TEST ────────────────────────────────────────────────────────────
    compare_split(models, "test", "TEST")

    # ── CDST_TEST ──────────────────────────────────────────────────────
    compare_split(models, "cdst_test", "CDST_TEST")

    # ── Summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("  SUMMARY — FAILURE MODE IDENTIFICATION")
    print(f"{'='*70}")

    for split_name, split in [("TEST", "test"), ("CDST_TEST", "cdst_test")]:
        print(f"\n  {split_name}:")
        for m in models:
            df = load_predictions(m, split)
            if not len(df):
                continue
            f1 = f1_score(df[C.COL_CLAIM_LABEL], df["predicted_label"], average="macro", zero_division=0)
            print(f"    {m:<12s} macro-F1 = {f1:.4f}")

            if C.COL_HALLUCINATION_TYPE in df.columns:
                acc = per_group_accuracy(df, C.COL_HALLUCINATION_TYPE)
                weak = acc[acc["accuracy"] < 0.70].sort_values("accuracy")
                if len(weak):
                    for _, r in weak.iterrows():
                        print(f"      ⚠ {r[C.COL_HALLUCINATION_TYPE]:<30s} acc={r['accuracy']:.4f}  (n={int(r['n'])})")


if __name__ == "__main__":
    main()
