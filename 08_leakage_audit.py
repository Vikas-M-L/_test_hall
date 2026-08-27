#!/usr/bin/env python3
"""
Script 08 — Leakage Audit (Phase 3.5)
=====================================
Empirically demonstrates the label leakage in the PharmaConfuse `evidence`
column and quantifies the "shortcut" accuracy available to a model that reads
`evidence` vs. one that only sees the claim.

Produces Table 1 of the paper:
  * evidence-only  TF-IDF+LogReg  macro-F1 / accuracy  (near-perfect => leak)
  * claim-only     TF-IDF+LogReg  macro-F1 / accuracy  (the honest-ish floor)
  * claim+evidence (the setup used by 03_train_classifier.py) => reproduces ~1.0
Plus: evidence-template -> label contingency, evidence_source x label crosstab,
and claim-template concentration per label.

Writes results/08_leakage_audit_report.txt.  Read-only w.r.t. data.
"""
import json
import sys
from pathlib import Path

# Windows consoles default to cp1252; force UTF-8 so unicode in the report prints.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

import config as C

BIN_LABELS = [C.CLAIM_LABEL_SUPPORTED, C.CLAIM_LABEL_CONTRADICTED] \
    if hasattr(C, "CLAIM_LABEL_SUPPORTED") else ["SUPPORTED", "CONTRADICTED"]
ALL_LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]

# Evidence templates that (as proven from 07_generate_targeted_data.py and the
# upstream generator) are synthesized deterministically from the label.
EVIDENCE_TEMPLATES = [
    "Claim matches ground truth",
    "No ground truth",
    "does not clearly match or contradict",
    'No drug named',
    "LASA confusion:",
    "Claim used",            # cdst "Correct use for ...: ... Claim used ...'s use instead."
]


def _section(buf: list[str], title: str):
    buf.append("\n" + "=" * 60)
    buf.append(f"  {title}")
    buf.append("=" * 60 + "\n")


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        print(f"ERROR: {path} not found — run 01_prepare_splits.py first.", file=sys.stderr)
        sys.exit(1)
    return pd.read_csv(path, dtype=str).fillna("")


def _fit_eval(train, tests, text_col, label_set, tag, buf, rows=None):
    """Fit TF-IDF+LogReg on train[text_col] -> claim_label; eval on each test split."""
    tr = train[train[C.COL_CLAIM_LABEL].isin(label_set)]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xtr = vec.fit_transform(tr[text_col])
    clf = LogisticRegression(max_iter=2000, n_jobs=-1)
    clf.fit(Xtr, tr[C.COL_CLAIM_LABEL].values)

    for name, df in tests:
        d = df[df[C.COL_CLAIM_LABEL].isin(label_set)]
        if len(d) == 0:
            buf.append(f"  [{tag}] {name}: (no rows for these labels)")
            continue
        y = d[C.COL_CLAIM_LABEL].values
        p = clf.predict(vec.transform(d[text_col]))
        mf1 = f1_score(y, p, average="macro", zero_division=0)
        acc = accuracy_score(y, p)
        buf.append(f"  [{tag:22s}] {name:10s}  macro-F1={mf1:.4f}   acc={acc:.4f}   (n={len(d):,})")
        if rows is not None:
            rows.append({"probe": tag, "split": name, "n": int(len(d)),
                         "macro_f1": round(float(mf1), 4),
                         "accuracy": round(float(acc), 4)})


def main():
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train = _load(C.TRAIN_CSV)
    test = _load(C.TEST_CSV)
    cdst = _load(C.CDST_TEST_CSV)
    tests = [("TEST", test), ("CDST_TEST", cdst)]

    buf: list[str] = []
    buf.append("PharmaConfuse — LEAKAGE AUDIT (Table 1 source)")
    buf.append(f"train={len(train):,}  test={len(test):,}  cdst_test={len(cdst):,}")

    # Machine-readable mirror of everything below, so the paper's tables are
    # generated from data rather than transcribed by hand.
    payload: dict = {"splits": {}, "shortcut": [], "templates": {},
                     "claim_concentration": {}}
    probe_rows = payload["shortcut"]

    # ── Split label distributions ────────────────────────────────────────────
    _section(buf, "0. LABEL DISTRIBUTIONS")
    for name, df in [("train", train)] + tests:
        buf.append(f"  {name:10s} " + str(df[C.COL_CLAIM_LABEL].value_counts().to_dict()))
        payload["splits"][name] = {
            "n": int(len(df)),
            "labels": {k: int(v) for k, v in
                       df[C.COL_CLAIM_LABEL].value_counts().to_dict().items()}}

    # ── Probe 1 & 2: shortcut classifiers ─────────────────────────────────────
    _section(buf, "1. SHORTCUT CLASSIFIERS  (TF-IDF + LogReg)")
    buf.append("  3-CLASS (SUPPORTED / CONTRADICTED / NOT_SUPPORTED):")
    _fit_eval(train, tests, C.COL_EVIDENCE,      ALL_LABELS, "evidence-only 3c", buf, probe_rows)
    _fit_eval(train, tests, C.COL_ATOMIC_CLAIM,  ALL_LABELS, "claim-only 3c",    buf, probe_rows)
    buf.append("")
    buf.append("  BINARY (SUPPORTED / CONTRADICTED, as 03_train_classifier.py):")
    _fit_eval(train, tests, C.COL_EVIDENCE,      BIN_LABELS, "evidence-only bin", buf, probe_rows)
    _fit_eval(train, tests, C.COL_ATOMIC_CLAIM,  BIN_LABELS, "claim-only bin",    buf, probe_rows)
    buf.append("")
    buf.append("  REFERENCE — leaky setup actually used by the repo (claim [SEP] evidence):")
    train2 = train.copy()
    for df in [train2, test, cdst]:
        df["_claim_evidence"] = "Claim: " + df[C.COL_ATOMIC_CLAIM] + " [SEP] Evidence: " + df[C.COL_EVIDENCE]
    _fit_eval(train2, [("TEST", test), ("CDST_TEST", cdst)], "_claim_evidence",
              ALL_LABELS, "claim+evidence 3c", buf, probe_rows)

    buf.append("")
    buf.append("  >> Interpretation: evidence-only >> claim-only, and evidence-only ~ claim+evidence.")
    buf.append("     The evidence string carries the label; the claim text does not (except templated synth claims).")

    # ── Probe 3: evidence template -> label ───────────────────────────────────
    _section(buf, "2. EVIDENCE TEMPLATE -> LABEL  (all splits combined)")
    allrows = pd.concat([train, test, cdst], ignore_index=True)
    buf.append(f"  {'template':46s} " + "  ".join(f"{l:>13s}" for l in ALL_LABELS))
    for tmpl in EVIDENCE_TEMPLATES:
        m = allrows[C.COL_EVIDENCE].str.contains(tmpl, regex=False, na=False)
        vc = allrows.loc[m, C.COL_CLAIM_LABEL].value_counts().to_dict()
        buf.append(f"  {tmpl:46s} " + "  ".join(f"{vc.get(l,0):>13d}" for l in ALL_LABELS))
        payload["templates"][tmpl] = {l: int(vc.get(l, 0)) for l in ALL_LABELS}
    n_placeholder = allrows[C.COL_EVIDENCE].str.contains(
        "|".join(EVIDENCE_TEMPLATES), regex=True, na=False).sum()
    buf.append(f"\n  Rows whose evidence matches >=1 template: {n_placeholder:,} / {len(allrows):,} "
               f"({100*n_placeholder/len(allrows):.1f}%)")
    payload["template_coverage"] = {"matched": int(n_placeholder), "total": int(len(allrows))}

    # ── Probe 4: evidence_source x label ──────────────────────────────────────
    _section(buf, "3. evidence_source x claim_label")
    for name, df in [("train", train)] + tests:
        if C.COL_EVIDENCE_SOURCE in df.columns:
            ct = pd.crosstab(df[C.COL_EVIDENCE_SOURCE], df[C.COL_CLAIM_LABEL])
            buf.append(f"  --- {name} ---")
            buf.append(ct.to_string())
            buf.append("")

    # ── Probe 5: claim-template concentration ─────────────────────────────────
    _section(buf, "4. CLAIM-TEXT CONCENTRATION PER LABEL (train)")
    buf.append("  (few distinct claim strings covering a large fraction => templated/leaky claim structure)")
    for lab, g in train.groupby(C.COL_CLAIM_LABEL):
        vc = g[C.COL_ATOMIC_CLAIM].value_counts()
        buf.append(f"  {lab:14s} n={len(g):>5,}  distinct={len(vc):>5,}  "
                   f"top-1 share={vc.iloc[0]/len(g):.3f}  top-10 share={vc.iloc[:10].sum()/len(g):.3f}")
        payload["claim_concentration"][lab] = {
            "n": int(len(g)), "distinct": int(len(vc)),
            "top1_share": round(float(vc.iloc[0] / len(g)), 4),
            "top10_share": round(float(vc.iloc[:10].sum() / len(g)), 4)}

    report = "\n".join(buf)
    print(report)
    out = C.RESULTS_DIR / "08_leakage_audit_report.txt"
    out.write_text(report, encoding="utf-8")
    (C.RESULTS_DIR / "08_leakage_audit.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nOK: wrote {out} and 08_leakage_audit.json")


if __name__ == "__main__":
    main()
