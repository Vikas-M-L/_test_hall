#!/usr/bin/env python3
"""
Script 11 — Build the leakage-controlled ("honest") dataset  (Workstream A2-A6)
==============================================================================
Transforms the frozen splits into a benchmark where high scores require genuine
reasoning, not shortcut exploitation. It does NOT re-split (the test / cdst_test
design is deliberate and worth preserving); it cleans and re-grounds in place.

Actions
-------
A2  Honest input contract: add ``nli_premise`` (KB-derived, label-independent)
    and ``nli_hypothesis`` (= atomic_claim). The leaky ``evidence`` column is
    retained ONLY as an oracle for the leakage audit — never as a model input.
A3  Remove train->eval leakage: drop TRAIN rows whose atomic_claim also appears
    in validation / test / cdst_test.
A4  Clean poisoned synthetic rows:
      * LASA class-collision: CONTRADICTED LASA rows whose injected "wrong" class
        equals the drug's TRUE class (mislabeled) -> dropped.
      * NEAR_REAL is_lasa fix: set is_lasa=True (they are confusable by design).
A5  Provenance hygiene: emit an explicit ``INPUT_COLUMNS`` allow-list so no
    metadata (confidence, evidence_source, llm_source, schema_batch, ...) leaks.
A6  Re-freeze to data/honest/ with SHA-256 fingerprints + a cleaning report.

Original data/frozen/ is left untouched (it is the leaky reference for Table 1).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

import config as C
from kb.drug_kb import DrugKB, normalize
from kb.premise import build_premise
from guardx.claims import nli_hypothesis

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

HONEST_DIR = C.DATA_DIR / "honest"

# The ONLY columns a model is allowed to consume as input (A5).
INPUT_COLUMNS = ["nli_premise", "nli_hypothesis", C.COL_QUESTION]
# Label + analysis columns kept for evaluation/ablation (never fed as features).
KEEP_META = [
    C.COL_CLAIM_LABEL, C.COL_HALLUCINATION_TYPE, C.COL_ENTITY_TYPE, C.COL_DIFFICULTY,
    C.COL_DRUG_NAME, C.COL_IS_LASA, C.COL_EXAMPLE_ID, "drug_seen_in_train",
    "claim_label_ambiguous",
    "quality_flag", C.COL_ATOMIC_CLAIM,  # original claim text (display / reporting)
    C.COL_EVIDENCE,  # evidence kept as oracle only, clearly not in INPUT_COLUMNS
]


def _toks(s: str) -> set[str]:
    return {w for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if len(w) > 3}


def is_class_collision(desc: str, true_class: str) -> bool:
    """True if the claimed descriptor is (near-)identical to the drug's real class."""
    d, t = str(desc).lower().strip(), str(true_class).lower().strip()
    if not d or not t:
        return False
    if d in t or t in d:
        return True
    A, B = _toks(desc), _toks(true_class)
    if not A or not B:
        return False
    return len(A & B) / len(A | B) >= 0.6


def _claimed_desc(claim: str) -> str:
    return claim.split(":", 1)[1].strip() if ":" in claim else ""


def _fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


def main():
    HONEST_DIR.mkdir(parents=True, exist_ok=True)
    kb = DrugKB.load()

    splits = {
        "train": pd.read_csv(C.TRAIN_CSV, dtype=str).fillna(""),
        "validation": pd.read_csv(C.VALIDATION_CSV, dtype=str).fillna(""),
        "test": pd.read_csv(C.TEST_CSV, dtype=str).fillna(""),
        "cdst_test": pd.read_csv(C.CDST_TEST_CSV, dtype=str).fillna(""),
    }
    report: list[str] = ["HONEST DATASET BUILD — cleaning report", "=" * 44]
    for k, v in splits.items():
        report.append(f"  {k:11s} input rows: {len(v):,}")

    # Machine-readable mirror, so the paper quotes these counts as generated
    # macros rather than transcribing them from the text report.
    stats: dict = {"input_rows": {k: int(len(v)) for k, v in splits.items()},
                   "collisions_dropped": {}, "near_real_lasa_fixed": {},
                   "anaphora_resolved": {}}

    # ── A7: flag claims whose text cannot determine the label ─────────────────
    # A handful of content-free boilerplate sentences ("This action underlies its
    # therapeutic effects.") were emitted for many different drugs and annotated
    # inconsistently, so the SAME claim string carries two or three different
    # labels. No model can be right on all of them: this is an annotation
    # ceiling, not a modelling failure. Computed over the raw corpus before any
    # row is dropped, so the flag is a stable property of the annotation, and
    # reported as a slice rather than silently removed.
    _raw_all = pd.concat(splits.values(), ignore_index=True)
    _per_claim = _raw_all.groupby(C.COL_ATOMIC_CLAIM)[C.COL_CLAIM_LABEL].nunique()
    ambiguous_claims = set(_per_claim[_per_claim > 1].index)
    n_amb_rows = int(_raw_all[C.COL_ATOMIC_CLAIM].isin(ambiguous_claims).sum())
    report.append(
        f"\nA7  claim strings carrying >1 label: {len(ambiguous_claims):,} "
        f"(affecting {n_amb_rows:,}/{len(_raw_all):,} rows, "
        f"{100 * n_amb_rows / len(_raw_all):.1f}%)")
    report.append("    flagged as claim_label_ambiguous — kept, but reported as a")
    report.append("    separate slice; they bound the achievable score from above.")
    stats["ambiguous"] = {"claim_strings": len(ambiguous_claims),
                          "rows": n_amb_rows, "total_rows": int(len(_raw_all)),
                          "pct": round(100 * n_amb_rows / len(_raw_all), 1)}

    # ── A4: clean poisoned LASA class-collision rows ──────────────────────────
    report.append("\nA4  LASA class-collision removal (mislabeled CONTRADICTED):")
    for name, df in splits.items():
        flag = pd.Series("", index=df.index)
        mask_lasa = (df[C.COL_ENTITY_TYPE].str.upper() == "LASA_CONFUSABLE") & \
                    (df[C.COL_CLAIM_LABEL] == "CONTRADICTED")
        drop_idx = []
        for i in df[mask_lasa].index:
            dn = df.at[i, C.COL_DRUG_NAME]
            if not kb.is_real(dn):
                continue
            true_class = kb.lookup(dn)["drug_class"] or ""
            if is_class_collision(_claimed_desc(df.at[i, C.COL_ATOMIC_CLAIM]), true_class):
                flag.at[i] = "lasa_class_collision"
                drop_idx.append(i)
        df["quality_flag"] = flag
        splits[name] = df.drop(index=drop_idx).reset_index(drop=True)
        report.append(f"    {name:11s} removed {len(drop_idx)} collision rows")
        stats["collisions_dropped"][name] = len(drop_idx)

    # ── A4: NEAR_REAL is_lasa fix ─────────────────────────────────────────────
    for name, df in splits.items():
        nr = df[C.COL_ENTITY_TYPE].str.upper() == "NEAR_REAL"
        n_fix = int((nr & (df[C.COL_IS_LASA] != "True")).sum())
        df.loc[nr, C.COL_IS_LASA] = "True"
        if n_fix:
            report.append(f"A4  {name:11s} set is_lasa=True on {n_fix} NEAR_REAL rows")
        stats["near_real_lasa_fixed"][name] = n_fix

    # ── A3: remove train->eval claim overlap ──────────────────────────────────
    eval_claims = set()
    for k in ("validation", "test", "cdst_test"):
        eval_claims |= set(splits[k][C.COL_ATOMIC_CLAIM])
    tr = splits["train"]
    overlap_mask = tr[C.COL_ATOMIC_CLAIM].isin(eval_claims)
    report.append(f"\nA3  train rows whose claim appears in an eval split: {int(overlap_mask.sum())} -> dropped")
    splits["train"] = tr[~overlap_mask].reset_index(drop=True)
    stats["train_eval_overlap_dropped"] = int(overlap_mask.sum())

    # ── A3: drug_seen_in_train flag (group-wise analysis) ─────────────────────
    train_drugs = {normalize(d) for d in splits["train"][C.COL_DRUG_NAME]}
    for name, df in splits.items():
        df["drug_seen_in_train"] = df[C.COL_DRUG_NAME].map(
            lambda d: normalize(d) in train_drugs)
        if name != "train":
            seen = int(df["drug_seen_in_train"].sum())
            report.append(f"    {name:11s} drug_seen_in_train: {seen}/{len(df)} "
                          f"({100*seen/max(1,len(df)):.0f}%)")

    # ── A2: honest premise + hypothesis (KB-derived, no evidence) ─────────────
    report.append("\nA2  honest NLI premise built from KB (drops leaky `evidence` from inputs)")
    report.append("    nli_hypothesis = atomic_claim with leading anaphora resolved to the")
    report.append("    subject drug (a bare-pronoun hypothesis is un-judgeable by NLI).")
    for name, df in splits.items():
        df["claim_label_ambiguous"] = df[C.COL_ATOMIC_CLAIM].isin(ambiguous_claims)
        df["nli_premise"] = df[C.COL_DRUG_NAME].map(lambda d: build_premise(d, kb))
        df["nli_hypothesis"] = [
            nli_hypothesis(c, d)
            for c, d in zip(df[C.COL_ATOMIC_CLAIM], df[C.COL_DRUG_NAME])
        ]
        n_res = int((df["nli_hypothesis"] != df[C.COL_ATOMIC_CLAIM]).sum())
        report.append(f"    {name:11s} anaphora resolved in {n_res}/{len(df)} claims "
                      f"({100*n_res/max(1,len(df)):.0f}%)")
        stats["anaphora_resolved"][name] = {
            "n": n_res, "of": int(len(df)),
            "pct": round(100 * n_res / max(1, len(df)), 1)}

    # ── A6: write honest splits + fingerprints ────────────────────────────────
    report.append("\nA6  writing honest splits to data/honest/ :")
    keep_cols_present = None
    fps = {}
    for name, df in splits.items():
        cols = [c for c in (INPUT_COLUMNS + KEEP_META) if c in df.columns]
        keep_cols_present = cols
        out = df[cols].copy()
        path = HONEST_DIR / f"{name}.csv"
        out.to_csv(path, index=False)
        fp = _fingerprint(out)
        fps[name] = {"rows": len(out), "sha256": fp}
        (HONEST_DIR / f"{name}.fingerprint.json").write_text(
            json.dumps({"split": name, "rows": len(out), "sha256": fp,
                        "input_columns": INPUT_COLUMNS}, indent=2), encoding="utf-8")
        report.append(f"    {name:11s} -> {path.name:16s} rows={len(out):,}  sha256={fp[:16]}…")

    report.append(f"\nINPUT_COLUMNS (allow-list, A5): {INPUT_COLUMNS}")
    report.append(f"columns written: {keep_cols_present}")
    report.append("\nNOTE: `evidence` is written for the leakage audit ONLY; it is NOT in INPUT_COLUMNS.")

    (C.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    rep_txt = "\n".join(report)
    (C.RESULTS_DIR / "11_honest_build_report.txt").write_text(rep_txt, encoding="utf-8")
    stats["fingerprints"] = fps
    (C.RESULTS_DIR / "11_honest_build_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    print(rep_txt)
    print(f"\nOK: wrote {HONEST_DIR}, results/11_honest_build_report.txt "
          f"and 11_honest_build_stats.json")


if __name__ == "__main__":
    main()
