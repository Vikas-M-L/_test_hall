#!/usr/bin/env python3
"""
Script 00 — Data Audit (Phase 0)
Prints every column, split counts, label / hallucination-type / difficulty
distributions, duplicate + leakage check, flags placeholder "evidence" rows,
and counts unseen drugs.  Writes results/00_data_audit_report.txt.
"""
import sys
from io import StringIO
from pathlib import Path

import pandas as pd

import config as C

# ── helpers ──────────────────────────────────────────────────────────────────

def _section(title: str, buf: list[str]):
    buf.append(f"\n{'='*60}")
    buf.append(f"  {title}")
    buf.append(f"{'='*60}\n")


def _df_to_str(df: pd.DataFrame) -> str:
    return df.to_string(index=False) if len(df) else "(empty)"


# ── main ─────────────────────────────────────────────────────────────────────

def audit(csv_path: Path = C.RAW_CSV) -> str:
    lines: list[str] = []

    # ── Load ─────────────────────────────────────────────────────────────
    if not csv_path.exists():
        print(f"ERROR: {csv_path} not found.  Place your CSV there first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(csv_path, dtype=str)
    lines.append(f"PharmaConfuse data audit  —  {csv_path.name}")
    lines.append(f"Rows: {len(df):,}   Columns: {len(df.columns)}")

    # ── 1. Column inventory ─────────────────────────────────────────────
    _section("1. COLUMN INVENTORY", lines)
    for i, col in enumerate(df.columns, 1):
        nuniq = df[col].nunique()
        nnull = df[col].isna().sum()
        lines.append(f"  {i:>2}. {col:<30s}  unique={nuniq:<6}  nulls={nnull}")

    # ── 2. Split counts ─────────────────────────────────────────────────
    _section("2. SPLIT COUNTS", lines)
    if C.COL_SPLIT in df.columns:
        split_counts = df[C.COL_SPLIT].value_counts().sort_index()
        lines.append(_df_to_str(split_counts.reset_index().rename(columns={C.COL_SPLIT: "split", "count": "rows"})))
    else:
        lines.append(f"  WARNING: column '{C.COL_SPLIT}' not found — no split info available.")

    # ── 3. Label distribution ───────────────────────────────────────────
    _section("3. CLAIM-LABEL DISTRIBUTION", lines)
    if C.COL_CLAIM_LABEL in df.columns:
        lines.append(_df_to_str(
            df[C.COL_CLAIM_LABEL].value_counts().reset_index().rename(columns={C.COL_CLAIM_LABEL: "label", "count": "rows"})
        ))
    else:
        lines.append(f"  WARNING: column '{C.COL_CLAIM_LABEL}' not found.")

    # ── 4. Hallucination-type distribution ──────────────────────────────
    _section("4. HALLUCINATION-TYPE DISTRIBUTION", lines)
    if C.COL_HALLUCINATION_TYPE in df.columns:
        lines.append(_df_to_str(
            df[C.COL_HALLUCINATION_TYPE].value_counts().reset_index().rename(columns={C.COL_HALLUCINATION_TYPE: "halluc_type", "count": "rows"})
        ))
    else:
        lines.append(f"  WARNING: column '{C.COL_HALLUCINATION_TYPE}' not found.")

    # ── 5. Difficulty distribution ──────────────────────────────────────
    _section("5. DIFFICULTY DISTRIBUTION", lines)
    if C.COL_DIFFICULTY in df.columns:
        lines.append(_df_to_str(
            df[C.COL_DIFFICULTY].value_counts().reset_index().rename(columns={C.COL_DIFFICULTY: "difficulty", "count": "rows"})
        ))
    else:
        lines.append(f"  WARNING: column '{C.COL_DIFFICULTY}' not found.")

    # ── 6. Entity-type distribution ─────────────────────────────────────
    _section("6. ENTITY-TYPE DISTRIBUTION", lines)
    if C.COL_ENTITY_TYPE in df.columns:
        lines.append(_df_to_str(
            df[C.COL_ENTITY_TYPE].value_counts().reset_index().rename(columns={C.COL_ENTITY_TYPE: "entity_type", "count": "rows"})
        ))
    else:
        lines.append(f"  WARNING: column '{C.COL_ENTITY_TYPE}' not found.")

    # ── 7. Duplicate check ──────────────────────────────────────────────
    _section("7. DUPLICATE CHECK", lines)
    dup_cols = [c for c in [C.COL_ATOMIC_CLAIM, C.COL_CLAIM_LABEL, C.COL_DRUG_NAME] if c in df.columns]
    if dup_cols:
        n_dup = df.duplicated(subset=dup_cols, keep=False).sum()
        lines.append(f"  Rows sharing same ({', '.join(dup_cols)}): {n_dup}")
        if n_dup > 0:
            dups = df[df.duplicated(subset=dup_cols, keep=False)].sort_values(dup_cols)
            lines.append(_df_to_str(dups[dup_cols + [C.COL_SPLIT]].head(20)))
    else:
        lines.append("  Skipped — none of the expected key columns present.")

    # ── 8. Train→test / train→cdst_test leakage ────────────────────────
    _section("8. LEAKAGE CHECK (train atomic_claim in test / cdst_test)", lines)
    if C.COL_SPLIT in df.columns and C.COL_ATOMIC_CLAIM in df.columns:
        train_claims = set(df.loc[df[C.COL_SPLIT] == C.SPLIT_TRAIN, C.COL_ATOMIC_CLAIM])
        for split_label, split_name in [(C.SPLIT_TEST, "TEST"), (C.SPLIT_CDST_TEST, "CDST_TEST")]:
            test_claims = set(df.loc[df[C.COL_SPLIT] == split_label, C.COL_ATOMIC_CLAIM])
            overlap = train_claims & test_claims
            lines.append(f"  {split_name}: {len(overlap)} claims also in TRAIN" + ("  ⚠️  LEAKAGE" if overlap else "  ✓  clean"))
            if overlap:
                for c in sorted(overlap)[:10]:
                    lines.append(f"    • {c[:120]}")
    else:
        lines.append("  Skipped — missing split or atomic_claim column.")

    # ── 9. Placeholder / empty evidence rows ────────────────────────────
    _section("9. PLACEHOLDER / EMPTY EVIDENCE ROWS", lines)
    if C.COL_EVIDENCE in df.columns:
        placeholder_patterns = ["claim matches ground truth", "no evidence", "n/a", "none", "placeholder"]
        mask = df[C.COL_EVIDENCE].isna() | df[C.COL_EVIDENCE].str.strip().eq("") | df[C.COL_EVIDENCE].str.lower().str.contains("|".join(placeholder_patterns), na=False)
        n_placeholder = mask.sum()
        lines.append(f"  Rows with empty or placeholder evidence: {n_placeholder} ({n_placeholder/len(df)*100:.1f}%)")
        if n_placeholder > 0:
            examples = df.loc[mask, [C.COL_DRUG_NAME, C.COL_ATOMIC_CLAIM, C.COL_EVIDENCE]].head(10)
            lines.append(_df_to_str(examples))
    else:
        lines.append(f"  WARNING: column '{C.COL_EVIDENCE}' not found.")

    # ── 10. Unseen drug count (drugs only in test / cdst_test) ──────────
    _section("10. UNSEEN-DRUG COUNT", lines)
    if C.COL_DRUG_NAME in df.columns and C.COL_SPLIT in df.columns:
        train_drugs = set(df.loc[df[C.COL_SPLIT].isin([C.SPLIT_TRAIN, C.SPLIT_VALIDATION]), C.COL_DRUG_NAME].dropna())
        for split_label, split_name in [(C.SPLIT_TEST, "TEST"), (C.SPLIT_CDST_TEST, "CDST_TEST")]:
            test_drugs = set(df.loc[df[C.COL_SPLIT] == split_label, C.COL_DRUG_NAME].dropna())
            unseen = test_drugs - train_drugs
            lines.append(f"  {split_name}: {len(unseen)} drugs not in TRAIN+VAL" + (f"  ({', '.join(sorted(unseen)[:15])}{'...' if len(unseen)>15 else ''})" if unseen else ""))
    else:
        lines.append("  Skipped — missing drug_name or split column.")

    # ── 11. LASA rows summary ───────────────────────────────────────────
    _section("11. LASA-CONFUSABLE ROWS", lines)
    if C.COL_ENTITY_TYPE in df.columns:
        lasa = df[df[C.COL_ENTITY_TYPE].str.upper() == "LASA_CONFUSABLE"]
        lines.append(f"  Total LASA_CONFUSABLE rows: {len(lasa)}")
        if len(lasa) and C.COL_DRUG_NAME in df.columns:
            lines.append(f"  Unique drug names: {lasa[C.COL_DRUG_NAME].nunique()}")
            lines.append(f"  Drug names: {', '.join(sorted(lasa[C.COL_DRUG_NAME].unique()))}")
    else:
        lines.append(f"  WARNING: column '{C.COL_ENTITY_TYPE}' not found.")

    return "\n".join(lines)


if __name__ == "__main__":
    report = audit()
    print(report)

    out_path = C.RESULTS_DIR / "00_data_audit_report.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"\n✓ Report saved to {out_path}")
