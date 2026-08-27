#!/usr/bin/env python3
"""
Script 05 — Build Challenge Set (Phase 5)
Builds an explicit Easy / Medium / Hard tiered evaluation file from frozen TEST.
"""
import sys
from pathlib import Path

import pandas as pd

import config as C


def build_challenge_set(test_csv: Path = C.TEST_CSV):
    if not test_csv.exists():
        print(f"ERROR: {test_csv} not found — run 01_prepare_splits.py first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(test_csv, dtype=str)
    print(f"Loaded {len(df):,} rows from {test_csv.name}")

    # ── Use existing difficulty column if present ────────────────────────
    if C.COL_DIFFICULTY not in df.columns:
        print(f"WARNING: column '{C.COL_DIFFICULTY}' not found — cannot tier. Writing flat file.")
        out_path = C.RESULTS_DIR / "challenge_set.csv"
        C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"✓ Saved to {out_path}")
        return

    tiers = df[C.COL_DIFFICULTY].value_counts().to_dict()
    print("Difficulty tiers found:")
    for tier, count in sorted(tiers.items()):
        print(f"  {tier}: {count}")

    # ── Write full challenge set ────────────────────────────────────────
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = C.RESULTS_DIR / "challenge_set.csv"
    df.to_csv(out_path, index=False)
    print(f"\n✓ Full challenge set saved to {out_path}")

    # ── Write per-tier files ────────────────────────────────────────────
    for tier in sorted(tiers.keys()):
        tier_df = df[df[C.COL_DIFFICULTY] == tier]
        tier_path = C.RESULTS_DIR / f"challenge_set_{tier}.csv"
        tier_df.to_csv(tier_path, index=False)
        print(f"  {tier}: {len(tier_df):>5} rows → {tier_path.name}")

    # ── Summary stats per tier ──────────────────────────────────────────
    print("\nPer-tier label distribution:")
    for tier in sorted(tiers.keys()):
        tier_df = df[df[C.COL_DIFFICULTY] == tier]
        dist = tier_df[C.COL_CLAIM_LABEL].value_counts()
        parts = ", ".join(f"{label}: {count}" for label, count in dist.items())
        print(f"  {tier}: {parts}")

        if C.COL_HALLUCINATION_TYPE in tier_df.columns:
            ht_dist = tier_df[C.COL_HALLUCINATION_TYPE].value_counts()
            print(f"    hallucination types: {len(ht_dist)} unique")
            for ht, count in ht_dist.head(5).items():
                print(f"      {ht}: {count}")

    print(f"\n✓ Challenge set built: {len(df):,} rows across {len(tiers)} tiers")


if __name__ == "__main__":
    build_challenge_set()
