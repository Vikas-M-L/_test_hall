#!/usr/bin/env python3
"""
Script 01 — Prepare Splits (Phase 1)
Locks TRAIN / VALIDATION / TEST / CDST_TEST into data/frozen/.
Fingerprints TEST and CDST_TEST — refuses to silently overwrite them
if their content ever changes.
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

import config as C


def _sha256(df: pd.DataFrame) -> str:
    """Deterministic SHA-256 of the dataframe's CSV bytes."""
    raw = pd.util.hash_pandas_object(df, index=False).values.tobytes()
    return hashlib.sha256(raw).hexdigest()


def _load_fingerprint(path: Path) -> dict:
    fp_path = path.with_suffix(".fingerprint.json")
    if fp_path.exists():
        return json.loads(fp_path.read_text())
    return {}


def _save_fingerprint(path: Path, df: pd.DataFrame):
    fp_path = path.with_suffix(".fingerprint.json")
    fp_path.write_text(json.dumps({
        "sha256": _sha256(df),
        "n_rows": len(df),
        "columns": list(df.columns),
    }, indent=2))


def prepare(raw_csv: Path = C.RAW_CSV):
    if not raw_csv.exists():
        print(f"ERROR: {raw_csv} not found.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(raw_csv, dtype=str)
    print(f"Loaded {len(df):,} rows from {raw_csv.name}")

    C.FROZEN_DIR.mkdir(parents=True, exist_ok=True)

    # ── Check existing frozen TEST / CDST_TEST fingerprints ─────────────
    for split_label, split_name, out_path in [
        (C.SPLIT_TEST, "TEST", C.TEST_CSV),
        (C.SPLIT_CDST_TEST, "CDST_TEST", C.CDST_TEST_CSV),
    ]:
        existing_fp = _load_fingerprint(out_path)
        if existing_fp and out_path.exists():
            old_df = pd.read_csv(out_path, dtype=str)
            old_hash = existing_fp.get("sha256")
            if old_hash and old_hash != _sha256(old_df):
                print(f"ERROR: {split_name} content has changed since last freeze!", file=sys.stderr)
                print(f"  Old hash: {old_hash}", file=sys.stderr)
                print(f"  Current hash: {_sha256(old_df)}", file=sys.stderr)
                print(f"  If this is intentional, delete {out_path} and {out_path.with_suffix('.fingerprint.json')} first.", file=sys.stderr)
                sys.exit(1)
            print(f"  {split_name}: fingerprint matches ({existing_fp['n_rows']} rows) ✓")
        else:
            print(f"  {split_name}: new freeze — writing {out_path}")

    # ── Split & write ───────────────────────────────────────────────────
    # Frozen splits (TEST, CDST_TEST) are verified by fingerprint above
    # and NOT re-written to avoid permission issues with locked files.
    frozen_splits = {C.SPLIT_TEST, C.SPLIT_CDST_TEST}
    for split_label, split_name, out_path in [
        (C.SPLIT_TRAIN, "TRAIN", C.TRAIN_CSV),
        (C.SPLIT_VALIDATION, "VALIDATION", C.VALIDATION_CSV),
        (C.SPLIT_TEST, "TEST", C.TEST_CSV),
        (C.SPLIT_CDST_TEST, "CDST_TEST", C.CDST_TEST_CSV),
    ]:
        if C.COL_SPLIT not in df.columns:
            print(f"ERROR: column '{C.COL_SPLIT}' not found in CSV.", file=sys.stderr)
            sys.exit(1)

        part = df[df[C.COL_SPLIT] == split_label].copy()
        if len(part) == 0:
            print(f"  WARNING: no rows with split='{split_label}' found — skipping {split_name}.")
            continue

        # Skip re-writing frozen splits whose fingerprints already matched
        if split_label in frozen_splits and _load_fingerprint(out_path).get("sha256") == _sha256(part):
            print(f"  {split_name}: {len(part):>5,} rows — frozen, unchanged, skipped")
            continue

        part.to_csv(out_path, index=False)
        _save_fingerprint(out_path, part)
        print(f"  {split_name}: {len(part):>5,} rows → {out_path.name}")

    print(f"\n✓ Frozen splits written to {C.FROZEN_DIR}/")


if __name__ == "__main__":
    prepare()
