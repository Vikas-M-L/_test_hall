#!/usr/bin/env python3
"""
Script 02 — NLI Baseline (Phase 2, B1)
Zero-shot BART-large-MNLI, no training.
Evaluates on TEST + CDST_TEST.
Uses raw batched tensor ops for CPU speed.
Maps all 3 NLI outputs: entailment→SUPPORTED, contradiction→CONTRADICTED, neutral→NOT_SUPPORTED.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score

import config as C

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"
torch.set_num_threads(os.cpu_count() or 4)

# deberta-v3-base NLI label ordering: 0=contradiction, 1=entailment, 2=neutral
NLI_TO_LABEL = {0: "CONTRADICTED", 1: "SUPPORTED", 2: "NOT_SUPPORTED"}
ALL_LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]


def load_model():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {C.NLI_BASELINE_MODEL} on {device} (threads={torch.get_num_threads()}) ...")
    tok = AutoTokenizer.from_pretrained(C.NLI_BASELINE_MODEL)
    mdl = AutoModelForSequenceClassification.from_pretrained(C.NLI_BASELINE_MODEL)
    mdl.to(device).eval()
    print(f"  Model loaded ({sum(p.numel() for p in mdl.parameters())/1e6:.0f}M params)")
    return tok, mdl, device


def _ckpt_path(split_name: str) -> Path:
    return C.RESULTS_DIR / f"_b1_ckpt_{split_name.lower()}.json"


def predict_batched(tok, mdl, premises: list[str], hypotheses: list[str],
                    device: torch.device, split_name: str, batch_size: int = 128) -> list[str]:
    """Batched NLI inference with checkpoint/resume: premise=evidence, hypothesis=claim."""
    total = len(premises)

    # Resume from checkpoint
    cp = _ckpt_path(split_name)
    if cp.exists():
        ckpt = json.loads(cp.read_text())
        results = ckpt["preds"]
        start = len(results)
        print(f"  Resuming from {start}/{total}")
    else:
        results = []
        start = 0

    t0 = time.time()
    for i in range(start, total, batch_size):
        p_batch = premises[i:i+batch_size]
        h_batch = hypotheses[i:i+batch_size]
        enc = tok(p_batch, h_batch, padding=True, truncation=True, max_length=192, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad(), torch.inference_mode():
            logits = mdl(**enc).logits  # (batch, 3): contradiction/neutral/entailment
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        results.extend([NLI_TO_LABEL[p] for p in pred_ids])

        done = min(i + batch_size, total)
        elapsed = time.time() - t0
        rate = (done - start) / elapsed if elapsed > 0 else 0
        eta = (total - done) / rate if rate > 0 else 0
        print(f"  … {done:>5}/{total}  ({done*100//total}%)  {rate:.1f} rows/s  ETA {eta:.0f}s")

        # Checkpoint every 200 new rows
        if (done - start) % 200 < batch_size or done >= total:
            cp.write_text(json.dumps({"preds": results}))

    # Cleanup checkpoint on completion
    if cp.exists():
        cp.unlink()
    return results


def evaluate_split(tok, mdl, df: pd.DataFrame, split_name: str, device: torch.device) -> pd.DataFrame:
    print(f"\n── {split_name} ({len(df):,} rows) ──")
    premises = df[C.COL_EVIDENCE].fillna("").tolist()
    hypotheses = df[C.COL_ATOMIC_CLAIM].tolist()
    preds = predict_batched(tok, mdl, premises, hypotheses, device, split_name)

    out = df.copy()
    out["predicted_label"] = preds
    out["correct"] = (out[C.COL_CLAIM_LABEL] == out["predicted_label"]).astype(str)

    y_true = out[C.COL_CLAIM_LABEL].values
    y_pred = out["predicted_label"].values
    report = classification_report(y_true, y_pred, labels=ALL_LABELS, digits=4, zero_division=0)
    print(report)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"Macro-F1: {macro_f1:.4f}")
    return out


def main():
    if not C.TEST_CSV.exists():
        print(f"ERROR: {C.TEST_CSV} not found — run 01_prepare_splits.py first.", file=sys.stderr)
        sys.exit(1)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tok, mdl, device = load_model()

    for split_path, split_name in [
        (C.TEST_CSV, "TEST"),
        (C.CDST_TEST_CSV, "CDST_TEST"),
    ]:
        if not split_path.exists():
            print(f"Skipping {split_name} — not found.")
            continue
        df = pd.read_csv(split_path, dtype=str)

        # Rows with empty/placeholder evidence: use "NOT_SUPPORTED" (no evidence = unsupported)
        placeholder = df[C.COL_EVIDENCE].fillna("").str.contains("Claim matches ground truth|No ground truth", case=False, na=False)
        mask = df[C.COL_EVIDENCE].isna() | df[C.COL_EVIDENCE].str.strip().eq("") | placeholder
        df_clean = df[~mask].copy()
        df_skip = df[mask].copy()
        if len(df_skip):
            print(f"  {split_name}: {len(df_skip)} rows with empty/placeholder evidence → NOT_SUPPORTED")
            df_skip["predicted_label"] = "NOT_SUPPORTED"
            df_skip["correct"] = (df_skip[C.COL_CLAIM_LABEL] == df_skip["predicted_label"]).astype(str)

        preds_df = evaluate_split(tok, mdl, df_clean, split_name, device)
        preds_df = pd.concat([preds_df, df_skip], ignore_index=True)

        out_name = f"predictions_b1_nli_{split_name.lower()}.csv"
        preds_df.to_csv(C.RESULTS_DIR / out_name, index=False)
        print(f"✓ Saved to results/{out_name}")


if __name__ == "__main__":
    main()
