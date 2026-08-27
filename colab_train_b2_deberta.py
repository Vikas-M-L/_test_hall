#!/usr/bin/env python3
"""
Colab Training Script — B2 DeBERTa-v3-base (Evidence + Claim)
=============================================================
Self-contained. Drop into Colab, upload data/frozen/, run.

Usage (Colab):
    !pip install -q transformers datasets accelerate scikit-learn pandas torch
    !unzip -qo data_frozen.zip -d data/frozen/
    !python colab_train_b2_deberta.py

Or with GPU flag:
    !python colab_train_b2_deberta.py --backbone microsoft/deberta-v3-base

The script:
  1. Loads frozen train.csv / validation.csv (your data stays frozen)
  2. Fine-tunes DeBERTa-v3-base on EVIDENCE + ATOMIC_CLAIM
  3. Evaluates on TEST and CDST_TEST — completely held out
  4. Saves: checkpoints, predictions CSV, classification reports, confusion matrices
  5. Prints per-hallucination-type and per-difficulty accuracy tables
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup,
)


# ── Defaults (overridable via CLI) ──────────────────────────────────────────
DEFAULT_BACKBONE   = "microsoft/deberta-v3-base"
MAX_LEN            = 256
BATCH_SIZE         = 16
GRAD_ACCUM         = 2          # effective batch = 16 * 2 = 32
LR                 = 2e-5
EPOCHS             = 3
WARMUP_RATIO       = 0.1
WEIGHT_DECAY       = 0.01
FP16               = torch.cuda.is_available()
SEED               = 42

# Label mapping — 3-class
LABEL_MAP  = {"SUPPORTED": 0, "CONTRADICTED": 1, "NOT_SUPPORTED": 2}
ID_TO_LABEL = {v: k for k, v in LABEL_MAP.items()}
NUM_LABELS = len(LABEL_MAP)

# Column names (matches your frozen CSVs exactly)
COL_CLAIM     = "atomic_claim"
COL_EVIDENCE  = "evidence"
COL_LABEL     = "claim_label"
COL_HALLUC    = "hallucination_type"
COL_DIFFICULTY = "difficulty"
COL_DRUG_NAME = "drug_name"
COL_ENTITY_TYPE = "entity_type"


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    # Drop rows with missing label or empty claim/evidence
    df = df.dropna(subset=[COL_LABEL, COL_CLAIM])
    df[COL_EVIDENCE] = df[COL_EVIDENCE].fillna("")
    return df


def build_input_text(row: pd.Series) -> str:
    """Evidence + Claim (B2 format)."""
    evidence = str(row[COL_EVIDENCE]).strip()
    claim = str(row[COL_CLAIM]).strip()
    if not evidence or evidence.lower() in ("nan", "none", "claim matches ground truth"):
        return claim
    return f"{evidence} [SEP] {claim}"


class ClaimDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.texts   = [build_input_text(r) for _, r in df.iterrows()]
        self.labels  = [LABEL_MAP.get(str(r[COL_LABEL]).strip(), -1) for _, r in df.iterrows()]
        self.max_len = max_len
        self.tokenizer = tokenizer
        # Filter out rows with unknown labels
        valid = [(t, l) for t, l in zip(self.texts, self.labels) if l >= 0]
        self.texts  = [t for t, _ in valid]
        self.labels = [l for _, l in valid]

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask":  enc["attention_mask"].squeeze(0),
            "label":           torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    n_batches = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        total_loss += loss.item()
        n_batches += 1

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = outputs.logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    return np.array(all_preds), np.array(all_labels)


def detailed_report(y_true, y_pred, df_eval, tag: str) -> str:
    """Generate a full evaluation report string."""
    lines = []
    lines.append(f"\n{'='*70}")
    lines.append(f"  {tag}")
    lines.append(f"{'='*70}")

    # Overall metrics
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    acc = accuracy_score(y_true, y_pred)
    lines.append(f"\n  Macro-F1:      {macro_f1:.4f}")
    lines.append(f"  Weighted-F1:   {weighted_f1:.4f}")
    lines.append(f"  Accuracy:      {acc:.4f}")
    lines.append(f"  N:             {len(y_true)}")

    # Per-class classification report
    target_names = [ID_TO_LABEL[i] for i in range(NUM_LABELS)]
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        digits=4,
        zero_division=0,
    )
    lines.append(f"\n  Classification Report:\n")
    for line in report.split("\n"):
        lines.append(f"  {line}")

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_LABELS)))
    lines.append(f"\n  Confusion Matrix (rows=true, cols=pred):")
    lines.append(f"  {'':>20} " + " ".join(f"{n[:10]:>10}" for n in target_names))
    for i, row_name in enumerate(target_names):
        row = " ".join(f"{cm[i][j]:>10}" for j in range(NUM_LABELS))
        lines.append(f"  {row_name:>20} {row}")

    # Per-hallucination-type accuracy
    if COL_HALLUC in df_eval.columns:
        lines.append(f"\n  Per-Hallucination-Type Accuracy:")
        lines.append(f"  {'hallucination_type':<30} {'accuracy':>10} {'n':>6} {'macro_f1':>10}")
        lines.append(f"  {'-'*30} {'-'*10} {'-'*6} {'-'*10}")
        for ht in sorted(df_eval[COL_HALLUC].unique()):
            mask = df_eval[COL_HALLUC].values == ht
            if mask.sum() == 0:
                continue
            ht_acc = accuracy_score(y_true[mask], y_pred[mask])
            ht_f1 = f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0)
            lines.append(f"  {str(ht):<30} {ht_acc:>10.4f} {mask.sum():>6} {ht_f1:>10.4f}")

    # Per-difficulty accuracy
    if COL_DIFFICULTY in df_eval.columns:
        lines.append(f"\n  Per-Difficulty Accuracy:")
        lines.append(f"  {'difficulty':<20} {'accuracy':>10} {'n':>6}")
        lines.append(f"  {'-'*20} {'-'*10} {'-'*6}")
        for diff in sorted(df_eval[COL_DIFFICULTY].dropna().unique()):
            mask = df_eval[COL_DIFFICULTY].values == diff
            if mask.sum() == 0:
                continue
            diff_acc = accuracy_score(y_true[mask], y_pred[mask])
            lines.append(f"  {str(diff):<20} {diff_acc:>10.4f} {mask.sum():>6}")

    # Seen vs unseen drug accuracy
    if COL_ENTITY_TYPE in df_eval.columns:
        lines.append(f"\n  Seen vs Unseen Drug Accuracy:")
        for etype in ["REAL", "FICTITIOUS", "NEAR_REAL", "LASA_CONFUSABLE"]:
            mask = df_eval[COL_ENTITY_TYPE].values == etype
            if mask.sum() == 0:
                continue
            etype_acc = accuracy_score(y_true[mask], y_pred[mask])
            lines.append(f"  {etype:<25} acc={etype_acc:.4f}  (n={mask.sum()})")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="B2 DeBERTa-v3-base fine-tuning")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE, help="HuggingFace model name")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max_len", type=int, default=MAX_LEN)
    parser.add_argument("--output_dir", default="results/b2_deberta")
    parser.add_argument("--frozen_dir", default="data/frozen")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
    print(f"Backbone: {args.backbone}")
    print(f"Max length: {args.max_len}, Batch size: {args.batch_size}, LR: {args.lr}, Epochs: {args.epochs}")

    set_seed(SEED)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frozen = Path(args.frozen_dir)

    # ── Load data ────────────────────────────────────────────────────────
    print("\n── Loading frozen splits ──")
    df_train = load_split(frozen / "train.csv")
    df_val   = load_split(frozen / "validation.csv")
    df_test  = load_split(frozen / "test.csv")
    df_cdst  = load_split(frozen / "cdst_test.csv")
    print(f"  TRAIN:       {len(df_train):>5} rows")
    print(f"  VALIDATION:  {len(df_val):>5} rows")
    print(f"  TEST:        {len(df_test):>5} rows")
    print(f"  CDST_TEST:   {len(df_cdst):>5} rows")

    # Show label distribution
    for name, df_s in [("TRAIN", df_train), ("TEST", df_test), ("CDST_TEST", df_cdst)]:
        dist = df_s[COL_LABEL].value_counts()
        print(f"  {name} labels: {dict(dist)}")

    # ── Tokenizer & datasets ────────────────────────────────────────────
    print(f"\n── Loading tokenizer: {args.backbone} ──")
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)

    train_ds = ClaimDataset(df_train, tokenizer, args.max_len)
    val_ds   = ClaimDataset(df_val, tokenizer, args.max_len)
    test_ds  = ClaimDataset(df_test, tokenizer, args.max_len)
    cdst_ds  = ClaimDataset(df_cdst, tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size * 2)
    test_loader  = DataLoader(test_ds, batch_size=args.batch_size * 2)
    cdst_loader  = DataLoader(cdst_ds, batch_size=args.batch_size * 2)

    # ── Model ───────────────────────────────────────────────────────────
    print(f"\n── Loading model: {args.backbone} ──")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.backbone, num_labels=NUM_LABELS
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # ── Optimizer & scheduler ───────────────────────────────────────────
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         "weight_decay": WEIGHT_DECAY},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0},
    ]
    optimizer = AdamW(optimizer_grouped, lr=args.lr)

    total_steps = len(train_loader) * args.epochs // GRAD_ACCUM
    warmup_steps = int(total_steps * WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ── Training loop ───────────────────────────────────────────────────
    print(f"\n── Training ──")
    print(f"  Steps/epoch: {len(train_loader) // GRAD_ACCUM}")
    print(f"  Total steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")

    best_val_f1 = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        elapsed = time.time() - t0

        # Validate
        val_preds, val_labels = evaluate(model, val_loader, device)
        val_f1 = f1_score(val_labels, val_preds, average="macro")
        val_acc = accuracy_score(val_labels, val_preds)

        print(f"  Epoch {epoch}/{args.epochs} — loss={train_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f} [{elapsed:.0f}s]")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_f1": val_f1, "val_acc": val_acc})

        # Save best checkpoint
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            ckpt_dir = out_dir / "best_checkpoint"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print(f"    → Saved best checkpoint (val_f1={val_f1:.4f})")

        # Save epoch checkpoint
        epoch_dir = out_dir / f"epoch_{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)

    # Save training history
    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # ── Load best checkpoint for evaluation ──────────────────────────────
    print(f"\n── Loading best checkpoint (val_f1={best_val_f1:.4f}) ──")
    best_dir = out_dir / "best_checkpoint"
    model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    model.eval()

    # ── Evaluate TEST ───────────────────────────────────────────────────
    test_preds, test_labels = evaluate(model, test_loader, device)
    test_report = detailed_report(test_labels, test_preds, df_test, "TEST")
    print(test_report)

    # Save TEST predictions
    test_df = df_test.iloc[:len(test_preds)].copy()
    test_df["predicted_label"] = [ID_TO_LABEL[p] for p in test_preds]
    test_df["true_label"] = [ID_TO_LABEL[l] for l in test_labels]
    test_df["correct"] = test_df["predicted_label"] == test_df["true_label"]
    test_df.to_csv(out_dir / "predictions_test.csv", index=False)

    # ── Evaluate CDST_TEST ──────────────────────────────────────────────
    cdst_preds, cdst_labels = evaluate(model, cdst_loader, device)
    cdst_report = detailed_report(cdst_labels, cdst_preds, df_cdst, "CDST_TEST")
    print(cdst_report)

    # Save CDST_TEST predictions
    cdst_df = df_cdst.iloc[:len(cdst_preds)].copy()
    cdst_df["predicted_label"] = [ID_TO_LABEL[p] for p in cdst_preds]
    cdst_df["true_label"] = [ID_TO_LABEL[l] for l in cdst_labels]
    cdst_df["correct"] = cdst_df["predicted_label"] == cdst_df["true_label"]
    cdst_df.to_csv(out_dir / "predictions_cdst_test.csv", index=False)

    # ── Save combined report ─────────────────────────────────────────────
    full_report = test_report + "\n\n" + cdst_report
    with open(out_dir / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(full_report)

    # ── Summary ──────────────────────────────────────────────────────────
    test_macro_f1 = f1_score(test_labels, test_preds, average="macro")
    cdst_macro_f1 = f1_score(cdst_labels, cdst_preds, average="macro")
    print(f"\n{'='*70}")
    print(f"  FINAL SUMMARY")
    print(f"{'='*70}")
    print(f"  Backbone:      {args.backbone}")
    print(f"  Best val F1:   {best_val_f1:.4f}")
    print(f"  TEST Macro-F1: {test_macro_f1:.4f}")
    print(f"  CDST Macro-F1: {cdst_macro_f1:.4f}")
    print(f"  Output dir:    {out_dir}")
    print(f"{'='*70}")

    # Save summary as JSON
    summary = {
        "backbone": args.backbone,
        "best_val_f1": float(best_val_f1),
        "test_macro_f1": float(test_macro_f1),
        "cdst_macro_f1": float(cdst_macro_f1),
        "test_n": len(test_labels),
        "cdst_n": len(cdst_labels),
        "history": history,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
