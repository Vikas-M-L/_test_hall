#!/usr/bin/env python3
"""
Script 03 — Train Classifier (Phase 2, B2 / B3)
Two modes:
  --mode fast   → TF-IDF + LogisticRegression (seconds on CPU)
  --mode train  → Full transformer fine-tuning (needs GPU or patience)
  --variant b2  → Evidence + Claim input
  --variant b3  → Question + Answer + Claim + Evidence (falls back to B2 if missing)
Evaluates on TEST + CDST_TEST and saves predictions.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score

import config as C

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

LABELS = ["SUPPORTED", "CONTRADICTED"]
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}


def build_input_text(df: pd.DataFrame, variant: str) -> list[str]:
    """Build model input strings."""
    texts = []
    for _, row in df.iterrows():
        if variant == "b3" and C.COL_QUESTION in df.columns and C.COL_GENERATED_ANSWER in df.columns:
            parts = [
                f"Question: {row.get(C.COL_QUESTION, '')}",
                f"Answer: {row.get(C.COL_GENERATED_ANSWER, '')}",
                f"Claim: {row.get(C.COL_ATOMIC_CLAIM, '')}",
                f"Evidence: {row.get(C.COL_EVIDENCE, '')}",
            ]
        else:
            parts = [
                f"Claim: {row.get(C.COL_ATOMIC_CLAIM, '')}",
                f"Evidence: {row.get(C.COL_EVIDENCE, '')}",
            ]
        texts.append(" [SEP] ".join(parts))
    return texts


def load_data(variant: str):
    for p in [C.TRAIN_CSV, C.VALIDATION_CSV]:
        if not p.exists():
            print(f"ERROR: {p} not found — run 01_prepare_splits.py first.", file=sys.stderr)
            sys.exit(1)

    train_df = pd.read_csv(C.TRAIN_CSV, dtype=str)
    val_df = pd.read_csv(C.VALIDATION_CSV, dtype=str)

    # Filter to binary labels only
    train_df = train_df[train_df[C.COL_CLAIM_LABEL].isin(LABELS)].copy()
    val_df = val_df[val_df[C.COL_CLAIM_LABEL].isin(LABELS)].copy()

    if variant == "b3":
        missing = [c for c in [C.COL_QUESTION, C.COL_GENERATED_ANSWER] if c not in train_df.columns]
        if missing:
            print(f"⚠️  B3 columns missing ({', '.join(missing)}), falling back to B2-style input.")
            variant = "b2"

    print(f"Variant: {variant.upper()}")
    print(f"  Train: {len(train_df):,}   Validation: {len(val_df):,}")
    return train_df, val_df, variant


def evaluate_and_save(model, predict_fn, split_path: Path, split_name: str, variant: str, model_name: str):
    """Evaluate on a split and save predictions."""
    if not split_path.exists():
        print(f"Skipping {split_name} — not found.")
        return

    test_df = pd.read_csv(split_path, dtype=str)
    test_df = test_df[test_df[C.COL_CLAIM_LABEL].isin(LABELS)].copy()

    preds = predict_fn(model, test_df)
    out = test_df.copy()
    out["predicted_label"] = preds
    out["correct"] = (out[C.COL_CLAIM_LABEL] == out["predicted_label"]).astype(str)

    y_true = out[C.COL_CLAIM_LABEL].values
    y_pred = out["predicted_label"].values
    print(f"\n── {split_name} ({len(out):,} rows) ──")
    print(classification_report(y_true, y_pred, labels=LABELS, digits=4, zero_division=0))
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    print(f"Macro-F1: {macro_f1:.4f}")

    out_name = f"predictions_{model_name}_{split_name.lower()}.csv"
    out.to_csv(C.RESULTS_DIR / out_name, index=False)
    print(f"✓ Saved to results/{out_name}")


# ── Fast mode: TF-IDF + LogisticRegression ──────────────────────────────────

def run_fast(variant: str):
    train_df, val_df, variant = load_data(variant)

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n── Building TF-IDF features ──")
    t0 = time.time()
    train_texts = build_input_text(train_df, variant)
    val_texts = build_input_text(val_df, variant)
    train_labels = train_df[C.COL_CLAIM_LABEL].values
    val_labels = val_df[C.COL_CLAIM_LABEL].values

    tfidf = TfidfVectorizer(max_features=50000, ngram_range=(1, 3), sublinear_tf=True)
    X_train = tfidf.fit_transform(train_texts)
    X_val = tfidf.transform(val_texts)
    print(f"  TF-IDF features: {X_train.shape[1]:,}  ({time.time()-t0:.1f}s)")

    print("\n── Training LogisticRegression ──")
    t0 = time.time()
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", n_jobs=-1)
    clf.fit(X_train, train_labels)
    print(f"  Trained in {time.time()-t0:.1f}s")

    # Validation
    val_pred = clf.predict(X_val)
    val_f1 = f1_score(val_labels, val_pred, average="macro", zero_division=0)
    print(f"\n── Validation ──")
    print(classification_report(val_labels, val_pred, labels=LABELS, digits=4, zero_division=0))
    print(f"Val Macro-F1: {val_f1:.4f}")

    # Evaluate on TEST + CDST_TEST
    def predict(model, df):
        texts = build_input_text(df, variant)
        X = tfidf.transform(texts)
        return model.predict(X)

    for split_path, split_name in [(C.TEST_CSV, "TEST"), (C.CDST_TEST_CSV, "CDST_TEST")]:
        evaluate_and_save(clf, predict, split_path, split_name, variant, f"{variant}_fast")

    # Save the model
    import pickle
    model_path = C.RESULTS_DIR / f"model_{variant}_fast.pkl"
    with open(model_path, "wb") as f:
        pickle.dump({"tfidf": tfidf, "clf": clf, "variant": variant}, f)
    print(f"\n✓ Model saved to {model_path}")


# ── Full mode: Transformer fine-tuning ──────────────────────────────────────

def run_train(variant: str):
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )
    from torch.utils.data import TensorDataset

    train_df, val_df, variant = load_data(variant)
    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Backbone: {C.DEFAULT_BACKBONE}  (device={device_name})")

    tok = AutoTokenizer.from_pretrained(C.DEFAULT_BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(
        C.DEFAULT_BACKBONE, num_labels=len(LABELS),
        label2id=label2id, id2label=id2label,
    )

    # Tokenize
    print("Tokenizing...")
    t0 = time.time()
    train_texts = build_input_text(train_df, variant)
    val_texts = build_input_text(val_df, variant)

    train_enc = tok(train_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    val_enc = tok(val_texts, padding=True, truncation=True, max_length=256, return_tensors="pt")

    train_labels_t = torch.tensor([label2id.get(v, 0) for v in train_df[C.COL_CLAIM_LABEL]], dtype=torch.long)
    val_labels_t = torch.tensor([label2id.get(v, 0) for v in val_df[C.COL_CLAIM_LABEL]], dtype=torch.long)

    train_ds = TensorDataset(train_enc["input_ids"], train_enc["attention_mask"], train_labels_t)
    val_ds = TensorDataset(val_enc["input_ids"], val_enc["attention_mask"], val_labels_t)
    print(f"  Tokenized in {time.time()-t0:.1f}s")

    out_dir = C.RESULTS_DIR / f"model_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir=str(out_dir),
        eval_strategy="no",
        save_strategy="no",
        num_train_epochs=1,
        per_device_train_batch_size=32 if device_name == "cpu" else 16,
        learning_rate=2e-5,
        weight_decay=0.01,
        logging_steps=100,
        seed=C.RANDOM_SEED,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return {"macro_f1": f1}

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    print("\n── Training (1 epoch) ──")
    t0 = time.time()
    trainer.train()
    print(f"  Training done in {time.time()-t0:.0f}s")

    # Evaluate on TEST + CDST_TEST
    def predict(model, df):
        texts = build_input_text(df, variant)
        enc = tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        enc = {k: v.to(model.device) for k, v in enc.items()}
        model.eval()
        with torch.no_grad(), torch.inference_mode():
            logits = model(**enc).logits.cpu().numpy()
        pred_ids = logits.argmax(axis=-1)
        return [id2label[i] for i in pred_ids]

    for split_path, split_name in [(C.TEST_CSV, "TEST"), (C.CDST_TEST_CSV, "CDST_TEST")]:
        evaluate_and_save(model, predict, split_path, split_name, variant, variant)

    model_dir = C.RESULTS_DIR / f"model_{variant}" / "best"
    model.save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    print(f"\n✓ Best model saved to {model_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train PharmaConfuse classifier")
    parser.add_argument("--variant", choices=["b2", "b3"], default="b2")
    parser.add_argument("--mode", choices=["fast", "train"], default="fast",
                        help="fast = TF-IDF+LogReg (seconds), train = transformer fine-tune (minutes/hours)")
    args = parser.parse_args()

    if args.mode == "fast":
        run_fast(args.variant)
    else:
        run_train(args.variant)


if __name__ == "__main__":
    main()
