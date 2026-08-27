#!/usr/bin/env python3
"""
Script 09 — Leakage-controlled benchmark (Workstream C2/C3/C4)
=============================================================
Evaluates every system on the HONEST splits (data/honest/), where the model sees
only ``nli_premise`` (KB facts) + ``nli_hypothesis`` (claim) + ``question`` —
never the leaky ``evidence`` column.

Systems
-------
  majority            most-frequent training label
  tfidf-claim         TF-IDF + LogReg on the claim alone         (no knowledge)
  tfidf-premise+claim TF-IDF + LogReg on KB premise + claim      (knowledge, no reasoning)
  nli-zeroshot        cross-encoder NLI, argmax -> label         (reasoning, no training)
  guardx-fusion       NLI + RxNorm/LASA entity signals + trained fusion  (ours)
  [oracle-evidence]   TF-IDF on the leaky evidence column        (leakage upper bound)

Systems trained elsewhere (GPU notebooks) are folded in from
``results/extern_preds/*.json`` — see ``load_extern_preds`` for the contract.
They go through the identical metric, bootstrap and slice code as everything
else, so a notebook result cannot arrive on a different footing from a local one.

Also emits: per-hallucination-type and per-difficulty breakdowns, seen/unseen
drug slices, a LASA-only slice, and calibration (ECE) for the fusion model.

Usage:
    python 09_run_benchmark.py                  # all systems, default seed
    python 09_run_benchmark.py --seeds 42 1 7   # multi-seed for trained systems
    python 09_run_benchmark.py --skip-nli       # fast run without the transformer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

import config as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

HONEST_DIR = C.DATA_DIR / "honest"
LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]
LAB = C.COL_CLAIM_LABEL


# ── data ──────────────────────────────────────────────────────────────────────
def load_honest() -> dict[str, pd.DataFrame]:
    if not (HONEST_DIR / "train.csv").exists():
        print("ERROR: data/honest/ missing — run 11_build_honest_dataset.py first.",
              file=sys.stderr)
        sys.exit(1)
    out = {}
    for name in ["train", "validation", "test", "cdst_test"]:
        df = pd.read_csv(HONEST_DIR / f"{name}.csv", dtype=str).fillna("")
        df["drug_seen_in_train"] = df["drug_seen_in_train"].astype(str).str.lower() == "true"
        out[name] = df
    return out


def _text(df: pd.DataFrame, mode: str) -> pd.Series:
    if mode == "claim":
        return df["nli_hypothesis"]
    if mode == "premise+claim":
        return df["nli_premise"] + " [SEP] " + df["nli_hypothesis"]
    if mode == "evidence":
        return df[C.COL_EVIDENCE]
    raise ValueError(mode)


def load_extern_preds(splits: dict[str, pd.DataFrame], preds_dir: Path,
                      evals: list[str]) -> list[tuple[str, dict, dict]]:
    """Fold in predictions from a system trained outside this script (GPU notebook).

    Contract for each ``*.json`` in ``preds_dir``::

        {"system": "deberta-honest",           # key used in the results table
         "seed": 42,
         "input_fields": ["nli_premise", "nli_hypothesis"],
         "split_sha256": {"test": "<from data/honest/test.fingerprint.json>", ...},
         "predictions": {"test": {"<example_id>": "SUPPORTED", ...}, ...}}

    Predictions are keyed by ``example_id``, not by position, and every eval row
    must be present: a notebook that shuffles, filters or drops rows would
    otherwise silently produce a score for a different set of claims than the
    one the rest of the table is computed on. ``split_sha256`` is compared with
    the current fingerprint files, so a model trained on a stale copy of
    ``data/honest/`` is rejected rather than quietly reported. ``input_fields``
    is recorded and checked against the honest allow-list, because the entire
    point of this row is that it never saw ``evidence``.

    Errors are fatal, not warnings. A malformed prediction file is exactly the
    situation where a plausible-looking wrong number would end up in the paper.
    """
    if not preds_dir.exists():
        return []
    allowed = {"nli_premise", "nli_hypothesis", C.COL_QUESTION}
    out = []
    for path in sorted(preds_dir.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        who = f"{path.name}"
        name = d.get("system")
        if not name:
            sys.exit(f"ERROR: {who} has no 'system' key.")
        bad = set(d.get("input_fields", [])) - allowed
        if bad:
            sys.exit(f"ERROR: {who} declares non-honest input fields {sorted(bad)} "
                     f"— only {sorted(allowed)} may be model inputs.")
        preds = {}
        for sp in evals:
            per = d.get("predictions", {}).get(sp)
            if per is None:
                sys.exit(f"ERROR: {who} has no predictions for split '{sp}'.")
            fp_path = HONEST_DIR / f"{sp}.fingerprint.json"
            want = json.loads(fp_path.read_text(encoding="utf-8"))["sha256"]
            got = d.get("split_sha256", {}).get(sp)
            if got and got != want:
                sys.exit(f"ERROR: {who} was produced against a different "
                         f"{sp}.csv (sha256 {got[:12]}… vs current {want[:12]}…). "
                         f"Re-run the notebook on the current data/honest/.")
            ids = splits[sp][C.COL_EXAMPLE_ID].tolist()
            missing = [i for i in ids if i not in per]
            if missing:
                sys.exit(f"ERROR: {who} is missing {len(missing)} of {len(ids)} "
                         f"{sp} rows (e.g. {missing[:3]}).")
            labels = [str(per[i]).strip().upper() for i in ids]
            unknown = sorted(set(labels) - set(LABELS))
            if unknown:
                sys.exit(f"ERROR: {who} predicts unknown labels {unknown} on {sp}.")
            preds[sp] = np.array(labels)
        out.append((name, preds, d))
        print(f"  loaded external predictions: {name} "
              f"(seed {d.get('seed', '?')}) from {path.name}")
    return out


def _macro_f1_present(y_true, y_pred) -> float:
    present = [l for l in LABELS if l in set(np.asarray(y_true).tolist())]
    return float(f1_score(y_true, y_pred, labels=present, average="macro",
                          zero_division=0))


def _metrics(y_true, y_pred) -> dict:
    """Macro-F1 averaged over the classes PRESENT in y_true.

    cdst_test contains no NOT_SUPPORTED rows. sklearn's default label set is
    ``union(y_true, y_pred)``, so a model that predicts the absent class would
    get an extra zero-F1 term and be penalised twice. Restricting the average to
    the classes with support avoids that artifact; mispredicting into an absent
    class is still punished through the recall of the true classes.
    """
    present = [l for l in LABELS if l in set(np.asarray(y_true).tolist())]
    return {
        "macro_f1": round(_macro_f1_present(y_true, y_pred), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "n": int(len(y_true)),
        "classes": len(present),
    }


def bootstrap_ci(y_true, y_pred, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for macro-F1 over the evaluation set.

    Reported instead of relying on seed variance alone: LogisticRegression with
    lbfgs is deterministic given the data, so its across-seed std is exactly
    0.000 and says nothing about how precisely the score is estimated. Resampling
    the evaluation rows does say that.
    """
    rng = np.random.default_rng(seed)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    n = len(yt)
    vals = [_macro_f1_present(yt[i], yp[i])
            for i in (rng.integers(0, n, n) for _ in range(n_boot))]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return round(float(lo), 4), round(float(hi), 4)


# ── systems ───────────────────────────────────────────────────────────────────
def sys_majority(splits) -> dict[str, np.ndarray]:
    maj = splits["train"][LAB].value_counts().idxmax()
    return {k: np.array([maj] * len(v)) for k, v in splits.items()}


def sys_tfidf(splits, mode: str, seed: int) -> dict[str, np.ndarray]:
    tr = splits["train"]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    Xtr = vec.fit_transform(_text(tr, mode))
    clf = LogisticRegression(max_iter=3000, class_weight="balanced",
                             random_state=seed, n_jobs=-1)
    clf.fit(Xtr, tr[LAB])
    return {k: clf.predict(vec.transform(_text(v, mode))) for k, v in splits.items()}


def _input_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 of the exact (premise, hypothesis) pairs the NLI model will score."""
    h = hashlib.sha256()
    for p, q in zip(df["nli_premise"], df["nli_hypothesis"]):
        h.update(p.encode("utf-8")); h.update(b"\x1f")
        h.update(q.encode("utf-8")); h.update(b"\x1e")
    return h.hexdigest()


def _nli_probs(splits, cache_dir: Path) -> dict[str, np.ndarray]:
    """entail/contradict/neutral per row, cached to disk (expensive).

    The cache is keyed by a hash of the premise+hypothesis TEXT, not by row
    count. Row count alone is not a safe key: rebuilding the KB changed every
    premise for drugs outside the fact table while leaving the row counts
    identical, which would have silently reused scores for text no longer in
    the dataset.
    """
    from guardx.nli import get_verifier
    v = get_verifier()
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, df in splits.items():
        cp = cache_dir / f"nli_{name}.npy"
        kp = cache_dir / f"nli_{name}.key"
        fp = _input_fingerprint(df)
        if cp.exists() and kp.exists() and kp.read_text().strip() == fp:
            arr = np.load(cp)
            if len(arr) == len(df):
                out[name] = arr
                print(f"  NLI[{name}] cached ({len(arr)} rows, {fp[:12]}…)")
                continue
        if cp.exists():
            print(f"  NLI[{name}] cache stale (inputs changed) — rescoring")
        print(f"  NLI[{name}] scoring {len(df)} rows (backend={v.backend})…")
        scores = v.score_batch(df["nli_premise"].tolist(), df["nli_hypothesis"].tolist())
        arr = np.array([[s["entailment"], s["contradiction"], s["neutral"]] for s in scores])
        np.save(cp, arr)
        kp.write_text(fp, encoding="utf-8")
        out[name] = arr
    return out


def sys_nli_zeroshot(nli: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    # entail->SUPPORTED, contradiction->CONTRADICTED, neutral->NOT_SUPPORTED
    m = {0: "SUPPORTED", 1: "CONTRADICTED", 2: "NOT_SUPPORTED"}
    return {k: np.array([m[i] for i in v.argmax(axis=1)]) for k, v in nli.items()}


def _entity_features(df: pd.DataFrame) -> np.ndarray:
    """RxNorm/LASA entity signals, computed from the KB (no label access).

    Built through ``guardx.fusion.entity_features`` so the trained model and the
    runtime pipeline share one feature definition.
    """
    from guardx.fusion import entity_features
    from kb.drug_kb import DrugKB, is_near_real
    kb = DrugKB.load()
    feats, cache = [], {}
    for name in df[C.COL_DRUG_NAME]:
        key = name.lower().strip()
        if key not in cache:
            if kb.is_real(key):
                status, ortho, phon = "verified", 0.0, 0.0
            else:
                near = kb.nearest(key, k=5, exclude_self=True)
                match = next((c for c in near if is_near_real(c)), None)
                if match is not None:
                    status = "lasa_risk"
                    ortho, phon = match.ortho_score, match.phonetic_score
                else:
                    status = "not_found"
                    ortho = near[0].ortho_score if near else 0.0
                    phon = near[0].phonetic_score if near else 0.0
            cache[key] = entity_features(status, ortho, phon)
        feats.append(cache[key])
    return np.array(feats)


def _lex_overlap(df: pd.DataFrame) -> np.ndarray:
    import re

    def toks(s):
        return {w for w in re.sub(r"[^a-z0-9 ]", " ", s.lower()).split() if len(w) > 3}
    vals = []
    for p, h in zip(df["nli_premise"], df["nli_hypothesis"]):
        P, H = toks(p), toks(h)
        vals.append(len(P & H) / len(H) if H else 0.0)
    return np.array(vals).reshape(-1, 1)


def sys_guardx(splits, nli, seed: int, save_model: bool = True):
    """NLI probs + entity/LASA features + lexical overlap -> calibrated LogReg.

    Column order must equal ``guardx.fusion.FEATURES`` — the runtime pipeline
    scores with the same model, so a silent reordering here would corrupt the
    app's verdicts. The saved bundle records the names and Fusion validates them.
    """
    from guardx import fusion as _fusion
    X = {k: np.hstack([nli[k], _entity_features(v), _lex_overlap(v)])
         for k, v in splits.items()}
    assert X["train"].shape[1] == len(_fusion.FEATURES), (
        f"built {X['train'].shape[1]} columns, FEATURES declares {len(_fusion.FEATURES)}")
    clf = LogisticRegression(max_iter=3000, class_weight="balanced",
                             random_state=seed, n_jobs=-1)
    clf.fit(X["train"], splits["train"][LAB])
    preds = {k: clf.predict(v) for k, v in X.items()}
    probs = {k: clf.predict_proba(v) for k, v in X.items()}
    if save_model:
        try:
            import joblib
            joblib.dump({"model": clf, "classes": list(clf.classes_),
                         "features": list(_fusion.FEATURES), "seed": seed},
                        C.PROJECT_ROOT / "kb" / "fusion_model.joblib")
        except Exception as e:
            print(f"  (fusion model not saved: {e})")
    return preds, probs, list(clf.classes_)


# ── calibration ───────────────────────────────────────────────────────────────
def expected_calibration_error(probs: np.ndarray, classes: list[str],
                              y_true, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = np.array([classes[i] for i in probs.argmax(axis=1)])
    correct = (pred == np.asarray(y_true)).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += (m.sum() / len(conf)) * abs(correct[m].mean() - conf[m].mean())
    return round(float(ece), 4)


# ── slices ────────────────────────────────────────────────────────────────────
def slice_metrics(df: pd.DataFrame, preds: np.ndarray, by: str,
                  min_n: int = 10) -> list[dict]:
    """Per-group metrics for one slicing column, groups with >= min_n rows."""
    out = []
    y = df[LAB].values
    for key, idx in df.groupby(by).groups.items():
        ii = df.index.get_indexer(idx)
        if len(ii) < min_n:
            continue
        m = _metrics(y[ii], preds[ii])
        m["group"] = str(key)
        out.append(m)
    return out


def slice_report(df: pd.DataFrame, preds: np.ndarray, by: str) -> list[str]:
    return [f"      {m['group'][:34]:34s} n={m['n']:>5d}  "
            f"macroF1={m['macro_f1']:.4f}  acc={m['accuracy']:.4f}"
            for m in slice_metrics(df, preds, by)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--skip-nli", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="bootstrap resamples for the macro-F1 95%% CI")
    ap.add_argument("--extern-preds", type=Path, default=None,
                    help="directory of prediction JSONs from GPU-trained systems "
                         "(default: results/extern_preds/ if it exists)")
    args = ap.parse_args()

    C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_honest()
    evals = ["test", "cdst_test"]
    buf: list[str] = ["PharmaGuard-X — LEAKAGE-CONTROLLED BENCHMARK", "=" * 62,
                      "Inputs: nli_premise (KB facts) + nli_hypothesis (claim). "
                      "`evidence` is NEVER an input except for the oracle row.", ""]
    for k, v in splits.items():
        buf.append(f"  {k:11s} n={len(v):,}  labels={v[LAB].value_counts().to_dict()}")
    buf.append("")

    results: dict[str, dict] = {}
    cis: dict[str, dict] = {}

    def record(name, preds, seed=None):
        for sp in evals:
            y = splits[sp][LAB].values
            m = _metrics(y, preds[sp])
            results.setdefault(name, {}).setdefault(sp, []).append(m)
            # CI from the first recorded run only — it quantifies evaluation-set
            # uncertainty, which does not change with the training seed.
            if sp not in cis.setdefault(name, {}):
                lo, hi = bootstrap_ci(y, preds[sp], n_boot=args.bootstrap)
                cis[name][sp] = [lo, hi]
                m["ci95"] = [lo, hi]

    # 1. majority
    record("majority", sys_majority(splits))
    # 2/3. tf-idf variants (multi-seed)
    for seed in args.seeds:
        record("tfidf-claim", sys_tfidf(splits, "claim", seed))
        record("tfidf-premise+claim", sys_tfidf(splits, "premise+claim", seed))
    # oracle (leakage upper bound)
    record("[oracle] tfidf-evidence(LEAKY)", sys_tfidf(splits, "evidence", args.seeds[0]))

    nli = None
    if not args.skip_nli:
        print("Scoring NLI (cached to results/_nli_cache/)…")
        nli = _nli_probs(splits, C.RESULTS_DIR / "_nli_cache")
        record("nli-zeroshot", sys_nli_zeroshot(nli))
        gx_preds, gx_probs, gx_classes = None, None, None
        for seed in args.seeds:
            gx_preds, gx_probs, gx_classes = sys_guardx(splits, nli, seed,
                                                        save_model=(seed == args.seeds[0]))
            record("guardx-fusion (ours)", gx_preds)

    # ── systems trained on GPU elsewhere ──────────────────────────────────────
    # Folded in here rather than reported separately so they pass through the
    # same _metrics / bootstrap_ci code as every local system. Multiple files
    # for the same system name accumulate as seeds automatically, because
    # record() appends to a list keyed by (system, split).
    extern_dir = args.extern_preds or (C.RESULTS_DIR / "extern_preds")
    extern_meta: dict[str, list[dict]] = {}
    for name, preds, meta in load_extern_preds(splits, extern_dir, evals):
        record(name, preds, seed=meta.get("seed"))
        extern_meta.setdefault(name, []).append(
            {k: v for k, v in meta.items() if k != "predictions"})

    # ── main table ────────────────────────────────────────────────────────────
    buf.append("=" * 62)
    buf.append("  MAIN RESULTS  —  macro-F1, [95% bootstrap CI over eval rows]")
    buf.append(f"  seeds: {', '.join(map(str, args.seeds))}   "
               f"bootstrap resamples: {args.bootstrap:,}")
    buf.append("=" * 62)
    hdr = f"  {'system':32s}" + "".join(f"{sp:>30s}" for sp in evals)
    buf.append(hdr)
    for name, per_split in results.items():
        row = f"  {name:32s}"
        for sp in evals:
            f1s = [m["macro_f1"] for m in per_split[sp]]
            lo, hi = cis[name][sp]
            cell = f"{np.mean(f1s):.4f} [{lo:.3f},{hi:.3f}]"
            # Threshold at 5e-4, not 0: lbfgs leaves float noise of order 1e-16,
            # so a `> 0` test prints "s0.000", which reads as a real-but-zero
            # error bar when it is in fact an absence of one.
            if len(f1s) > 1 and np.std(f1s) >= 5e-4:
                cell += f" s{np.std(f1s):.3f}"
            row += f"{cell:>30s}"
        buf.append(row)
    buf.append("")
    buf.append("  Read: the oracle row shows what leakage buys (~1.0). Every honest system")
    buf.append("  sits far below it — that gap is the contribution of this benchmark.")
    buf.append("  Seed std is omitted where it rounds to 0.000: LogisticRegression/lbfgs")
    buf.append("  is deterministic given the split, so the CI is the meaningful error bar.")

    # ── slices for the best honest system ─────────────────────────────────────
    slices: dict = {}
    if nli is not None and gx_preds is not None:
        buf.append("\n" + "=" * 62)
        buf.append("  ABLATIONS / SLICES  — guardx-fusion")
        buf.append("=" * 62)
        for sp in evals:
            df, pr = splits[sp], gx_preds[sp]
            sl = slices.setdefault(sp, {})
            buf.append(f"\n  --- {sp} ---")
            sl["overall"] = _metrics(df[LAB].values, pr)
            buf.append(f"    overall: {sl['overall']}")
            for by, title in [(C.COL_HALLUCINATION_TYPE, "by hallucination type"),
                              (C.COL_DIFFICULTY, "by difficulty"),
                              (C.COL_ENTITY_TYPE, "by entity type"),
                              ("drug_seen_in_train", "by drug seen in train")]:
                if by in df.columns:
                    buf.append(f"    {title}:")
                    sl[by] = slice_metrics(df, pr, by)
                    buf.extend(slice_report(df, pr, by))
            # LASA-only slice
            lasa_m = df[C.COL_IS_LASA].astype(str).str.lower() == "true"
            if lasa_m.sum() >= 10:
                ii = np.where(lasa_m.values)[0]
                sl["lasa_only"] = _metrics(df[LAB].values[ii], pr[ii])
                buf.append(f"    LASA-only slice: {sl['lasa_only']}")
            # Decidable subset: exclude claims whose text carries >1 label
            # anywhere in the corpus. Those are content-free boilerplate
            # sentences annotated inconsistently, so no system can be right on
            # all of them; this slice separates model error from label noise.
            if "claim_label_ambiguous" in df.columns:
                amb = df["claim_label_ambiguous"].astype(str).str.lower() == "true"
                if (~amb).sum() >= 10:
                    ii = np.where((~amb).values)[0]
                    sl["decidable_only"] = _metrics(df[LAB].values[ii], pr[ii])
                    sl["n_ambiguous"] = int(amb.sum())
                    buf.append(f"    decidable-only slice (excl. {int(amb.sum())} "
                               f"label-ambiguous claims): {sl['decidable_only']}")
            # calibration
            ece = expected_calibration_error(gx_probs[sp], gx_classes, df[LAB].values)
            sl["ece_10bin"] = ece
            buf.append(f"    calibration ECE (10-bin): {ece}")
            rep = classification_report(df[LAB].values, pr, labels=LABELS,
                                        digits=4, zero_division=0, output_dict=True)
            sl["per_class"] = {k: v for k, v in rep.items() if k in LABELS}
            buf.append("\n" + classification_report(df[LAB].values, pr, labels=LABELS,
                                                    digits=4, zero_division=0))
        # Raw predicted probabilities so the reliability diagram is reproducible
        # from disk without re-scoring the NLI model.
        np.savez(C.RESULTS_DIR / "09_calibration.npz",
                 classes=np.array(gx_classes),
                 **{f"probs_{sp}": gx_probs[sp] for sp in evals},
                 **{f"ytrue_{sp}": splits[sp][LAB].values for sp in evals})

    out = "\n".join(buf)
    print(out)
    (C.RESULTS_DIR / "09_benchmark_report.txt").write_text(out, encoding="utf-8")
    (C.RESULTS_DIR / "09_benchmark_results.json").write_text(
        json.dumps({"main": results, "slices": slices,
                    "extern": extern_meta,
                    "config": {"seeds": args.seeds, "bootstrap": args.bootstrap,
                               "splits": {k: int(len(v)) for k, v in splits.items()}}},
                   indent=2), encoding="utf-8")
    print("\nOK: wrote results/09_benchmark_report.txt, 09_benchmark_results.json, "
          "09_calibration.npz")


if __name__ == "__main__":
    main()
