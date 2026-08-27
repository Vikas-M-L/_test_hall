#!/usr/bin/env python3
"""
Script 10 — Build the drug knowledge base (Workstream A2 / B)
============================================================
Produces ``kb/drug_kb.json`` with TWO tiers:

1. ``vocab`` — every RxNorm ingredient (TTY=IN) name -> RxCUI, filtered to
   INN-style names. Answers "is this a real drug?" and supplies the LASA
   nearest-neighbour pool. Needed because the corpus mentions only 662 drugs,
   so a corpus-only KB called every other real drug fictitious (losartan, and
   in fact every "-sartan", was absent).
2. ``records`` — canonical, LABEL-INDEPENDENT facts (class, indication,
   mechanism, RxCUI) for the drugs the corpus does cover. These build the NLI
   premises.

Why this is not leaky
---------------------
Facts are aggregated ONLY over ``entity_type == REAL`` rows, where
``drug_class`` / ``indication`` / ``mechanism`` describe the *actual* drug (a
property of the molecule), not the claim's label. We take the modal (most
frequent) non-empty value per drug, so a single mislabeled row cannot poison a
fact. This KB replaces the leaky ``evidence`` column as the source of NLI
premises, and backs the pipeline's RxNorm verification + LASA stages.

Optional ``--verify-rxnav`` confirms each RxCUI resolves against the live RxNav
REST API (cached to ``kb/_rxnav_cache.json``); once the vocabulary is cached the
build is fully offline and reproducible from the frozen corpus.

Usage:
    python 10_build_kb.py                 # corpus facts + cached RxNorm vocab
    python 10_build_kb.py --refresh-vocab # re-download the ingredient vocabulary
    python 10_build_kb.py --verify-rxnav  # + validate/fill RxCUIs via RxNav
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import config as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

KB_DIR = C.PROJECT_ROOT / "kb"
KB_JSON = KB_DIR / "drug_kb.json"
RXNAV_CACHE = KB_DIR / "_rxnav_cache.json"
RXNAV_BASE = "https://rxnav.nlm.nih.gov/REST"
VOCAB_CACHE = KB_DIR / "_rxnorm_ingredients.json"

# Names admitted to the verification vocabulary / LASA candidate pool.
# RxNorm's ingredient list contains IUPAC systematic names
# ("((4-hydroxybutyl)azanediyl)bis(hexane-6,1-diyl)…") which are never what an
# LLM writes and would pollute nearest-neighbour search; keep INN-style names:
# 1-3 alphabetic words, hyphens allowed.
_INN_RE = re.compile(r"^[a-z][a-z\-]{2,}(?: [a-z][a-z\-]+){0,2}$")
_VOCAB_MIN_LEN = 4
_VOCAB_MAX_LEN = 40


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).lower().strip())


def _clean_rxcui(v: str) -> str:
    """Raw stores rxcui as a float string ('8700.0'); normalize to '8700'."""
    v = str(v).strip()
    if not v or v.lower() == "nan":
        return ""
    m = re.match(r"^(\d+)(?:\.0+)?$", v)
    return m.group(1) if m else v


def _modal(values) -> str:
    """Most-frequent non-empty value (ties broken by first-seen)."""
    vals = [str(v).strip() for v in values if str(v).strip()]
    if not vals:
        return ""
    return Counter(vals).most_common(1)[0][0]


def build_records(df: pd.DataFrame) -> dict[str, dict]:
    real = df[df[C.COL_ENTITY_TYPE].str.upper() == "REAL"].copy()
    real["_norm"] = real[C.COL_DRUG_NAME].map(_norm)

    records: dict[str, dict] = {}
    for key, g in real.groupby("_norm"):
        if not key:
            continue
        display = _modal(g[C.COL_DRUG_NAME]) or key
        records[key] = {
            "display": display,
            "rxcui": _clean_rxcui(_modal(g[C.COL_RXCUI])),
            "drug_class": _modal(g[C.COL_DRUG_CLASS]),
            "broad_class": _modal(g[C.COL_BROAD_CLASS]),
            "indication": _modal(g[C.COL_INDICATION]),
            "mechanism": _modal(g[C.COL_MECHANISM]),
            "n_rows": int(len(g)),
        }
    return records


# ── RxNorm ingredient vocabulary (tier 1: "is this a real drug?") ────────────
def fetch_vocab(refresh: bool = False) -> dict[str, str]:
    """All RxNorm ingredient (TTY=IN) concepts -> {normalized name: rxcui}.

    The corpus only mentions 662 drugs, so a KB built from the corpus alone
    would wrongly call any other real drug fictitious (losartan, and in fact
    every "-sartan", was missing). This tier fixes recall for the "does this
    drug exist" question and supplies the LASA nearest-neighbour pool; the
    corpus-derived fact table (tier 2) still supplies premise facts.

    Cached to kb/_rxnorm_ingredients.json so builds are offline-reproducible.
    """
    import urllib.request

    if VOCAB_CACHE.exists() and not refresh:
        raw = json.loads(VOCAB_CACHE.read_text(encoding="utf-8"))
        print(f"  vocabulary cache: {len(raw):,} raw ingredient concepts")
    else:
        url = f"{RXNAV_BASE}/allconcepts.json?tty=IN"
        print(f"  fetching {url} …")
        with urllib.request.urlopen(url, timeout=120) as r:
            data = json.loads(r.read().decode())
        concepts = (data.get("minConceptGroup") or {}).get("minConcept") or []
        raw = {}
        for c in concepts:
            n = _norm(c.get("name", ""))
            if n and n not in raw:
                raw[n] = str(c.get("rxcui", "")).strip()
        VOCAB_CACHE.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        print(f"  fetched {len(raw):,} ingredient concepts -> {VOCAB_CACHE.name}")

    vocab = {n: r for n, r in raw.items()
             if _VOCAB_MIN_LEN <= len(n) <= _VOCAB_MAX_LEN and _INN_RE.match(n)}
    print(f"  kept {len(vocab):,} INN-style names "
          f"({len(raw) - len(vocab):,} dropped as systematic/chemical names)")
    return vocab


# ── optional RxNav verification ──────────────────────────────────────────────
def verify_rxnav(records: dict[str, dict]) -> dict:
    import time
    import urllib.request

    cache = {}
    if RXNAV_CACHE.exists():
        cache = json.loads(RXNAV_CACHE.read_text(encoding="utf-8"))

    def _lookup(name: str) -> dict:
        if name in cache:
            return cache[name]
        url = f"{RXNAV_BASE}/rxcui.json?name={urllib.request.quote(name)}&search=2"
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                data = json.loads(r.read().decode())
            ids = (data.get("idGroup") or {}).get("rxnormId") or []
            res = {"rxcui": ids[0] if ids else "", "ok": bool(ids)}
        except Exception as e:  # network hiccup — leave for a later pass
            res = {"rxcui": "", "ok": False, "err": str(e)[:80]}
        cache[name] = res
        return res

    stats = {"checked": 0, "confirmed": 0, "filled": 0, "mismatch": 0, "unresolved": 0}
    for i, (key, rec) in enumerate(records.items(), 1):
        r = _lookup(rec["display"])
        stats["checked"] += 1
        if not r["ok"]:
            stats["unresolved"] += 1
        elif not rec["rxcui"]:
            rec["rxcui"] = r["rxcui"]
            rec["rxnav_verified"] = True
            stats["filled"] += 1
        elif r["rxcui"] == rec["rxcui"]:
            rec["rxnav_verified"] = True
            stats["confirmed"] += 1
        else:
            rec["rxnav_rxcui"] = r["rxcui"]      # keep both; corpus value stays canonical
            rec["rxnav_verified"] = True
            stats["mismatch"] += 1
        if i % 50 == 0:
            RXNAV_CACHE.write_text(json.dumps(cache), encoding="utf-8")
            print(f"  … RxNav {i}/{len(records)}  {stats}")
            time.sleep(0.05)
    RXNAV_CACHE.write_text(json.dumps(cache), encoding="utf-8")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-rxnav", action="store_true",
                    help="validate/fill RxCUIs against the live RxNav REST API (cached)")
    ap.add_argument("--no-vocab", action="store_true",
                    help="skip the RxNorm ingredient vocabulary tier (corpus drugs only)")
    ap.add_argument("--refresh-vocab", action="store_true",
                    help="re-download the ingredient vocabulary instead of using the cache")
    args = ap.parse_args()

    KB_DIR.mkdir(parents=True, exist_ok=True)
    if not C.RAW_CSV.exists():
        print(f"ERROR: {C.RAW_CSV} not found.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(C.RAW_CSV, dtype=str).fillna("")
    records = build_records(df)
    print(f"Built {len(records)} real-drug records from {len(df):,} raw rows.")

    # coverage report
    def cov(field):
        return 100 * sum(1 for r in records.values() if r.get(field)) / len(records)
    for f in ["rxcui", "drug_class", "broad_class", "indication", "mechanism"]:
        print(f"  {f:12s} populated: {cov(f):5.1f}%")

    vocab: dict[str, str] = {}
    if not args.no_vocab:
        print("\nBuilding RxNorm ingredient vocabulary (tier 1)…")
        try:
            vocab = fetch_vocab(refresh=args.refresh_vocab)
        except Exception as e:
            print(f"  WARNING: vocabulary unavailable ({e}); "
                  f"falling back to corpus drugs only.", file=sys.stderr)
        missing = [n for n in records if n not in vocab]
        for n in missing:                          # corpus drugs always count as real
            vocab[n] = records[n].get("rxcui", "")
        if vocab:
            print(f"  vocabulary: {len(vocab):,} names "
                  f"({len(missing)} corpus-only names merged in)")
            for probe in ["losartan", "valsartan", "metformin", "fosfomycin"]:
                print(f"    {probe:12s} in vocab: {probe in vocab}")

    rxnav_stats = None
    if args.verify_rxnav:
        print("\nVerifying against RxNav (this hits the network; cached to kb/_rxnav_cache.json)…")
        rxnav_stats = verify_rxnav(records)
        print(f"  RxNav summary: {rxnav_stats}")

    payload = {
        "meta": {
            "source": "pharmaconfuse_raw.csv (entity_type==REAL rows only)",
            "n_drugs": len(records),
            "n_vocab": len(vocab),
            "note": "Two tiers. `records`: modal non-empty facts per corpus drug, "
                    "label-independent, used to build NLI premises (replaces the "
                    "leaky `evidence` column). `vocab`: RxNorm TTY=IN ingredient "
                    "names -> RxCUI, used to answer 'is this a real drug' and to "
                    "generate LASA nearest neighbours.",
            "vocab_source": "RxNav REST /allconcepts.json?tty=IN, "
                            "filtered to INN-style names (1-3 alphabetic words)",
            "rxnav_verified": bool(args.verify_rxnav),
            "rxnav_stats": rxnav_stats,
        },
        "records": records,
        "vocab": vocab,
    }
    KB_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nOK: wrote {KB_JSON}  ({len(records)} fact records, {len(vocab):,} vocabulary names)")


if __name__ == "__main__":
    main()
