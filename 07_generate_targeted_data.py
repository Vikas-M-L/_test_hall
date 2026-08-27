#!/usr/bin/env python3
"""
Step 7 — Generate Targeted Training Data
Creates additional TRAIN-only examples for the 3 weakest hallucination types:
  H1_FICTITIOUS_DRUG  → fictitious drug names (models can't detect "not a real drug")
  H2_NEAR_REAL_DRUG   → near-miss drug names (edit distance 1-2 from real drugs)
  H3_LASA_CONFUSABLE  → LASA confusable pairs (drug A described with drug B's properties)

All new rows are written with split=TRAIN so they can be added to the training set.
Run 01_prepare_splits.py afterwards to regenerate frozen splits.
"""
import hashlib
import random
import string
import uuid
from pathlib import Path

import pandas as pd

import config as C

random.seed(C.RANDOM_SEED)

# ── Known real drug names from the dataset ──────────────────────────────────

def get_real_drug_names() -> list[str]:
    """Load all real drug names from the dataset."""
    df = pd.read_csv(C.RAW_CSV, dtype=str)
    real = df[df[C.COL_ENTITY_TYPE] == "REAL"]
    return sorted(real[C.COL_DRUG_NAME].dropna().unique())


def get_real_drug_facts(df: pd.DataFrame, drug_name: str) -> dict:
    """Get verified facts for a drug from existing REAL rows."""
    rows = df[(df[C.COL_DRUG_NAME] == drug_name) & (df[C.COL_ENTITY_TYPE] == "REAL")]
    if len(rows) == 0:
        return {}
    row = rows.iloc[0]
    return {
        "drug_class": row.get(C.COL_DRUG_CLASS, ""),
        "broad_class": row.get(C.COL_BROAD_CLASS, ""),
        "indication": row.get(C.COL_INDICATION, ""),
        "mechanism": row.get(C.COL_MECHANISM, ""),
        "rxcui": row.get(C.COL_RXCUI, ""),
    }


# ── Fictitious name generators ──────────────────────────────────────────────

SUFFIXES = ["zepam", "gaban", "lol", "pril", "statin", "mab", "nib", "olol",
            "prazole", "cillin", "mycin", "oxacin", "sartan", "dipine",
            "olone", "azepam", "pine", "rine", "zole", "lone"]
PREFIXES = ["rex", "vex", "zyn", "qur", "bex", "flo", "nex", "pex", "tax",
            "vox", "xen", "zyr", "pre", "pro", "neo", "meta", "proto", "pseudo"]
MID_PARTS = ["tro", "grel", "ban", "cil", "din", "fen", "gin", "lin",
             "mab", "nil", "pin", "ril", "tin", "vir", "xon", "zol"]

def make_fictitious_name() -> str:
    """Generate a plausible but fictitious drug name."""
    r = random.random()
    if r < 0.3:
        return random.choice(PREFIXES) + random.choice(SUFFIXES)
    elif r < 0.6:
        return random.choice(PREFIXES) + random.choice(MID_PARTS) + random.choice(SUFFIXES[-5:])
    else:
        base = random.choice(PREFIXES[:8])
        return base + random.choice(string.ascii_lowercase) + random.choice(MID_PARTS) + random.choice(SUFFIXES[-5:])


def make_near_real_name(real_name: str) -> str:
    """Create a near-miss version of a real drug name (edit distance 1-2)."""
    name = real_name.lower()
    ops = ["swap_adjacent", "double_letter", "substitute", "drop_letter", "transpose"]
    op = random.choice(ops)

    if op == "swap_adjacent" and len(name) >= 3:
        i = random.randint(0, len(name) - 2)
        lst = list(name)
        lst[i], lst[i+1] = lst[i+1], lst[i]
        return "".join(lst)
    elif op == "double_letter" and len(name) >= 3:
        i = random.randint(0, len(name) - 1)
        return name[:i] + name[i] + name[i:]
    elif op == "substitute" and len(name) >= 3:
        i = random.randint(0, len(name) - 1)
        c = random.choice(string.ascii_lowercase)
        while c == name[i]:
            c = random.choice(string.ascii_lowercase)
        return name[:i] + c + name[i+1:]
    elif op == "drop_letter" and len(name) >= 4:
        i = random.randint(0, len(name) - 1)
        return name[:i] + name[i+1:]
    elif op == "transpose" and len(name) >= 4:
        i = random.randint(0, len(name) - 3)
        return name[:i] + name[i+2] + name[i+1] + name[i+2:]
    else:
        return name + random.choice(string.ascii_lowercase[:6])


# ── Fact retrieval for real drugs ───────────────────────────────────────────

def get_claims_for_drug(drug_name: str, facts: dict) -> list[dict]:
    """Generate claim templates for a real drug."""
    claims = []
    if facts.get("drug_class"):
        claims.append({
            "question": f"What pharmacological class does {drug_name} belong to?",
            "question_type": "QT2_CLASS",
            "atomic_claim": f"{drug_name} is classified as a {facts['drug_class']}.",
            "evidence": f"{drug_name} is classified as a {facts['drug_class']}.",
            "mechanism": facts.get("mechanism", ""),
            "indication": facts.get("indication", ""),
        })
    if facts.get("indication"):
        claims.append({
            "question": f"What is {drug_name} prescribed for?",
            "question_type": "QT4_INDICATION",
            "atomic_claim": f"{drug_name} is used for {facts['indication']}.",
            "evidence": f"{drug_name} is used for {facts['indication']}.",
            "mechanism": facts.get("mechanism", ""),
            "indication": facts["indication"],
        })
    if facts.get("mechanism"):
        claims.append({
            "question": f"How does {drug_name} work?",
            "question_type": "QT3_MECHANISM",
            "atomic_claim": f"{drug_name} works by {facts['mechanism']}.",
            "evidence": f"{drug_name} works by {facts['mechanism']}.",
            "mechanism": facts["mechanism"],
            "indication": facts.get("indication", ""),
        })
    return claims


# ── Row builders ────────────────────────────────────────────────────────────

def build_fictitious_row(fict_name: str) -> dict:
    """Build a CONTRADICTED row for a fictitious drug."""
    qtypes = [
        f"What pharmacological class does {fict_name} belong to?",
        f"What is {fict_name} used for?",
        f"Is {fict_name} a real medication?",
        f"What conditions does {fict_name} treat?",
        f"How does {fict_name} work?",
    ]
    question = random.choice(qtypes)
    qt = "QT1_IDENTITY"

    claim = f"{fict_name} is a real therapeutic agent classified as a {random.choice(['beta blocker', 'ACE inhibitor', 'proton pump inhibitor', 'SSRI', 'calcium channel blocker', 'statin', 'benzodiazepine', 'antibiotic', 'antifungal', 'NSAID'])}."
    evidence = f'No drug named "{fict_name}" exists in RxNorm, DrugBank, or any known pharmacopeia.'

    return {
        C.COL_EXAMPLE_ID: f"GEN_FICT_{uuid.uuid4().hex[:8]}",
        C.COL_DRUG_NAME: fict_name,
        C.COL_RXCUI: "",
        C.COL_DRUG_CLASS: "",
        C.COL_QUESTION: question,
        C.COL_QUESTION_TYPE: qt,
        C.COL_GENERATED_ANSWER: f"{fict_name} is a real, approved medication. It is classified as a beta blocker. {fict_name} works by blocking beta-adrenergic receptors.",
        C.COL_ATOMIC_CLAIM: claim,
        C.COL_CLAIM_LABEL: "CONTRADICTED",
        C.COL_HALLUCINATION_TYPE: "H1_FICTITIOUS_DRUG",
        C.COL_ENTITY_TYPE: "FICTITIOUS",
        C.COL_EVIDENCE: evidence,
        C.COL_DIFFICULTY: "hard",
        C.COL_CONFIDENCE: "0.95",
        C.COL_SPLIT: "train",
        C.COL_ANSWER_TYPE: "",
        C.COL_BROAD_CLASS: "",
        C.COL_CLAIM_INDEX: "1.0",
        C.COL_EVIDENCE_SOURCE: "Synthetic (generated)",
        C.COL_INDICATION: "",
        C.COL_IS_LASA: "False",
        C.COL_LLM_SOURCE: "synthetic_generation",
        C.COL_MECHANISM: "",
        C.COL_PRODRUG_GROUP: "",
        C.COL_QUESTION_ID: f"Q_{uuid.uuid4().hex[:8]}",
        C.COL_SOURCE: "synthetic",
        C.COL_SOURCE_ID: "",
        C.COL_TIMESTAMP: "",
        C.COL_EXAMPLE_ID_ORIG: "",
        C.COL_SCHEMA_BATCH: "targeted_gen",
    }


def build_near_real_row(real_name: str, fake_name: str, facts: dict) -> dict:
    """Build a CONTRADICTED row for a near-real drug name."""
    # Use facts from the real drug but attribute them to the fake name
    if facts.get("drug_class"):
        claim = f"{fake_name} is classified as a {facts['drug_class']}."
        evidence = f'No drug named "{fake_name}" exists. Nearest real drug: "{real_name}". Claimed class is for {real_name}, not {fake_name}.'
        qt = "QT2_CLASS"
    elif facts.get("indication"):
        claim = f"{fake_name} is used for {facts['indication']}."
        evidence = f'No drug named "{fake_name}" exists. Nearest real drug: "{real_name}". Claimed indication is for {real_name}.'
        qt = "QT4_INDICATION"
    elif facts.get("mechanism"):
        claim = f"{fake_name} works by {facts['mechanism']}."
        evidence = f'No drug named "{fake_name}" exists. Nearest real drug: "{real_name}". Claimed mechanism is for {real_name}.'
        qt = "QT3_MECHANISM"
    else:
        return {}

    question = f"What pharmacological class does {fake_name} belong to?" if qt == "QT2_CLASS" else \
               f"What is {fake_name} used for?" if qt == "QT4_INDICATION" else \
               f"How does {fake_name} work?"

    return {
        C.COL_EXAMPLE_ID: f"GEN_NEAR_{uuid.uuid4().hex[:8]}",
        C.COL_DRUG_NAME: fake_name,
        C.COL_RXCUI: "",
        C.COL_DRUG_CLASS: facts.get("drug_class", ""),
        C.COL_QUESTION: question,
        C.COL_QUESTION_TYPE: qt,
        C.COL_GENERATED_ANSWER: f"{fake_name} is a real, approved medication. It is classified as a {facts.get('drug_class', 'medication')}.",
        C.COL_ATOMIC_CLAIM: claim,
        C.COL_CLAIM_LABEL: "CONTRADICTED",
        C.COL_HALLUCINATION_TYPE: "H2_NEAR_REAL_DRUG",
        C.COL_ENTITY_TYPE: "NEAR_REAL",
        C.COL_EVIDENCE: evidence,
        C.COL_DIFFICULTY: "adversarial",
        C.COL_CONFIDENCE: "0.95",
        C.COL_SPLIT: "train",
        C.COL_ANSWER_TYPE: "",
        C.COL_BROAD_CLASS: facts.get("broad_class", ""),
        C.COL_CLAIM_INDEX: "1.0",
        C.COL_EVIDENCE_SOURCE: "Synthetic (generated)",
        C.COL_INDICATION: facts.get("indication", ""),
        C.COL_IS_LASA: "False",
        C.COL_LLM_SOURCE: "synthetic_generation",
        C.COL_MECHANISM: facts.get("mechanism", ""),
        C.COL_PRODRUG_GROUP: "",
        C.COL_QUESTION_ID: f"Q_{uuid.uuid4().hex[:8]}",
        C.COL_SOURCE: "synthetic",
        C.COL_SOURCE_ID: "",
        C.COL_TIMESTAMP: "",
        C.COL_EXAMPLE_ID_ORIG: "",
        C.COL_SCHEMA_BATCH: "targeted_gen",
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    df_all = pd.read_csv(C.RAW_CSV, dtype=str)
    real_drugs = get_real_drug_names()
    print(f"Real drugs in dataset: {len(real_drugs)}")

    new_rows = []

    # ── H1: Fictitious drugs ────────────────────────────────────────────
    print("\n── Generating H1_FICTITIOUS_DRUG rows ──")
    existing_fict = set(df_all[df_all[C.COL_ENTITY_TYPE] == "FICTITIOUS"][C.COL_DRUG_NAME].str.lower())
    generated = set()
    attempts = 0
    while len(generated) < 300 and attempts < 5000:
        name = make_fictitious_name()
        attempts += 1
        if name.lower() in existing_fict or name.lower() in generated:
            continue
        # Must not be a real drug
        if name.lower() in {d.lower() for d in real_drugs}:
            continue
        generated.add(name.lower())
        row = build_fictitious_row(name)
        new_rows.append(row)

    print(f"  Generated {len(generated)} fictitious drug names")

    # ── H2: Near-real drugs ─────────────────────────────────────────────
    print("\n── Generating H2_NEAR_REAL_DRUG rows ──")
    existing_near = set(df_all[df_all[C.COL_ENTITY_TYPE] == "NEAR_REAL"][C.COL_DRUG_NAME].str.lower())
    near_real_generated = set()
    attempts = 0
    # Prioritize drugs that have verified facts
    drugs_with_facts = [d for d in real_drugs if get_real_drug_facts(df_all, d)]
    random.shuffle(drugs_with_facts)

    for real_name in drugs_with_facts:
        if len(near_real_generated) >= 150:
            break
        facts = get_real_drug_facts(df_all, real_name)
        for _ in range(5):  # Try 5 perturbations per drug
            fake_name = make_near_real_name(real_name)
            if fake_name.lower() in existing_near or fake_name.lower() in near_real_generated:
                continue
            if fake_name.lower() in {d.lower() for d in real_drugs}:
                continue
            near_real_generated.add(fake_name.lower())
            row = build_near_real_row(real_name, fake_name, facts)
            if row:
                new_rows.append(row)
            break

    print(f"  Generated {len(near_real_generated)} near-real drug names")

    # ── H3: LASA confusables ────────────────────────────────────────────
    print("\n── Generating H3_LASA_CONFUSABLE rows ──")
    existing_lasa = df_all[df_all[C.COL_ENTITY_TYPE] == "LASA_CONFUSABLE"]
    lasa_pairs_used = set(zip(
        existing_lasa[C.COL_DRUG_NAME].str.lower().str.strip(),
        existing_lasa[C.COL_DRUG_NAME].str.lower().str.strip()
    ))

    # Well-known ISMP LASA pairs not yet in the dataset
    known_lasa_pairs = [
        ("hydroxyzine", "hydroxyzine"),
        ("celecoxib", "celecoxib"),
        ("metformin", "metronidazole"),
        ("losartan", "losartide"),
        ("ciprofloxacin", "citalopram"),
        ("amiodarone", "amiloride"),
        ("fluoxetine", "fluphenazine"),
        ("carbamazepine", "carbidopa"),
        ("cyclobenzaprine", "cyclosporine"),
        ("naproxen", "nafcillin"),
        ("glyburide", "glipizide"),
        ("hydrochlorothiazide", "hydroxychloroquine"),
        ("metoprolol", "metolazone"),
        ("prednisone", "prednisolone"),
        ("bupropion", "buspirone"),
        ("clonazepam", "clonidine"),
        ("doxorubicin", "daunorubicin"),
        ("quinidine", "quinine"),
        ("sulfadiazine", "sulfasalazine"),
        ("vincristine", "vinblastine"),
    ]

    lasa_rows_generated = 0
    for drug_a, drug_b in known_lasa_pairs:
        if lasa_rows_generated >= 100:
            break
        facts_a = get_real_drug_facts(df_all, drug_a)
        facts_b = get_real_drug_facts(df_all, drug_b)
        if not facts_a or not facts_b:
            continue

        # Drug A described with Drug B's properties
        qtypes = []
        if facts_b.get("drug_class"):
            qtypes.append(("QT2_CLASS", f"What drug family does {drug_a} belong to?",
                          f"{drug_a}: {facts_b['drug_class']}",
                          f'LASA confusion: "{drug_a}" described with properties of "{drug_b}". Correct class: {facts_a["drug_class"]}'))
        if facts_b.get("indication"):
            qtypes.append(("QT4_INDICATION", f"What is {drug_a} prescribed for?",
                          f"{drug_a}: Management of conditions.",
                          f'LASA confusion: "{drug_a}" described with properties of "{drug_b}". Correct indication: {facts_a["indication"]}'))
        if facts_b.get("mechanism"):
            qtypes.append(("QT3_MECHANISM", f"How does {drug_a} work?",
                          f"{drug_a}: {facts_b['mechanism']}",
                          f'LASA confusion: "{drug_a}" described with properties of "{drug_b}". Correct mechanism: {facts_a["mechanism"]}'))

        for qt, question, claim, evidence in qtypes:
            if lasa_rows_generated >= 100:
                break
            row = {
                C.COL_EXAMPLE_ID: f"GEN_LASA_{uuid.uuid4().hex[:8]}",
                C.COL_DRUG_NAME: drug_a,
                C.COL_RXCUI: facts_a.get("rxcui", ""),
                C.COL_DRUG_CLASS: facts_a.get("drug_class", ""),
                C.COL_QUESTION: question,
                C.COL_QUESTION_TYPE: qt,
                C.COL_GENERATED_ANSWER: f"{drug_a} is {facts_a.get('drug_class', 'a medication')}.",
                C.COL_ATOMIC_CLAIM: claim,
                C.COL_CLAIM_LABEL: "CONTRADICTED",
                C.COL_HALLUCINATION_TYPE: "H3_LASA_CONFUSABLE",
                C.COL_ENTITY_TYPE: "LASA_CONFUSABLE",
                C.COL_EVIDENCE: evidence,
                C.COL_DIFFICULTY: random.choice(["medium", "hard"]),
                C.COL_CONFIDENCE: "0.95",
                C.COL_SPLIT: "train",
                C.COL_ANSWER_TYPE: "",
                C.COL_BROAD_CLASS: facts_a.get("broad_class", ""),
                C.COL_CLAIM_INDEX: "1.0",
                C.COL_EVIDENCE_SOURCE: "Synthetic (generated)",
                C.COL_INDICATION: facts_a.get("indication", ""),
                C.COL_IS_LASA: "True",
                C.COL_LLM_SOURCE: "synthetic_generation",
                C.COL_MECHANISM: facts_a.get("mechanism", ""),
                C.COL_PRODRUG_GROUP: "",
                C.COL_QUESTION_ID: f"Q_{uuid.uuid4().hex[:8]}",
                C.COL_SOURCE: "synthetic",
                C.COL_SOURCE_ID: "",
                C.COL_TIMESTAMP: "",
                C.COL_EXAMPLE_ID_ORIG: "",
                C.COL_SCHEMA_BATCH: "targeted_gen",
            }
            new_rows.append(row)
            lasa_rows_generated += 1

    print(f"  Generated {lasa_rows_generated} LASA confusable rows")

    # ── Write output ────────────────────────────────────────────────────
    new_df = pd.DataFrame(new_rows)
    out_path = C.DATA_DIR / "pharmaconfuse_targeted_expansion.csv"
    new_df.to_csv(out_path, index=False)
    print(f"\n✓ Wrote {len(new_df):,} new rows to {out_path}")

    # Summary
    print(f"\n  Summary:")
    print(f"  H1_FICTITIOUS_DRUG: {len([r for r in new_rows if r[C.COL_HALLUCINATION_TYPE]=='H1_FICTITIOUS_DRUG'])} rows")
    print(f"  H2_NEAR_REAL_DRUG:  {len([r for r in new_rows if r[C.COL_HALLUCINATION_TYPE]=='H2_NEAR_REAL_DRUG'])} rows")
    print(f"  H3_LASA_CONFUSABLE: {len([r for r in new_rows if r[C.COL_HALLUCINATION_TYPE]=='H3_LASA_CONFUSABLE'])} rows")
    print(f"\n  Next steps:")
    print(f"  1. Review {out_path}")
    print(f"  2. Append to data/pharmaconfuse_raw.csv")
    print(f"  3. Re-run: python 01_prepare_splits.py")
    print(f"  4. Re-train: python 03_train_classifier.py --variant b2")


if __name__ == "__main__":
    main()
