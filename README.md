# PharmaGuard-X

Detecting hallucinated drug information in LLM answers — and a cautionary result
about how easy it is to *appear* to do so.

This repository contains three things:

1. **A leakage audit.** Our own fine-tuned DeBERTa-v3 scored a perfect
   **1.0000 macro-F1** on every stratum of our drug-hallucination corpus,
   including held-out drugs and an adversarial challenge split. It was not
   reasoning about medicine. The corpus's per-claim `evidence` field — meant to
   be retrieved supporting text — is generated *from the gold label* by six
   fixed templates covering **52.6%** of rows. A bag-of-words model that reads
   only `evidence`, and never sees the claim, reaches **1.0000**; the same model
   reading only the claim reaches **0.665**. `08_leakage_audit.py` reproduces
   this in seconds.
2. **A leakage-controlled benchmark.** `data/honest/` — the same claims, but the
   label-derived field is removed from every model input and replaced by
   premises assembled from an independent two-tier drug knowledge base;
   train↔eval claim overlap removed; mislabelled synthetic rows repaired;
   label-ambiguous claims flagged rather than hidden.
3. **A detector.** A modular pipeline (drug-name recognition → RxNorm
   verification → look-alike/sound-alike resolution → NLI against KB premises →
   calibrated fusion) reaching **0.911 macro-F1** (at 0.741 recall on hallucinated claims) on the adversarial split
   without ever seeing the leaky field. Plus a Streamlit app that shows every
   stage's reasoning.

> **Not for clinical use.** This is a research prototype. A missed hallucination
> is a patient-safety event; the only appropriate deployment is triage that
> routes flagged claims to a qualified human.

---

## Quick start

```bash
pip install -r requirements.txt
```

Reproduce the headline result (the knowledge base and honest splits are
committed, so this runs immediately):

```bash
python 08_leakage_audit.py
```

```bash
python 09_run_benchmark.py --seeds 42 1 7
```

Run the app:

```bash
streamlit run app.py
```

On Windows, prefix Python commands with `PYTHONIOENCODING=utf-8` so the reports
print correctly.

---

## The leakage story in one table

Identical model class, identical splits, identical features. The only thing that
changes is *which text field is the input*:

| Input given to the classifier | test | cdst_test |
|---|---:|---:|
| `evidence` only (claim never seen) | **1.0000** | **0.9886** |
| `atomic_claim` only | 0.6649 | 0.5869 |
| claim + `evidence` (as originally shipped) | 1.0000 | 0.9977 |

If `evidence` were retrieved support, a classifier denied the claim could not
tell whether the claim is supported *by* it. It can, because `evidence` is a
restatement of the annotation. Six substrings partition the labels with **zero**
cross-contamination — a six-rule string matcher reproduces the corpus.

Two symptoms should prompt this check on any evidence-annotated benchmark: a
single field that reaches near-perfect accuracy alone, and a training loss that
collapses within one epoch. Both were in our logs before we understood them.

---

## Pipeline

```
question + candidate answer
        │
        ├─ 1. recognise  dictionary ∪ INN-morphology ∪ fuzzy  ──► drug entities (+offsets)
        │
        ├─ 2. resolve    RxNorm exact match, else LASA nearest + edit budget
        │                  status ∈ {verified, lasa_risk, not_found}
        │
        ├─ 3. premise    KB facts │ existence-only │ "no such drug" + nearest real
        │   3'. decompose  atomic claims, leading anaphora resolved to the subject
        │
        ├─ 4. entail     cross-encoder NLI: premise vs. claim
        │
        └─ 5. fuse       calibrated logistic model over 9 features
                           ──► verdict + confidence + rationale
```

Entity signals reach the fusion layer directly, bypassing NLI: a fabricated drug
name is decidable without entailment.

### Two-tier knowledge base — and why

`10_build_kb.py` builds two tiers with different jobs:

| Tier | Source | Size | Used for |
|---|---|---:|---|
| Vocabulary | RxNorm ingredients (`TTY=IN`), INN-morphology filtered | 8,133 names | existence check, LASA candidate pool |
| Facts | corpus fact table (class, indication, mechanism, RxCUI) | 662 records | premise attributes |

Conflating them caused a concrete failure: with a facts-only KB, **losartan** — a
common antihypertensive the corpus happens not to discuss — resolved as
*fabricated*, because absence from the fact table was read as absence from
medicine. A drug in tier 1 but not tier 2 is now *verified* with an
existence-only premise. Inventing attributes to fill the gap would put
fabricated facts into the premise the detector reasons over.

### The edit budget

Naive name-similarity does not work at realistic vocabulary sizes, in two
separate ways.

**Phonetic similarity alone cannot accept.** Metaphone collides aggressively:
`continue` and `quinidine` both encode to `KNTN`, giving a phonetic score of
1.00. Any sound-only rule reports a common English verb as an antiarrhythmic.

**Similarity thresholds alone cannot accept either.** With ~4,300 single-word
ingredient names, ordinary prose has close drug neighbours —
`continue`/`coniine` 0.908, `condition`/`coniine` 0.889,
`treatment`/`triamterene` 0.864, `patients`/`patisiran` 0.850 — all above the
0.85 threshold that correctly accepts genuine misspellings.

What separates them is **effort**, not similarity. A typo is a few edits from its
target; a prose word that happens to resemble a drug name is many. Hence:

```
lev(token, real_name) ≤ max(1, ⌊0.25 · len(real_name)⌋)
```

Genuine misspellings stay inside the budget: `losartin`→`losartan` is 1 edit
against a budget of 2, `ciproflaxin`→`ciprofloxacin` 3 against 3. The prose
collisions fall outside it despite their high similarity:
`continue`/`coniine` needs 2 edits against a budget of 1,
`condition`/`coniine` 4 against 1, `treatment`/`triamterene` 5 against 2,
`patients`/`patisiran` 5 against 2. Measured rates: **17/17** genuine
misspellings accepted, **0/39** common English words. Both probe sets are
parametrised unit tests, so these numbers fail CI if the predicate regresses.

The budget applies to only one of two questions, and the code keeps them
separate:

- `is_near_real(candidate)` — *is this unknown token a corrupted real name?*
  A question about effort. **Budget applies.**
- `is_lasa_match(a, b)` — *are these two real names confusable with each other?*
  **Budget must not apply**: `hydralazine`/`hydroxyzine` is a documented ISMP
  confusion pair at 3 edits over a budget of 2. Applying the budget here would
  discard the curated pairs the LASA literature is built on.

---

## Repository layout

```
08_leakage_audit.py         the audit → results/08_leakage_audit.{txt,json}
09_run_benchmark.py         all systems on honest splits → Tables 3–4, calibration
10_build_kb.py              two-tier knowledge base → kb/drug_kb.json
11_build_honest_dataset.py  frozen splits → data/honest/ (de-leaked, repaired)
12_make_paper_assets.py     results/ → paper/tables/, macros, figures

guardx/ner.py               drug-name recognition (dictionary + morphology + fuzzy)
guardx/claims.py            claim decomposition + anaphora resolution
guardx/nli.py               cross-encoder NLI verifier
guardx/fusion.py            the 9-feature contract, single-sourced
pipeline.py                 run_pipeline(question, answer) → PipelineResult
kb/drug_kb.py               vocabulary, nearest-neighbour, is_lasa_match / is_near_real
kb/premise.py               label-independent premise construction
app.py                      Streamlit UI
paper/                      LaTeX source (Overleaf-ready)
tests/                      90 tests over the KB, LASA predicates, contract
```

`config.py` is the single source of column names and paths. `data/frozen/` is the
original leaky corpus, kept as the reference for the audit; `data/honest/` is
what models are evaluated on.

### Reproduction order

```bash
python 10_build_kb.py && python 11_build_honest_dataset.py && python 08_leakage_audit.py && python 09_run_benchmark.py --seeds 42 1 7 && python 12_make_paper_assets.py
```

Splits carry SHA-256 fingerprints. The NLI cache is keyed by a **hash of the
premise–hypothesis text**, not by row count — rebuilding the knowledge base
changes premises while leaving row counts identical, so a count-based key would
silently reuse scores for text no longer in the dataset. The stale-cache message
is not cosmetic; it fired for real during development.

---

## Results

Leakage-controlled. Every honest system sees only the KB premise, the claim, and
the question.

| System | test | cdst_test |
|---|---:|---:|
| Majority class | 0.243 | 0.217 |
| TF-IDF + LogReg (claim only) | 0.500 | 0.574 |
| TF-IDF + LogReg (KB premise + claim) | 0.592 | 0.710 |
| Zero-shot NLI (deberta-v3 mnli) | 0.581 | 0.812 |
| **PharmaGuard-X fusion (ours)** | **0.689** | **0.911** |
| *Oracle: TF-IDF on leaky `evidence`* | *1.000* | *0.994* |

The oracle row is not a competing system. It marks the ceiling that leakage
manufactures — the distance to it is what the original 1.0000 was measuring.
Exact numbers with 95% bootstrap confidence intervals are in
`results/09_benchmark_report.txt`; the table above is regenerated by
`12_make_paper_assets.py`.

**Macro-F1 hides the number that matters for safety.** On `cdst_test` the fusion
model flags hallucinated claims at precision **1.000** but recall **0.741** — it
misses about a quarter of them. On `test`, recall is **0.598** at precision
0.714. A system deployed as a filter is characterised by its misses, so read
these before reading 0.911.

**What is solved and what is not.** Fabricated names (H1, 1.000) and misspellings
(H2, 0.997) are near-ceiling because a vocabulary lookup answers them directly —
any system with an adequate drug vocabulary should match this, and it is not a
modelling achievement. Wrong *mechanism* (H5, **0.214** on cdst_test) is weakest
by a wide margin: "warfarin works by blocking beta-adrenergic receptors" shares
most of its content words with a correct mechanism statement. Look-alike
confusion (H3, 0.636) is the hardest honest case, since the drug name is real and
only its attributes are borrowed.

Excluding the 287 label-ambiguous claims in `test` (see limitations) raises
macro-F1 from 0.689 to **0.711**. `cdst_test` has none, so it is unaffected.

---

## Known limitations

- **The corpus is programmatically generated.** Answers are composed from
  templates over a verified fact table; no live LLM was sampled (every row
  records `offline_simulation` or `synthetic_generation`). This is a *diagnostic*
  benchmark: it measures whether a detector catches error types specified in
  advance, not the natural error distribution of a deployed model.
- **~10.9% of rows have an annotation ceiling.** 14 content-free boilerplate
  claim strings ("This action underlies its therapeutic effects.") appear with
  two or three *different* labels across 1,095 rows. No detector can be correct
  on all of them. They are flagged `claim_label_ambiguous` and reported as a
  `decidable_only` slice rather than deleted — deleting would inflate the
  headline and hide the problem.
- **Pure sound-alike pairs with dissimilar spelling are missed**, by construction
  of the orthographic floor. The fix is a curated confusion list, not a better
  threshold.
- **RxNorm reflects US approvals**, English orthography, English phonetics.
- **No fine-tuned transformer in the honest comparison.** Our only fine-tuned
  result was the leaky one and we declined to reuse it.

`colab_train_b2_deberta_FIXED_(4).ipynb` is the **leaky baseline** that produced
1.0000. It is kept for provenance, not as a result.

---

## Tests

```bash
python -m pytest tests/ -q
```

90 tests covering the knowledge base, both LASA predicates (including the prose
false-positive probes above), premise label-independence, entity offset validity,
and the feature contract. One test loads the saved fusion model and asserts it
agrees with the runtime feature builder: an earlier version trained on nine
features while the deployed pipeline built six, so the app scored misaligned
columns. That is exactly the defect class that produces a paper whose numbers do
not describe the released code.

## Paper

`paper/main.tex` builds on Overleaf (no local LaTeX toolchain required). It
contains **no hand-typed results**: every table is `\input` from `paper/tables/`
and every inline number is a macro in `paper/generated_macros.tex`, all written
by `12_make_paper_assets.py` from the files in `results/`.
