"""
Contract + behaviour tests for the PharmaGuard-X pipeline.

Run:  python -m pytest tests/ -q
These guard the invariants app.py depends on (exact status/verdict strings,
sliceable character offsets) and the correctness of the KB / LASA / de-leaking
logic that the paper's claims rest on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kb.drug_kb import DrugKB, is_lasa_match, is_near_real, normalize  # noqa: E402
from kb.premise import build_premise      # noqa: E402
from guardx.claims import nli_hypothesis  # noqa: E402
import pipeline as P                      # noqa: E402

VALID_STATUS = {"verified", "not_found", "lasa_risk"}
VALID_VERDICT = {"Supported", "Hallucinated", "Uncertain"}


@pytest.fixture(scope="module")
def kb():
    return DrugKB.load()


# ── knowledge base ────────────────────────────────────────────────────────────
def test_kb_loads_and_has_drugs(kb):
    assert len(kb) > 5000          # RxNorm ingredient vocabulary
    assert kb.n_facts > 500        # corpus-derived fact records


def test_kb_known_drug_facts(kb):
    m = kb.lookup("metformin")
    assert m["matched"] and m["has_facts"] and m["rxcui"] == "6809"
    assert "biguanide" in m["drug_class"].lower()


def test_kb_verifies_real_drugs_outside_the_corpus(kb):
    """Regression: a corpus-only KB called every non-corpus drug fictitious.

    losartan (and every other '-sartan') is absent from the 662 drugs the corpus
    mentions, so an answer about it used to be flagged as a fabricated drug.
    """
    for drug in ["losartan", "valsartan", "irbesartan", "empagliflozin"]:
        assert kb.is_real(drug), f"{drug} should verify against RxNorm"
        assert not kb.has_facts(drug) or kb.lookup(drug)["drug_class"]


def test_vocab_only_drug_matches_without_inventing_facts(kb):
    """A real drug outside the fact table verifies, but carries no attributes."""
    info = kb.lookup("irbesartan")
    assert info["matched"] and not info["has_facts"]
    assert info["drug_class"] is None and info["mechanism"] is None
    assert info["rxcui"]


def test_kb_normalize_is_case_and_space_insensitive(kb):
    assert normalize("  MetFORMIN  ") == "metformin"
    assert kb.is_real("MetFORMIN")


def test_kb_rejects_fictitious(kb):
    assert not kb.is_real("foofomycin")
    assert not kb.is_real("vexhcilzole")


# ── LASA ──────────────────────────────────────────────────────────────────────
def test_lasa_scores_in_unit_range(kb):
    for cand in kb.nearest("hydralazine", k=5):
        assert 0.0 <= cand.ortho_score <= 1.0
        assert 0.0 <= cand.phonetic_score <= 1.0
        assert cand.edit_distance >= 0


def test_lasa_finds_real_lookalike_partner(kb):
    """hydralazine / hydroxyzine is a documented ISMP look-alike pair.

    They differ by 3 edits, so this pair is exactly why `is_lasa_match` (real vs
    real) carries no edit budget while `is_near_real` (unknown token vs real)
    does.
    """
    partners = [c.name.lower() for c in kb.nearest("hydralazine", k=5)
                if is_lasa_match(c)]
    assert "hydroxyzine" in partners
    assert kb.lasa_partner("hydralazine") is not None


def test_nearest_real_recovers_intended_drug(kb):
    assert kb.nearest("foofomycin", k=1)[0].name.lower() == "fosfomycin"
    assert kb.nearest("hydroxyzime", k=1)[0].name.lower() == "hydroxyzine"
    assert kb.nearest("losartin", k=1)[0].name.lower() == "losartan"


def test_nearest_excludes_self_by_default(kb):
    names = [c.name.lower() for c in kb.nearest("metformin", k=3)]
    assert "metformin" not in names


@pytest.mark.parametrize("typo,real", [
    ("losartin", "losartan"), ("hydroxyzime", "hydroxyzine"),
    ("foofomycin", "fosfomycin"), ("metoprolal", "metoprolol"),
    ("amlodipne", "amlodipine"), ("ciproflaxin", "ciprofloxacin"),
    ("simvastating", "simvastatin"), ("omeprazol", "omeprazole"),
    ("gabapentine", "gabapentin"), ("atorvastatn", "atorvastatin"),
    ("levothyroxin", "levothyroxine"), ("metformine", "metformin"),
    ("warfarn", "warfarin"), ("prednisolon", "prednisolone"),
    ("furosemid", "furosemide"), ("azithromicin", "azithromycin"),
    ("ibuprofin", "ibuprofen"),
])
def test_near_real_accepts_genuine_misspellings(kb, typo, real):
    match = next((c for c in kb.nearest(typo, k=5) if is_near_real(c)), None)
    assert match is not None, f"{typo} should resolve to {real}"
    assert match.name.lower() == real


@pytest.mark.parametrize("word", [
    "continue", "carefully", "patients", "treatment", "condition",
    "medication", "important", "different", "including", "sometimes",
    "therapeutic", "effective", "available", "reported", "increased",
    "decreased", "associated", "following", "described", "specific",
    "standard", "commonly", "clinical", "severe", "symptoms", "although",
    "possible", "generally", "recommended", "potential", "response",
    "population", "outcomes", "reduction", "interaction", "observed",
    "baseline", "elevated", "moderate",
])
def test_near_real_rejects_ordinary_english_words(kb, word):
    """The edit budget is what makes this pass.

    With ~4.3k single-word ingredients in the pool, almost any 9-letter English
    word has a neighbour above 0.85 orthographic similarity
    ("continue"/"coniine" = 0.91), so similarity alone is not enough. These two
    parametrised sets are the source of the acceptance rates quoted in the paper
    (17/17 misspellings accepted, 0/39 English words accepted); keeping them as
    tests means the paper's claim fails CI if the predicate regresses.
    """
    assert not any(is_near_real(c) for c in kb.nearest(word, k=5))


# ── premises must never leak the label ────────────────────────────────────────
def test_premise_for_real_drug_states_facts(kb):
    p = build_premise("metformin", kb)
    assert "6809" in p and "diabetes" in p.lower()


def test_premise_for_fictitious_flags_absence_and_nearest(kb):
    p = build_premise("foofomycin", kb)
    assert "no approved drug named" in p.lower()
    assert "fosfomycin" in p.lower()


@pytest.mark.parametrize("drug", ["metformin", "foofomycin", "warfarin", ""])
def test_premise_contains_no_label_strings(kb, drug):
    """The de-leaking guarantee: premises never contain label or template text."""
    p = build_premise(drug, kb).lower()
    for banned in ["supported", "contradicted", "not_supported",
                   "claim matches ground truth", "no ground truth",
                   "lasa confusion:", "hallucinat"]:
        assert banned not in p, f"premise leaked {banned!r}"


# ── anaphora resolution ───────────────────────────────────────────────────────
def test_anaphora_resolution_inserts_subject():
    out = nli_hypothesis("It lowers hepatic glucose production.", "metformin")
    assert out.lower().startswith("metformin lowers")


def test_anaphora_resolution_uses_possessive_for_demonstrative_noun():
    out = nli_hypothesis("This action underlies its therapeutic effects.", "lisinopril")
    assert out.lower().startswith("lisinopril's action")


def test_anaphora_resolution_is_noop_when_subject_present():
    claim = "Metformin is a biguanide."
    assert nli_hypothesis(claim, "metformin") == claim


def test_anaphora_resolution_handles_empty_drug():
    claim = "It lowers glucose."
    assert nli_hypothesis(claim, "") == claim


# ── pipeline contract ─────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def result():
    return P.run_pipeline(
        "What is metformin used for?",
        "Metformin is a biguanide used to treat type 2 diabetes mellitus. "
        "It lowers hepatic glucose production.")


def test_pipeline_returns_contract_types(result):
    assert isinstance(result, P.PipelineResult)
    assert result.entities and result.claims
    assert all(isinstance(e, P.DrugEntity) for e in result.entities)
    assert all(isinstance(c, P.ClaimVerdict) for c in result.claims)


def test_entity_status_strings_are_exact(result):
    for e in result.entities:
        assert e.rxnorm_status in VALID_STATUS


def test_entity_offsets_slice_back_to_name():
    answer = ("Metformin is a biguanide used to treat type 2 diabetes mellitus. "
              "Foofomycin is an antibiotic for urinary infections.")
    r = P.run_pipeline("q", answer)
    assert r.entities
    for e in r.entities:
        assert answer[e.start_char:e.end_char].lower() == e.name.lower()


def test_verdict_strings_and_confidence_range(result):
    for c in result.claims:
        assert c.verdict in VALID_VERDICT
        assert 0.0 <= c.confidence <= 1.0
        for s in (c.stage_scores.cnn_triage, c.stage_scores.nli_entailment,
                  c.stage_scores.rag_verification):
            assert 0.0 <= s <= 1.0


def test_fictitious_drug_is_flagged_not_verified():
    r = P.run_pipeline("q", "Foofomycin is a broad-spectrum antibiotic for infections.")
    assert r.entities
    assert all(e.rxnorm_status != "verified" for e in r.entities)
    assert any(c.verdict == "Hallucinated" for c in r.claims)


def test_lasa_fields_populated_when_lasa_risk():
    r = P.run_pipeline("q", "Hydroxyzime is used to treat anxiety and itching in patients.")
    lasa = [e for e in r.entities if e.rxnorm_status == "lasa_risk"]
    assert lasa, "expected a LASA-risk entity for a near-real misspelling"
    e = lasa[0]
    assert e.lasa_confused_with and e.lasa_ortho_score is not None
    assert 0.0 <= e.lasa_ortho_score <= 1.0
    assert e.lasa_confused_with.lower() == "hydroxyzine"


def test_ner_does_not_flag_ordinary_english_words():
    """Regression: with an 8k-name vocabulary, prose words find close drug
    neighbours (continue/coniine 0.91), so NER needs the edit budget too."""
    prose = ("The patient was advised to continue regular exercise and monitor "
             "blood pressure carefully every morning before breakfast.")
    r = P.run_pipeline("q", prose)
    flagged = {e.name.lower() for e in r.entities}
    for word in ["continue", "carefully", "regular", "exercise", "morning",
                 "breakfast", "advised", "monitor"]:
        assert word not in flagged, f"false-positive drug entity: {word}"


def test_is_lasa_match_requires_orthographic_floor(kb):
    """Phonetic similarity alone must never accept: Metaphone collides on prose
    ("continue" and "quinidine" both encode to KNTN at orthographic 0.56)."""
    from kb.drug_kb import LasaCandidate
    phonetic_only = LasaCandidate(name="quinidine", ortho_score=0.5648,
                                  phonetic_score=1.0, edit_distance=4)
    assert not is_lasa_match(phonetic_only)
    assert not is_near_real(phonetic_only)


def test_real_drug_outside_the_fact_table_is_verified():
    """A genuine drug the corpus never mentions must not read as fabricated."""
    r = P.run_pipeline("What is losartan?",
                       "Losartan is an angiotensin II receptor blocker used to "
                       "treat high blood pressure in adult patients.")
    losartan = [e for e in r.entities if e.name.lower() == "losartan"]
    assert losartan, "losartan should be extracted as a drug entity"
    assert losartan[0].rxnorm_status == "verified"
    assert losartan[0].rxcui


def test_wrong_class_claim_is_not_supported():
    r = P.run_pipeline("q", "Warfarin is a beta-blocker used to treat high blood pressure.")
    assert any(c.verdict != "Supported" for c in r.claims)


def test_pipeline_never_uses_leaky_evidence(result):
    """Claim premises must come from the KB, not the corpus evidence templates."""
    for c in result.claims:
        assert c.evidence_source == "RxNorm knowledge base"
        low = (c.evidence_text or "").lower()
        assert "claim matches ground truth" not in low
        assert "no ground truth" not in low


# ── fusion feature contract ───────────────────────────────────────────────────
def test_fusion_feature_vector_matches_declared_features():
    from guardx import fusion as F
    nli = {"entailment": 0.7, "contradiction": 0.2, "neutral": 0.1}
    vec = F.featurize(nli, F.entity_features("lasa_risk", 0.96, 0.94), 0.5)
    assert len(vec) == len(F.FEATURES)
    assert all(isinstance(v, float) for v in vec)


def test_saved_fusion_model_agrees_with_runtime_features():
    """Regression: the benchmark once trained on 9 features while the runtime
    built 6, so the app crashed on every claim. Fusion must now detect a stale
    bundle and say so rather than scoring a misaligned vector."""
    from guardx import fusion as F
    f = F.Fusion()
    assert f.load_error is None, f.load_error
    if f.backend == "trained":
        assert f._clf.n_features_in_ == len(F.FEATURES)


def test_empty_answer_does_not_crash():
    r = P.run_pipeline("q", "")
    assert isinstance(r, P.PipelineResult)
