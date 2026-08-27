"""
PharmaGuard-X — Detection Pipeline
==================================
Real, modular claim-level hallucination detector. Replaces the former mock.

Flow (run_pipeline):
    answer ─► NER (guardx.ner) ─► entities with char offsets
                     │
                     ├─► RxNorm / LASA resolution (kb.drug_kb) ─► DrugEntity
                     │        verified · lasa_risk · not_found
                     │
    claims  ◄── atomic-claim splitter
      each claim ─► KB premise (kb.premise, label-independent)
                 ─► NLI entailment/contradiction (guardx.nli)
                 ─► signal fusion (guardx.fusion) ─► verdict + confidence

Three interpretable signals are surfaced per claim (StageScores):
    triage      : lexical overlap of claim vs. KB facts (cheap prior)
    nli         : NLI entailment probability vs. KB facts
    kb_verify   : entity/RxNorm trust blended with (1 - contradiction)

The premise is built ONLY from label-independent KB facts, never from the
corpus's leaky ``evidence`` column.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from kb.drug_kb import DrugKB, get_kb, is_near_real
from kb.premise import build_premise
from guardx import fusion as _fusion
from guardx.claims import nli_hypothesis
from guardx.ner import extract_spans
from guardx.nli import get_verifier


# ─── Data classes (UI contract — do not rename fields) ───────────────────────

@dataclass
class DrugEntity:
    name: str
    start_char: int
    end_char: int
    rxnorm_status: str       # "verified" | "not_found" | "lasa_risk"
    rxcui: Optional[str] = None
    drug_class: Optional[str] = None
    indication: Optional[str] = None
    lasa_confused_with: Optional[str] = None
    lasa_confused_rxcui: Optional[str] = None
    lasa_confused_drug_class: Optional[str] = None
    lasa_confused_indication: Optional[str] = None
    lasa_ortho_score: Optional[float] = None
    lasa_phonetic_score: Optional[float] = None


@dataclass
class StageScores:
    cnn_triage: float        # relabeled in UI: "Lexical Triage"
    nli_entailment: float    # "NLI Entailment"
    rag_verification: float  # "Knowledge (RxNorm) Check"


@dataclass
class ClaimVerdict:
    claim_text: str
    verdict: str             # "Supported" | "Hallucinated" | "Uncertain"
    confidence: float
    rationale: str
    evidence_text: Optional[str] = None
    evidence_source: Optional[str] = None
    stage_scores: StageScores = field(default_factory=lambda: StageScores(0, 0, 0))
    referenced_drugs: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    entities: List[DrugEntity]
    claims: List[ClaimVerdict]


# ─── Entity extraction + RxNorm/LASA resolution ──────────────────────────────

def _resolve_entity(span_text: str, kb: DrugKB) -> DrugEntity:
    """Map a raw name span to a DrugEntity with app-facing rxnorm_status.

    verified  : the name is an approved RxNorm ingredient (green). Facts are
                attached when the KB has them; a drug in the vocabulary but not
                the fact table still verifies, just with fewer attributes.
    lasa_risk : NOT in RxNorm but a plausible corruption of a real name (amber;
                the actionable look-alike / near-real / misspelling case)
    not_found : not in RxNorm and not close to any real drug (red; fictitious)
    """
    info = kb.lookup(span_text)
    if info["matched"]:
        return DrugEntity(name=span_text, start_char=0, end_char=0,
                          rxnorm_status="verified", rxcui=info["rxcui"],
                          drug_class=info["drug_class"], indication=info["indication"])

    # `is_near_real`, not `is_lasa_match`: this asks whether an UNKNOWN token is a
    # corrupted real name, so the edit budget applies. Without it, ordinary words
    # that slipped through NER would be reported as look-alike drugs.
    near = kb.nearest(span_text, k=5, exclude_self=True)
    match = next((c for c in near if is_near_real(c)), None)
    if match is not None:
        c = match
        return DrugEntity(
            name=span_text, start_char=0, end_char=0, rxnorm_status="lasa_risk",
            lasa_confused_with=c.name, lasa_confused_rxcui=c.rxcui,
            lasa_confused_drug_class=c.drug_class, lasa_confused_indication=c.indication,
            lasa_ortho_score=c.ortho_score, lasa_phonetic_score=c.phonetic_score)

    return DrugEntity(name=span_text, start_char=0, end_char=0, rxnorm_status="not_found")


def extract_entities(answer_text: str) -> List[DrugEntity]:
    kb = get_kb()
    entities: List[DrugEntity] = []
    for sp in extract_spans(answer_text, kb):
        ent = _resolve_entity(sp.name, kb)
        ent.start_char, ent.end_char = sp.start, sp.end
        entities.append(ent)
    return entities


# ─── Claim decomposition ──────────────────────────────────────────────────────

def _split_claims(answer: str) -> List[str]:
    raw = re.split(r"(?<=[.!?])\s+", answer.strip())
    sents = [s.strip().strip('"').strip("'").strip() for s in raw
             if len(s.strip().split()) >= 5]
    return sents or [answer.strip()]


def _lexical_overlap(premise: str, claim: str) -> float:
    def toks(s):
        return {w for w in re.sub(r"[^a-z0-9 ]", " ", s.lower()).split() if len(w) > 3}
    P, H = toks(premise), toks(claim)
    return len(P & H) / len(H) if H else 0.0


# Claims that begin with a pronoun refer back to the answer's primary drug, not
# to any common-noun drug (e.g. "glucose") that merely co-occurs in the sentence.
_ANAPHORA_RE = re.compile(
    r"^\s*(it|its|it's|this|these|those|they|their|the drug|the medication|the agent)\b",
    re.IGNORECASE)


def _referenced(sent: str, entities: List["DrugEntity"]) -> List["DrugEntity"]:
    primary = entities[0] if entities else None
    named = [e for e in entities if e.name.lower() in sent.lower()]
    if _ANAPHORA_RE.match(sent) and primary is not None:
        return [primary]
    if named:
        return named
    return [primary] if primary is not None else []


# ─── Orchestration ────────────────────────────────────────────────────────────

def run_pipeline(question: str, answer: str) -> PipelineResult:
    kb = get_kb()
    verifier = get_verifier()
    fuser = _fusion.Fusion()

    entities = extract_entities(answer)
    claims_txt = _split_claims(answer)

    # Build premises per claim, referencing the drugs mentioned in that claim.
    premises, ref_lists, ent_feats, hyps = [], [], [], []
    for sent in claims_txt:
        refs = _referenced(sent, entities)

        if refs:
            prem = " ".join(build_premise(e.name, kb) for e in refs)
            # Take the least-trusted referenced entity: one fabricated drug in a
            # sentence is enough to make the whole claim ungroundable.
            worst = min(refs, key=lambda e: _fusion.STATUS_TRUST.get(e.rxnorm_status, 0.5))
            feats = _fusion.entity_features(worst.rxnorm_status,
                                            worst.lasa_ortho_score or 0.0,
                                            worst.lasa_phonetic_score or 0.0)
        else:
            prem = "No drug was identified in the answer."
            feats = _fusion.entity_features("unknown")

        premises.append(prem)
        ref_lists.append([e.name for e in refs])
        ent_feats.append(feats)
        # Resolve leading pronouns so the NLI hypothesis has an explicit subject.
        hyps.append(nli_hypothesis(sent, refs[0].name if refs else ""))

    nli_scores = verifier.score_batch(premises, hyps)

    claims: List[ClaimVerdict] = []
    for sent, prem, nli, feats, refs in zip(
            claims_txt, premises, nli_scores, ent_feats, ref_lists):
        lex = _lexical_overlap(prem, sent)
        verdict, conf, rationale = fuser.fuse(nli, feats, lex)
        kb_verify = 0.5 * feats[0] + 0.5 * (1.0 - nli["contradiction"])
        claims.append(ClaimVerdict(
            claim_text=sent, verdict=verdict, confidence=round(conf, 3),
            rationale=rationale,
            evidence_text=prem,
            evidence_source="RxNorm knowledge base",
            stage_scores=StageScores(cnn_triage=round(lex, 3),
                                     nli_entailment=round(nli["entailment"], 3),
                                     rag_verification=round(kb_verify, 3)),
            referenced_drugs=refs,
        ))

    return PipelineResult(entities=entities, claims=claims)
