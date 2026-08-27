"""
guardx.ner — drug-name entity extraction with character offsets.

Dependency-light and deterministic. Three passes:

* **dictionary** — longest-match over the KB's NER name set (RxNorm ingredients
  filtered to drug-like names; see ``DrugKB.ner_names``).
* **morphology** — tokens NOT in the vocabulary that end in a clinical INN stem,
  catching fictitious coinages ("foofomycin").
* **fuzzy** — tokens within a small edit budget of a real name, catching
  misspellings whose corrupted suffix defeats morphology ("Hydroxyzime").

Every returned span satisfies ``answer[start:end].lower() == name.lower()`` so
the UI highlighter can slice it back exactly.

scispaCy (en_ner_bc5cdr_md) is used automatically IF installed, to widen recall;
the pipeline works fully without it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from kb.drug_kb import DrugKB, is_near_real

# Clinical name morphology — common INN stems/suffixes. A token that ends in one
# of these and is >=5 chars is a plausible drug name even if not in the KB.
_DRUG_SUFFIXES = (
    "mycin", "cillin", "cycline", "floxacin", "conazole", "azole", "prazole",
    "pril", "sartan", "olol", "dipine", "statin", "tinib", "ciclib", "mab",
    "nib", "vir", "gliptin", "glitazone", "parin", "xaban", "afil", "prost",
    "caine", "codone", "morphone", "azepam", "azolam", "barbital", "oxetine",
    "triptan", "setron", "dronate", "tidine", "pramine", "idone", "apine",
    "arabine", "rubicin", "taxel", "platin", "leukin", "ximab", "zumab",
)
_STOPWORDS = {
    "using", "being", "which", "there", "their", "these", "those", "about",
    "would", "could", "should", "patients", "treatment", "clinical", "therapy",
    "effects", "action", "properties", "medication", "medications", "disease",
    "commonly", "typically", "generally", "usually", "however", "therefore",
    "because", "although", "between", "within", "während", "against", "through",
    "including", "associated", "increased", "decreased", "reported", "known",
    "class", "classified", "indicated", "prescribed", "administered", "dosage",
    "dose", "doses", "tablet", "tablets", "capsule", "injection", "adults",
    "children", "blood", "pressure", "heart", "failure", "diabetes", "infection",
    "infections", "pain", "anxiety", "depression", "cancer", "receptor",
    "receptors", "enzyme", "inhibitor", "agonist", "antagonist", "activity",
    "mechanism", "primary", "second", "first", "third", "other", "such",
}
_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")

# A token not in the vocabulary is still treated as a drug mention if it is a
# plausible *misspelling* of a real drug name. That test is `is_near_real`, which
# requires orthographic similarity AND a small edit budget — both are needed,
# because with ~4.4k single-word ingredients in the pool almost any 9-letter
# English word has some neighbour above 0.85 orthographic similarity
# ("continue"/"coniine" 0.91), while genuine typos are 1-3 edits away.
_FUZZY_MIN_LEN = 6
_FUZZY_K = 5


@dataclass
class EntitySpan:
    name: str
    start: int
    end: int
    in_kb: bool          # exact vocabulary (dictionary) hit


def _dictionary_spans(text: str, kb: DrugKB) -> list[EntitySpan]:
    """Exact, longest-first matches of known drug names, with word boundaries."""
    return [EntitySpan(m.group(0), m.start(), m.end(), in_kb=True)
            for m in kb.ner_pattern().finditer(text)]


def _morphology_spans(text: str, kb: DrugKB) -> list[EntitySpan]:
    """Non-vocabulary tokens that are drug mentions by morphology or by proximity."""
    spans: list[EntitySpan] = []
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
        low = tok.lower()
        if low in _STOPWORDS or kb.is_real(low):
            continue

        by_suffix = len(low) >= 5 and any(low.endswith(s) for s in _DRUG_SUFFIXES)
        by_fuzzy = False
        if not by_suffix and len(low) >= _FUZZY_MIN_LEN:
            # scan several candidates: the closest by orthography may exceed the
            # edit budget while a slightly-lower-scoring one does not.
            by_fuzzy = any(is_near_real(c)
                           for c in kb.nearest(low, k=_FUZZY_K, exclude_self=True))

        if by_suffix or by_fuzzy:
            spans.append(EntitySpan(tok, m.start(), m.end(), in_kb=False))
    return spans


def _try_scispacy(text: str, kb: DrugKB) -> list[EntitySpan]:
    try:
        import spacy  # noqa
        nlp = _load_scispacy()
        if nlp is None:
            return []
        doc = nlp(text)
        out = []
        for ent in doc.ents:
            if ent.label_ in {"CHEMICAL", "DRUG"}:
                out.append(EntitySpan(ent.text, ent.start_char, ent.end_char,
                                      in_kb=kb.is_real(ent.text)))
        return out
    except Exception:
        return []


_SCISPACY = "unset"


def _load_scispacy():
    global _SCISPACY
    if _SCISPACY == "unset":
        try:
            import spacy
            _SCISPACY = spacy.load("en_ner_bc5cdr_md")
        except Exception:
            _SCISPACY = None
    return _SCISPACY


def _dedupe(spans: list[EntitySpan]) -> list[EntitySpan]:
    """Drop spans contained in a longer span; prefer KB hits on exact overlap."""
    spans = sorted(spans, key=lambda s: (s.start, -(s.end - s.start)))
    kept: list[EntitySpan] = []
    for s in spans:
        drop = False
        for k in kept:
            if s.start >= k.start and s.end <= k.end:      # contained
                drop = True
                break
            if s.start == k.start and s.end == k.end:
                drop = True
                break
        if not drop:
            kept.append(s)
    return sorted(kept, key=lambda s: s.start)


def extract_spans(text: str, kb: DrugKB) -> list[EntitySpan]:
    spans = _dictionary_spans(text, kb) + _morphology_spans(text, kb) + _try_scispacy(text, kb)
    return _dedupe(spans)
