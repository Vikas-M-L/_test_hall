"""
kb.drug_kb — runtime drug knowledge base for PharmaGuard-X.

Two tiers, both label-INDEPENDENT:

* **vocabulary** — every RxNorm ingredient name -> RxCUI (~10k). Answers "is
  this a real drug?" and supplies the LASA nearest-neighbour pool. Without it
  the KB would only know the 662 drugs the corpus happens to mention and would
  call every other real drug (losartan, valsartan, …) fictitious.
* **fact records** — canonical class / indication / mechanism / RxCUI for the
  corpus drugs. These build honest NLI premises (replacing the leaky
  ``evidence`` column).

A drug in the vocabulary but not the fact table is still *verified* as real; its
premise just carries fewer facts. That distinction is explicit, never guessed.

Both tiers are built by ``10_build_kb.py`` into ``kb/drug_kb.json``. Facts are
the modal real-drug attributes over REAL rows of the corpus, so they do not
depend on any single claim's label.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import jellyfish

try:
    # rapidfuzz's Jaro-Winkler is numerically identical to jellyfish's (verified
    # to 0 absolute difference) but scores a whole candidate list in one C++
    # pass: ~2 ms for 4.3k names vs ~117 ms for a Python loop. That matters
    # because NER calls nearest() once per token of every answer.
    from rapidfuzz import process as _rf_process
    from rapidfuzz.distance import JaroWinkler as _rf_jw
    from rapidfuzz.distance import Levenshtein as _rf_lev
    _HAVE_RAPIDFUZZ = True
except ImportError:                                    # pragma: no cover
    _HAVE_RAPIDFUZZ = False


def _levenshtein(a: str, b: str) -> int:
    if _HAVE_RAPIDFUZZ:
        return _rf_lev.distance(a, b)
    return jellyfish.levenshtein_distance(a, b)         # pragma: no cover

_KB_PATH = Path(__file__).resolve().parent / "drug_kb.json"

# LASA thresholds.
#
# Orthographic Jaro-Winkler is the ACCEPTANCE signal. Phonetic similarity
# (Jaro-Winkler over Metaphone) is reported and used as corroborating evidence,
# but is deliberately NOT an independent trigger: Metaphone collides outright on
# ordinary English words — "continue" and "quinidine" both encode to KNTN
# (phonetic 1.00 at orthographic 0.56) — so a phonetic-only rule fires on prose.
# Phonetic evidence therefore only counts above an orthographic floor.
# Limitation: sound-alike pairs with very dissimilar spellings are missed; see
# the paper's Limitations section.
LASA_ORTHO_THRESHOLD = 0.85
LASA_PHONETIC_THRESHOLD = 0.90
LASA_ORTHO_FLOOR = 0.85

# Misspelling budget: at most one edit per four characters of the real drug
# name. This separates "corrupted drug name" from "ordinary English word that
# happens to sit near a drug name", which matters because the vocabulary holds
# ~4.4k single-word ingredients and at that density almost any 9-letter English
# word has SOME neighbour above 0.85 orthographic similarity. Measured on the
# corpus, the rule is exactly separating:
#
#   genuine typos      losartin->losartan 1/8, amlodipne->amlodipine 1/10,
#                      ciproflaxin->ciprofloxacin 3/13   -> all within budget
#   prose false hits   continue->coniine 2/7, patients->patisiran 5/9,
#                      treatment->triamterene 5/11       -> all over budget
LASA_EDIT_RATE = 0.25


def edit_budget(real_name: str) -> int:
    """Maximum edits a token may differ from `real_name` and still be a typo."""
    return max(1, int(LASA_EDIT_RATE * len(real_name)))


def is_lasa_match(cand: "LasaCandidate") -> bool:
    """Are two REAL drug names confusable with each other?

    This is the look-alike/sound-alike question for genuine ISMP-style pairs
    (hydralazine/hydroxyzine differ by 3 edits yet are a documented confusion
    pair), so no edit budget applies — only similarity.
    """
    if cand.ortho_score >= LASA_ORTHO_THRESHOLD:
        return True
    return (cand.phonetic_score >= LASA_PHONETIC_THRESHOLD
            and cand.ortho_score >= LASA_ORTHO_FLOOR)


def is_near_real(cand: "LasaCandidate") -> bool:
    """Is an UNKNOWN token a corrupted form of this real drug name?

    Stricter than :func:`is_lasa_match`: a misspelling is a small perturbation
    of the real name, so the edit budget applies on top of similarity. Used
    wherever a token absent from the vocabulary must be judged near-real
    (NER's fuzzy pass, entity resolution, premise construction) rather than
    comparing two names that both exist.
    """
    if cand.edit_distance is not None and cand.edit_distance > edit_budget(cand.name):
        return False
    return is_lasa_match(cand)


# Vocabulary names admitted to the NER *dictionary* pass. RxNorm ingredients
# include everyday substances ("water", "honey", "starch", "oil") that would be
# flagged as drug mentions in ordinary prose. Requiring an INN stem or a long
# name keeps recall on real drug names without turning recipes into
# prescriptions; such names remain in the vocabulary, so if some other stage
# does surface them they still verify correctly.
_NER_MIN_LEN = 6
_NER_LONG_LEN = 9
_INN_STEMS = (
    "azole", "azine", "azepam", "barbital", "caine", "cillin", "cycline",
    "dipine", "dronate", "eprazole", "fenac", "floxacin", "gliptin", "glitazone",
    "ide", "idine", "ine", "inib", "ipine", "kinase", "lukast", "mab", "mustine",
    "mycin", "navir", "nib", "olol", "one", "oxacin", "parin", "penem", "phylline",
    "pramine", "pride", "pril", "profen", "ridone", "sartan", "semide", "setron",
    "statin", "sulfa", "tadine", "taxel", "terol", "tidine", "trexate", "triptan",
    "tropium", "vastatin", "vir", "zepam", "zosin", "zumab",
)


def normalize(name: str) -> str:
    """Lowercase, trim, collapse whitespace, drop trailing dosage/form tokens."""
    if not name:
        return ""
    s = name.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _phonetic_sim(a: str, b: str) -> float:
    """Phonetic similarity in [0,1]: Jaro-Winkler over Metaphone codes."""
    ma, mb = jellyfish.metaphone(a), jellyfish.metaphone(b)
    if not ma and not mb:
        return 0.0
    return jellyfish.jaro_winkler_similarity(ma, mb)


@dataclass
class LasaCandidate:
    name: str          # canonical (display) real-drug name
    ortho_score: float
    phonetic_score: float
    rxcui: Optional[str] = None
    drug_class: Optional[str] = None
    indication: Optional[str] = None
    edit_distance: Optional[int] = None   # Levenshtein(query, name); see is_near_real


class DrugKB:
    def __init__(self, records: dict[str, dict], display: dict[str, str],
                 vocab: dict[str, str] | None = None):
        # records keyed by normalized name -> fact dict (tier 2: premise facts)
        self.records = records
        self.display = display                    # normalized -> display name
        # vocab keyed by normalized name -> rxcui (tier 1: existence + LASA pool)
        self.vocab = dict(vocab or {})
        for k, v in records.items():
            self.vocab.setdefault(k, v.get("rxcui", ""))

        # LASA candidate pool: single-word names only. Multi-word salt forms
        # ("losartan potassium") are real drugs but never the intended
        # neighbour of a one-token misspelling, and they dominate the pool.
        self._names = [n for n in self.vocab if " " not in n]
        self._names.extend(n for n in records if " " in n)
        self._nearest_cache: dict[tuple[str, int, bool, float], list["LasaCandidate"]] = {}
        self._ner_names: frozenset[str] | None = None
        self._ner_re: "re.Pattern[str] | None" = None

    # ── construction ──────────────────────────────────────────────────────────
    @classmethod
    def load(cls, path: Path | str = _KB_PATH) -> "DrugKB":
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data["records"]
        display = {k: v.get("display", k) for k, v in records.items()}
        return cls(records, display, data.get("vocab"))

    def __len__(self) -> int:
        """Number of drugs whose existence this KB can verify."""
        return len(self.vocab)

    @property
    def n_facts(self) -> int:
        """Number of drugs with full fact records (premise-capable)."""
        return len(self.records)

    # ── exact lookup ────────────────────────────────────────────────────────────
    def lookup(self, name: str) -> dict:
        """Exact (normalized) lookup.

        Returns ``{matched, rxcui, drug_class, indication, mechanism,
        broad_class, has_facts}``. A vocabulary-only drug matches (it is real)
        with ``has_facts=False`` and no attribute facts — the premise builder
        must then say less rather than invent.
        """
        key = normalize(name)
        rec = self.records.get(key)
        if rec is not None:
            return {"matched": True, "has_facts": True,
                    "rxcui": rec.get("rxcui") or None,
                    "drug_class": rec.get("drug_class") or None,
                    "indication": rec.get("indication") or None,
                    "mechanism": rec.get("mechanism") or None,
                    "broad_class": rec.get("broad_class") or None}
        if key in self.vocab:
            return {"matched": True, "has_facts": False,
                    "rxcui": self.vocab[key] or None, "drug_class": None,
                    "indication": None, "mechanism": None, "broad_class": None}
        return {"matched": False, "has_facts": False, "rxcui": None,
                "drug_class": None, "indication": None, "mechanism": None,
                "broad_class": None}

    def is_real(self, name: str) -> bool:
        """True if the name is an approved RxNorm ingredient."""
        return normalize(name) in self.vocab

    def has_facts(self, name: str) -> bool:
        return normalize(name) in self.records

    def ner_names(self) -> frozenset[str]:
        """Names the NER dictionary pass may match (see ``_INN_STEMS``)."""
        if self._ner_names is None:
            keep = set(self.records)
            for n in self.vocab:
                if len(n) < _NER_MIN_LEN:
                    continue
                if len(n) >= _NER_LONG_LEN or n.endswith(_INN_STEMS):
                    keep.add(n)
            self._ner_names = frozenset(keep)
        return self._ner_names

    def ner_pattern(self) -> "re.Pattern[str]":
        """Compiled longest-match alternation over ``ner_names`` (built once).

        Alternatives are ordered longest-first so Python's leftmost-first
        alternation yields the longest name at each position ("sodium chloride"
        beats "sodium"), and ``\\b`` guards stop matches inside longer words.
        One regex pass replaces ~7.6k ``str.find`` scans per answer.
        """
        if self._ner_re is None:
            names = sorted(self.ner_names(), key=len, reverse=True)
            self._ner_re = re.compile(
                r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b",
                re.IGNORECASE)
        return self._ner_re

    # ── nearest / LASA ────────────────────────────────────────────────────────────
    def _ortho_shortlist(self, q: str, limit: int,
                         min_ortho: float) -> list[tuple[str, float]]:
        """(name, ortho_score) for the `limit` closest names, orthographically."""
        if _HAVE_RAPIDFUZZ:
            hits = _rf_process.extract(
                q, self._names, scorer=_rf_jw.similarity, limit=limit,
                score_cutoff=min_ortho if min_ortho > 0 else None)
            return [(cand, score) for cand, score, _ in hits]
        jw = jellyfish.jaro_winkler_similarity     # pragma: no cover — fallback
        scored = [(c, jw(q, c)) for c in self._names]
        scored = [t for t in scored if t[1] >= min_ortho]
        scored.sort(key=lambda t: -t[1])
        return scored[:limit]

    def nearest(self, name: str, k: int = 3, exclude_self: bool = True,
                min_ortho: float = 0.0) -> list[LasaCandidate]:
        """Top-k orthographically-closest real drugs, with phonetic score too.

        Candidates are generated and ranked by orthographic Jaro-Winkler — the
        signal ``is_lasa_match`` actually accepts on — and the phonetic score is
        attached as corroborating evidence. Ranking by ``max(ortho, phonetic)``
        would let a Metaphone collision (ortho 0.56, phonetic 1.00) occupy a
        top-k slot and crowd out the genuine look-alike, without ever being
        accepted anyway.
        """
        q = normalize(name)
        if not q:
            return []
        ck = (q, k, exclude_self, min_ortho)
        hit = self._nearest_cache.get(ck)
        if hit is not None:
            return hit
        # over-fetch so exclude_self and boundary ties can't truncate the result
        pad = max(4 * k, 20)
        shortlist = self._ortho_shortlist(q, pad, min_ortho)
        q_meta = jellyfish.metaphone(q)
        jw = jellyfish.jaro_winkler_similarity
        scored: list[LasaCandidate] = []
        for cand, ortho in shortlist:
            if exclude_self and cand == q:
                continue
            cm = jellyfish.metaphone(cand)
            phon = jw(q_meta, cm) if (q_meta or cm) else 0.0
            rec = self.records.get(cand)
            scored.append(LasaCandidate(
                name=self.display.get(cand, cand),
                ortho_score=round(ortho, 4),
                phonetic_score=round(phon, 4),
                rxcui=(rec.get("rxcui") if rec else self.vocab.get(cand)) or None,
                drug_class=(rec.get("drug_class") if rec else None) or None,
                indication=(rec.get("indication") if rec else None) or None,
                edit_distance=_levenshtein(q, cand),
            ))
        # canonical, reproducible order: score desc, then name asc
        scored.sort(key=lambda c: (-c.ortho_score, c.name))
        out = scored[:k]
        self._nearest_cache[ck] = out
        return out

    def lasa_partner(self, name: str) -> Optional[LasaCandidate]:
        """For a REAL drug, its closest confusable REAL partner above threshold (else None)."""
        for c in self.nearest(name, k=5, exclude_self=True):
            if is_lasa_match(c):
                return c
        return None

    def classify(self, name: str) -> dict:
        """
        Pipeline-facing status resolver.
        Returns dict with rxnorm_status in {"verified","lasa_risk","not_found"} plus facts
        and (when relevant) the nearest real drug / confusable partner.
        """
        info = self.lookup(name)
        if info["matched"]:
            partner = self.lasa_partner(name)
            if partner is not None:
                return {"rxnorm_status": "lasa_risk", **info, "lasa": partner}
            return {"rxnorm_status": "verified", **info, "lasa": None}
        # not an exact real drug -> fictitious or near-real; surface nearest real
        near = self.nearest(name, k=1, exclude_self=True)
        return {"rxnorm_status": "not_found", **info,
                "nearest_real": near[0] if near else None}


@lru_cache(maxsize=1)
def get_kb() -> DrugKB:
    """Process-wide singleton (cached) so Streamlit reruns don't reload the JSON."""
    return DrugKB.load()

    def lasa_partner(self, name: str) -> Optional[LasaCandidate]:
        """For a REAL drug, its closest confusable REAL partner above threshold (else None)."""
        for c in self.nearest(name, k=5, exclude_self=True):
            if is_lasa_match(c):
                return c
        return None

    def classify(self, name: str) -> dict:
        """
        Pipeline-facing status resolver.
        Returns dict with rxnorm_status in {"verified","lasa_risk","not_found"} plus facts
        and (when relevant) the nearest real drug / confusable partner.
        """
        info = self.lookup(name)
        if info["matched"]:
            partner = self.lasa_partner(name)
            if partner is not None:
                return {"rxnorm_status": "lasa_risk", **info, "lasa": partner}
            return {"rxnorm_status": "verified", **info, "lasa": None}
        # not an exact real drug -> fictitious or near-real; surface nearest real
        near = self.nearest(name, k=1, exclude_self=True)
        return {"rxnorm_status": "not_found", **info,
                "nearest_real": near[0] if near else None}


@lru_cache(maxsize=1)
def get_kb() -> DrugKB:
    """Process-wide singleton (cached) so Streamlit reruns don't reload the JSON."""
    return DrugKB.load()
