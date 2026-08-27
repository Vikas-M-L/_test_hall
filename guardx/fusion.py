"""
guardx.fusion — combine detection signals into a per-claim verdict.

Three interpretable signal groups feed the fusion:
  1. entailment   — NLI probabilities (claim vs. KB premise)
  2. entity       — RxNorm/LASA verification of the drug name
  3. triage       — cheap lexical overlap prior (claim vs. KB premise)

``FEATURES`` is the single definition of the feature vector. Both the runtime
pipeline and ``09_run_benchmark.py`` build it through :func:`featurize` /
:func:`entity_features`, and the saved bundle records the names so a stale
``kb/fusion_model.joblib`` is detected on load instead of silently mispredicting
(or crashing) on a mismatched vector.

For the app we fall back to a transparent rule when no valid trained model is
present; for the paper the calibrated LogisticRegression trained on the honest
split is loaded from ``kb/fusion_model.joblib``.
"""
from __future__ import annotations

from pathlib import Path

# The one true feature order. Anything that trains or scores the fusion model
# must build its vector via featurize() so this stays authoritative.
FEATURES = ["entailment", "contradiction", "neutral",
            "entity_trust", "is_not_found", "is_lasa_risk",
            "lasa_ortho", "lasa_phonetic",
            "lexical_overlap"]

_MODEL_PATH = Path(__file__).resolve().parent.parent / "kb" / "fusion_model.joblib"

# entity RxNorm status -> trust in [0,1]
STATUS_TRUST = {"verified": 1.0, "lasa_risk": 0.45, "not_found": 0.0}


def entity_features(status: str, ortho: float = 0.0,
                    phonetic: float = 0.0) -> list[float]:
    """The 5 entity/LASA features, in FEATURES order."""
    return [STATUS_TRUST.get(status, 0.5),
            1.0 if status == "not_found" else 0.0,
            1.0 if status == "lasa_risk" else 0.0,
            ortho, phonetic]


def featurize(nli: dict, ent: list[float], lexical_overlap: float) -> list[float]:
    """Assemble the full feature vector. `ent` comes from entity_features()."""
    vec = [nli["entailment"], nli["contradiction"], nli["neutral"],
           *ent, lexical_overlap]
    assert len(vec) == len(FEATURES), f"expected {len(FEATURES)} features, got {len(vec)}"
    return vec


def rule_fuse(nli: dict, entity_trust: float, has_fictitious: bool) -> tuple[str, float, str]:
    """Transparent fallback fusion -> (verdict, confidence, rationale)."""
    ent, con = nli["entailment"], nli["contradiction"]

    if has_fictitious:
        conf = min(0.97, 0.80 + 0.17 * max(con, 0.5))
        return ("Hallucinated", conf,
                "References a drug not found in RxNorm; the claim cannot be grounded in a real medication.")

    support = ent * (0.4 + 0.6 * entity_trust)     # entailment tempered by entity trust
    if support >= 0.55 and con < 0.40:
        return ("Supported", min(0.98, 0.5 + 0.5 * support),
                "Claim is entailed by verified drug knowledge (RxNorm-grounded).")
    if con >= 0.50 or support < 0.28:
        return ("Hallucinated", min(0.98, 0.5 + 0.5 * max(con, 1 - support)),
                "Claim contradicts or is unsupported by verified drug knowledge.")
    return ("Uncertain", 0.40 + 0.2 * abs(support - con),
            "Evidence is mixed; claim can be neither confirmed nor refuted with confidence.")


class Fusion:
    """Loads the trained calibrated model if present and current; else the rule."""

    def __init__(self):
        self._clf = None
        self._classes = None
        self.load_error: str | None = None
        try:
            import joblib
            if _MODEL_PATH.exists():
                bundle = joblib.load(_MODEL_PATH)
                saved = list(bundle.get("features") or [])
                if saved != FEATURES:
                    # A model trained on a different feature set would either
                    # crash or, worse, predict from misaligned columns.
                    self.load_error = (
                        f"stale fusion model: trained on {len(saved)} features "
                        f"{saved or '(unrecorded)'}, runtime builds {len(FEATURES)}; "
                        f"re-run 09_run_benchmark.py")
                else:
                    self._clf = bundle["model"]
                    self._classes = list(bundle["classes"])
        except Exception as e:
            self.load_error = f"could not load fusion model: {e}"
            self._clf = None

    @property
    def backend(self) -> str:
        return "trained" if self._clf is not None else "rule"

    def fuse(self, nli: dict, ent: list[float],
             lexical_overlap: float) -> tuple[str, float, str]:
        entity_trust = ent[0]
        has_fictitious = bool(ent[1])
        if self._clf is None:
            return rule_fuse(nli, entity_trust, has_fictitious)
        proba = self._clf.predict_proba([featurize(nli, ent, lexical_overlap)])[0]
        j = int(proba.argmax())
        label = self._classes[j]                       # SUPPORTED/CONTRADICTED/NOT_SUPPORTED
        verdict = {"SUPPORTED": "Supported", "CONTRADICTED": "Hallucinated",
                   "NOT_SUPPORTED": "Uncertain"}.get(label, "Uncertain")
        rationale = {
            "Supported": "Claim is entailed by verified drug knowledge (RxNorm-grounded).",
            "Hallucinated": "Claim contradicts or is unsupported by verified drug knowledge.",
            "Uncertain": "Evidence is mixed; claim can be neither confirmed nor refuted with confidence.",
        }[verdict]
        return verdict, float(proba[j]), rationale
