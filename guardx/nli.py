"""
guardx.nli — natural-language-inference claim verifier.

Premise  = label-independent KB facts (from kb.premise), NOT the leaky evidence.
Hypothesis = the atomic claim.

Uses a real cross-encoder NLI model when available (config.NLI_BASELINE_MODEL);
degrades to a transparent lexical-overlap proxy so the app always runs. The
paper's headline NLI numbers come from the model path (see 09_run_benchmark.py).
"""
from __future__ import annotations

import re
from functools import lru_cache

import config as C

# cross-encoder/nli-deberta-v3-base logit order: 0=contradiction,1=entailment,2=neutral
_ORDER = {"contradiction": 0, "entailment": 1, "neutral": 2}


class NLIVerifier:
    def __init__(self, model_name: str = C.NLI_BASELINE_MODEL):
        self.model_name = model_name
        self._tok = None
        self._mdl = None
        self._backend = "unloaded"

    # ── model loading (lazy) ──────────────────────────────────────────────────
    def _ensure(self) -> bool:
        if self._backend != "unloaded":
            return self._backend == "model"
        try:
            import torch
            from transformers import (AutoModelForSequenceClassification,
                                      AutoTokenizer)
            self._torch = torch
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._mdl = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
            self._backend = "model"
        except Exception:
            self._backend = "lexical"
        return self._backend == "model"

    @property
    def backend(self) -> str:
        self._ensure()
        return self._backend

    # ── scoring ────────────────────────────────────────────────────────────────
    def score(self, premise: str, hypothesis: str) -> dict:
        return self.score_batch([premise], [hypothesis])[0]

    def score_batch(self, premises: list[str], hypotheses: list[str],
                    batch_size: int = 32) -> list[dict]:
        if self._ensure():
            return self._score_model(premises, hypotheses, batch_size)
        return [self._score_lexical(p, h) for p, h in zip(premises, hypotheses)]

    def _score_model(self, premises, hypotheses, batch_size) -> list[dict]:
        torch = self._torch
        out = []
        for i in range(0, len(premises), batch_size):
            pb = premises[i:i + batch_size]
            hb = hypotheses[i:i + batch_size]
            enc = self._tok(pb, hb, padding=True, truncation=True,
                            max_length=256, return_tensors="pt")
            with torch.no_grad():
                logits = self._mdl(**enc).logits
            probs = torch.softmax(logits, dim=-1).tolist()
            for p in probs:
                out.append({"entailment": p[_ORDER["entailment"]],
                            "contradiction": p[_ORDER["contradiction"]],
                            "neutral": p[_ORDER["neutral"]],
                            "backend": "model"})
        return out

    # lexical fallback: token-overlap entailment; explicit no-such-drug -> contradiction
    @staticmethod
    def _score_lexical(premise: str, hypothesis: str) -> dict:
        def toks(s):
            return {w for w in re.sub(r"[^a-z0-9 ]", " ", s.lower()).split() if len(w) > 3}
        P, H = toks(premise), toks(hypothesis)
        overlap = len(P & H) / len(H) if H else 0.0
        no_drug = "no approved drug named" in premise.lower()
        if no_drug:
            ent, con = 0.10, 0.80
        else:
            ent = min(1.0, 0.15 + 0.85 * overlap)
            con = max(0.0, 0.35 - 0.35 * overlap)
        neu = max(0.0, 1.0 - ent - con)
        return {"entailment": ent, "contradiction": con, "neutral": neu,
                "backend": "lexical"}


@lru_cache(maxsize=1)
def get_verifier() -> NLIVerifier:
    return NLIVerifier()
