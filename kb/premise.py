"""
kb.premise — build honest NLI premises from the knowledge base.

This is the de-leaking core: instead of the corpus's leaky ``evidence`` string
(which is template-generated from the label), the premise is assembled from
label-INDEPENDENT drug facts in the KB. A model must then actually compare the
claim against real drug knowledge.

Premise policy
--------------
* Real drug, facts known -> its canonical facts (class, indication, mechanism,
                      RxCUI).
* Real drug, no facts  -> just its existence and RxCUI. The corpus covers 662
                      drugs but the vocabulary verifies ~8k, so a genuine drug
                      outside the fact table must yield a thinner premise rather
                      than invented attributes.
* Fictitious name  -> an explicit "no such approved drug" statement, plus the
                      nearest real drug (so LASA / near-real cases are grounded).
* Empty / no drug  -> a neutral "no drug identified" statement.

The premise never contains the label or any provenance metadata.
"""
from __future__ import annotations

from typing import Optional

from .drug_kb import DrugKB, is_near_real


def _facts_sentence(name: str, rec: dict) -> str:
    bits = [f"{name} is an approved drug (RxCUI {rec['rxcui']})." if rec.get("rxcui")
            else f"{name} is an approved drug."]
    if rec.get("drug_class"):
        bits.append(f"Drug class: {rec['drug_class']}.")
    if rec.get("indication"):
        bits.append(f"Indication: {rec['indication']}.")
    if rec.get("mechanism"):
        bits.append(f"Mechanism of action: {rec['mechanism']}.")
    return " ".join(bits)


def build_premise(drug_name: str, kb: DrugKB) -> str:
    """Honest, label-independent premise for a single drug name."""
    name = (drug_name or "").strip()
    if not name:
        return "No drug was identified for this claim."

    info = kb.lookup(name)
    if info["matched"]:
        return _facts_sentence(kb.display.get(name.lower().strip(), name),
                               {"rxcui": info["rxcui"], "drug_class": info["drug_class"],
                                "indication": info["indication"], "mechanism": info["mechanism"]})

    # not a real drug — state that, and ground with the nearest real drug
    near = kb.nearest(name, k=1, exclude_self=True)
    if near:
        c = near[0]
        confusable = is_near_real(c)
        s = (f"No approved drug named \"{name}\" exists in RxNorm. "
             f"The most similar approved drug is {c.name} "
             f"(orthographic similarity {c.ortho_score:.2f}, phonetic {c.phonetic_score:.2f})")
        if confusable and (c.drug_class or c.indication):
            s += f", a {c.drug_class or 'medication'}"
            if c.indication:
                s += f" indicated for {c.indication.rstrip('.').lower()}"
        return s + "."
    return f"No approved drug named \"{name}\" exists in RxNorm."


def premise_for_row(drug_name: str, kb: DrugKB) -> str:
    """Row-level convenience wrapper (kept separate for future multi-drug rows)."""
    return build_premise(drug_name, kb)
