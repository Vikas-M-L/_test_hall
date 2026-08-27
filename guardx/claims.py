"""
guardx.claims — claim normalization for NLI.

An atomic claim is often anaphoric ("It lowers hepatic glucose production.",
"This action underlies its therapeutic effects."). A cross-encoder NLI model
cannot judge such a hypothesis: with no subject it returns *neutral* regardless
of truth. Measured on cross-encoder/nli-deberta-v3-base with the metformin KB
premise:

    "It lowers hepatic glucose production."        entail 0.038  (neutral 0.96)
    "Metformin lowers hepatic glucose production." entail 0.996

Resolving the leading pronoun to the subject drug is therefore required for the
NLI signal to be meaningful. The resolved string is used ONLY as the NLI
hypothesis; the original claim text is what the UI displays and what the
benchmark reports, so no label information is introduced.
"""
from __future__ import annotations

import re

# Leading anaphor -> replaced by the subject drug name.
_LEADING = re.compile(
    r"^(\s*)(it's|its|it|these|those|they|their|this drug|this medication|"
    r"this agent|the drug|the medication|the agent|this)\b",
    re.IGNORECASE)

# Possessive/oblique anaphors inside the sentence ("its therapeutic effects").
_ITS = re.compile(r"\bits\b", re.IGNORECASE)


# Verb forms that can directly follow a bare subject ("It is…", "They reduce…").
# When a demonstrative ("This <noun>") is followed by something else, the noun is
# the head and the drug becomes possessive ("This action" -> "metformin's action").
_VERBISH = {
    "is", "are", "was", "were", "be", "been", "being", "has", "have", "had",
    "can", "could", "may", "might", "must", "shall", "should", "will", "would",
    "does", "do", "did", "acts", "act", "works", "work", "binds", "bind",
    "blocks", "block", "inhibits", "inhibit", "reduces", "reduce", "lowers",
    "lower", "increases", "increase", "treats", "treat", "causes", "cause",
    "belongs", "belong", "remains", "remain", "occurs", "occur",
}


def resolve_anaphora(claim: str, drug_name: str) -> str:
    """Substitute the subject drug for a leading pronoun in *claim*.

    Returns the claim unchanged when there is no leading anaphor or no drug.
    """
    claim = (claim or "").strip()
    drug = (drug_name or "").strip()
    if not claim or not drug:
        return claim

    # Already names the drug up front -> nothing to resolve.
    if claim.lower().startswith(drug.lower()):
        return claim

    m = _LEADING.match(claim)
    if not m:
        return claim

    anaphor = m.group(2).lower()
    rest = claim[m.end():]
    next_word = re.match(r"\s*([A-Za-z']+)", rest)
    nxt = next_word.group(1).lower() if next_word else ""

    if anaphor in {"its", "it's", "their"}:
        head = f"{m.group(1)}{drug}'s"
    elif anaphor in {"this", "these", "those"} and nxt and nxt not in _VERBISH:
        # "This action …" -> "metformin's action …"
        head = f"{m.group(1)}{drug}'s"
    else:
        head = f"{m.group(1)}{drug}"
    out = f"{head}{rest}"
    # "Metformin's is commonly used" -> tidy the rare possessive+verb case
    out = re.sub(rf"^{re.escape(drug)}'s\s+(is|are|was|were)\b", f"{drug} \\1", out)
    return out


def resolve_its(claim: str, drug_name: str) -> str:
    """Also expand mid-sentence 'its' -> \"<drug>'s\" (used for the NLI hypothesis)."""
    drug = (drug_name or "").strip()
    if not drug:
        return claim
    return _ITS.sub(f"{drug}'s", claim)


def nli_hypothesis(claim: str, drug_name: str) -> str:
    """Full normalization applied before NLI scoring."""
    return resolve_its(resolve_anaphora(claim, drug_name), drug_name)
