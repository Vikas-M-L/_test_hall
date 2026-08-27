#!/usr/bin/env python3
"""
Script 12 — Generate every table and inline number used by the paper
====================================================================
The paper contains no hand-typed results. Each table is ``\\input``-ed from
``paper/tables/`` and each inline number is a macro from
``paper/generated_macros.tex``, both written here from the result artifacts:

    results/08_leakage_audit.json     -> leakage audit + evidence-template tables
    results/09_benchmark_results.json -> main results, slices, calibration
    data/honest/*.csv                 -> dataset composition table

Figures are the job of ``13_make_figures.py``; nothing here writes to
``paper/figures/``, so a figure and the table beside it cannot come from two
different generators and drift apart.

Re-running this after a fresh benchmark updates the paper end-to-end, so a stale
number cannot survive in the PDF.

Usage:
    python 12_make_paper_assets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

PAPER = C.PROJECT_ROOT / "paper"
TABLES = PAPER / "tables"
FIGS = PAPER / "figures"   # read by nobody here; see 13_make_figures.py
HONEST = C.DATA_DIR / "honest"

SPLITS = ["train", "validation", "test", "cdst_test"]
EVALS = ["test", "cdst_test"]
LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]

# Display names, and the order rows appear in the main table.
SYSTEM_ORDER = [
    ("majority", r"Majority class"),
    ("tfidf-claim", r"TF-IDF + LogReg \textsc{(claim only)}"),
    ("tfidf-premise+claim", r"TF-IDF + LogReg \textsc{(kb premise + claim)}"),
    ("nli-zeroshot", r"Zero-shot NLI \textsc{(deberta-v3 mnli)}"),
    # Trained on GPU and folded in from results/extern_preds/ — see
    # load_extern_preds in 09_run_benchmark.py. Absent from the table if the
    # notebook has not been run, rather than shown as a placeholder.
    ("deberta-honest", r"Fine-tuned DeBERTa-v3-base \textsc{(kb premise + claim)}"),
    ("guardx-fusion (ours)", r"\textbf{PharmaGuard-X fusion (ours)}"),
    ("[oracle] tfidf-evidence(LEAKY)", r"\emph{Oracle: TF-IDF on leaky \texttt{evidence}}"),
]

TYPE_DESC = {
    "S1_FACTUAL": "faithful statement (negative class)",
    "H1_FICTITIOUS_DRUG": "drug name does not exist",
    "H2_NEAR_REAL_DRUG": "misspelling of a real drug",
    "H3_LASA_CONFUSABLE": "real drug, look-alike partner's properties",
    "H4_WRONG_CLASS": "wrong pharmacological class",
    "H5_WRONG_MECHANISM": "wrong mechanism of action",
    "H6_WRONG_INDICATION": "wrong indication",
    "H7_MIXED": "several errors in one claim",
    "U1_UNSUPPORTED": "claim not decidable from the KB",
}


# ── helpers ───────────────────────────────────────────────────────────────────
def esc(s: str) -> str:
    """Escape a plain string for LaTeX text mode."""
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"),
                 ("%", r"\%"), ("#", r"\#"), ("$", r"\$"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\^{}")]:
        s = s.replace(a, b)
    return s


def load_json(path: Path, what: str) -> dict:
    if not path.exists():
        sys.exit(f"ERROR: {path} missing — {what}")
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body.rstrip() + "\n", encoding="utf-8")
    print(f"  wrote {path.relative_to(C.PROJECT_ROOT)}")


def tabular(colspec: str, header: list[str], rows: list[list[str]],
            caption: str, label: str, note: str = "",
            rules_after: list[int] | None = None) -> str:
    """A booktabs table. `rules_after` inserts \\midrule after those row indices."""
    rules_after = rules_after or []
    out = [r"\begin{table}[t]", r"\centering", r"\small",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule"]
    for i, r in enumerate(rows):
        out.append(" & ".join(r) + r" \\")
        if i in rules_after:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    if note:
        out.append(rf"\\[2pt]\parbox{{\linewidth}}{{\footnotesize {note}}}")
    out.append(r"\end{table}")
    return "\n".join(out)


# ── Table: leakage audit ──────────────────────────────────────────────────────
def table_leakage(audit: dict) -> str:
    """Evidence-only vs claim-only shortcut classifiers (the leakage evidence)."""
    want = [("evidence-only 3c", r"\texttt{evidence} only"),
            ("claim-only 3c", r"\texttt{atomic\_claim} only"),
            ("claim+evidence 3c", r"claim + \texttt{evidence} (as shipped)")]
    by = {(r["probe"], r["split"]): r for r in audit["shortcut"]}
    rows = []
    for probe, disp in want:
        cells = [disp]
        for sp in ["TEST", "CDST_TEST"]:
            r = by.get((probe, sp))
            cells += ([f"{r['macro_f1']:.4f}", f"{r['accuracy']:.4f}"] if r
                      else ["--", "--"])
        rows.append(cells)
    cov = audit["template_coverage"]
    note = (f"Identical model class and features in every row; only the input text "
            f"changes. A classifier that reads only \\texttt{{evidence}} --- and never "
            f"sees the claim --- recovers the label almost perfectly, so "
            f"\\texttt{{evidence}} is not retrieved support but a restatement of the "
            f"annotation. {cov['matched']:,} of {cov['total']:,} rows "
            f"({100 * cov['matched'] / cov['total']:.1f}\\%) match one of six "
            f"label-deterministic templates (Table~\\ref{{tab:templates}}).")
    return tabular(
        "lrrrr",
        [r"\textbf{Input given to the classifier}",
         r"\multicolumn{2}{c}{\textbf{test}}",
         r"\multicolumn{2}{c}{\textbf{cdst\_test}}"],
        rows,
        caption=("Leakage audit. TF-IDF + logistic regression trained on the "
                 "original PharmaConfuse splits, varying only which text field is "
                 "the input. Macro-F1 / accuracy."),
        label="tab:leakage", note=note).replace(
        r"\multicolumn{2}{c}{\textbf{cdst\_test}} \\",
        r"\multicolumn{2}{c}{\textbf{cdst\_test}} \\" "\n"
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" "\n"
        r" & macro-F1 & acc. & macro-F1 & acc. \\")


# ── Table: evidence template -> label ─────────────────────────────────────────
def table_templates(audit: dict) -> str:
    rows = []
    for tmpl, counts in audit["templates"].items():
        rows.append([rf"\texttt{{{esc(tmpl)}}}"] +
                    [f"{counts[l]:,}" if counts[l] else "0" for l in LABELS])
    return tabular(
        "lrrr",
        [r"\textbf{Substring of \texttt{evidence}}", r"\textsc{sup}",
         r"\textsc{con}", r"\textsc{nsup}"],
        rows,
        caption=("Each \\texttt{evidence} template maps to exactly one label, with "
                 "zero cross-contamination, across all splits combined. A six-rule "
                 "substring matcher therefore reproduces the annotation."),
        label="tab:templates",
        note=("\\textsc{sup} = SUPPORTED, \\textsc{con} = CONTRADICTED, "
              "\\textsc{nsup} = NOT\\_SUPPORTED. The zeros are the point: no "
              "template is ever ambiguous about the label."))


# ── Table: dataset composition ────────────────────────────────────────────────
def table_dataset(dfs: dict[str, pd.DataFrame]) -> str:
    rows = []
    for sp in SPLITS:
        df = dfs[sp]
        vc = df[C.COL_CLAIM_LABEL].value_counts()
        rows.append([rf"\texttt{{{esc(sp)}}}", f"{len(df):,}",
                     f"{vc.get('SUPPORTED', 0):,}", f"{vc.get('CONTRADICTED', 0):,}",
                     f"{vc.get('NOT_SUPPORTED', 0):,}",
                     f"{df[C.COL_DRUG_NAME].nunique():,}",
                     f"{int((df[C.COL_ENTITY_TYPE].str.upper() != 'REAL').sum()):,}"])
    return tabular(
        "lrrrrrr",
        [r"\textbf{Split}", r"\textbf{claims}", r"\textsc{sup}", r"\textsc{con}",
         r"\textsc{nsup}", r"\textbf{drugs}", r"\textbf{non-real ent.}"],
        rows,
        caption=("Composition of the leakage-controlled splits "
                 "(\\texttt{data/honest/}), after removing train--eval claim "
                 "overlap and mislabelled look-alike rows."),
        label="tab:dataset",
        note=("`non-real ent.' counts claims whose subject is a fictitious, "
              "misspelled, or look-alike-confused drug name. These occur only in "
              "\\texttt{train} and \\texttt{cdst\\_test}: \\texttt{test} measures "
              "attribute errors about genuine drugs, while \\texttt{cdst\\_test} is "
              "where entity-level fabrication is measured."))


# ── Table: main results ───────────────────────────────────────────────────────
def table_main(bench: dict) -> str:
    main, cfg = bench["main"], bench["config"]
    rows, rules = [], []
    for i, (key, disp) in enumerate(SYSTEM_ORDER):
        if key not in main:
            continue
        cells = [disp]
        for sp in EVALS:
            runs = main[key][sp]
            f1s = [m["macro_f1"] for m in runs]
            ci = runs[0].get("ci95")
            cell = f"{np.mean(f1s):.3f}"
            if ci:
                cell += rf"\,\tiny[{ci[0]:.3f},\,{ci[1]:.3f}]"
            if len(f1s) > 1 and np.std(f1s) >= 5e-4:
                cell += rf"\,$\pm${np.std(f1s):.3f}"
            cells.append(cell)
        rows.append(cells)
        if disp.startswith(r"\textbf"):
            rules.append(len(rows) - 1)
    note = (f"Macro-F1 with a 95\\% percentile bootstrap confidence interval over "
            f"{cfg['bootstrap']:,} resamples of the evaluation rows. Trained systems "
            f"are run with seeds {', '.join(map(str, cfg['seeds']))}; seed standard "
            f"deviation is shown only where non-zero (logistic regression with lbfgs "
            f"is deterministic given the split, so the bootstrap interval is the "
            f"meaningful error bar). The oracle row is not a competing system: it "
            f"reads the leaky \\texttt{{evidence}} field and marks the ceiling that "
            f"leakage manufactures.")
    return tabular(
        "lcc", [r"\textbf{System}", r"\textbf{test}", r"\textbf{cdst\_test}"],
        rows,
        caption=("Leakage-controlled benchmark. Every honest system sees only the "
                 "KB premise, the claim, and the question --- never "
                 "\\texttt{evidence}."),
        label="tab:main", note=note, rules_after=rules)


# ── Table: per-type slice ─────────────────────────────────────────────────────
def table_slices(bench: dict) -> str:
    sl = bench.get("slices", {})
    key = C.COL_HALLUCINATION_TYPE
    per = {sp: {g["group"]: g for g in sl.get(sp, {}).get(key, [])} for sp in EVALS}
    types = [t for t in TYPE_DESC if any(t in per[sp] for sp in EVALS)]
    rows = []
    for t in types:
        cells = [rf"\texttt{{{esc(t)}}}", esc(TYPE_DESC[t])]
        for sp in EVALS:
            g = per[sp].get(t)
            cells.append(f"{g['n']:,}" if g else "--")
            cells.append(f"{g['macro_f1']:.3f}" if g else "--")
        rows.append(cells)
    return tabular(
        "llrrrr",
        [r"\textbf{Type}", r"\textbf{Error introduced}",
         r"\multicolumn{2}{c}{\textbf{test}}",
         r"\multicolumn{2}{c}{\textbf{cdst\_test}}"],
        rows,
        caption=("PharmaGuard-X macro-F1 by hallucination type "
                 "(groups with $\\geq$10 claims)."),
        label="tab:slices",
        note=("Entity-level fabrication (H1, H2) is close to solved because the "
              "knowledge base answers it directly. The attribute errors that "
              "require reasoning over drug facts --- wrong mechanism (H5) above "
              "all --- are where the headroom is.")).replace(
        r"\multicolumn{2}{c}{\textbf{cdst\_test}} \\",
        r"\multicolumn{2}{c}{\textbf{cdst\_test}} \\" "\n"
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}" "\n"
        r" & & $n$ & F1 & $n$ & F1 \\")


# ── inline macros ─────────────────────────────────────────────────────────────
def macros(audit: dict, bench: dict, dfs: dict[str, pd.DataFrame], kb,
           build: dict) -> str:
    main = bench["main"]
    by = {(r["probe"], r["split"]): r for r in audit["shortcut"]}

    def f1(system, sp):
        return float(np.mean([m["macro_f1"] for m in main[system][sp]]))

    cov = audit["template_coverage"]
    gx_test, gx_cdst = f1("guardx-fusion (ours)", "test"), f1("guardx-fusion (ours)", "cdst_test")
    or_test = f1("[oracle] tfidf-evidence(LEAKY)", "test")
    or_cdst = f1("[oracle] tfidf-evidence(LEAKY)", "cdst_test")
    nli_cdst = f1("nli-zeroshot", "cdst_test")
    tf_cdst = f1("tfidf-claim", "cdst_test")
    amb = build.get("ambiguous", {})
    m = {
        # dataset
        "NClaims": f"{sum(len(dfs[s]) for s in SPLITS):,}",
        # Size of the ORIGINAL corpus, before de-leaking dropped any row. The
        # audit and the ambiguity count are both computed against this.
        "NRawClaims": f"{sum(build.get('input_rows', {}).values()):,}",
        "NTrain": f"{len(dfs['train']):,}",
        "NTest": f"{len(dfs['test']):,}",
        "NCdst": f"{len(dfs['cdst_test']):,}",
        "NVal": f"{len(dfs['validation']):,}",
        "NDrugs": f"{pd.concat([dfs[s][C.COL_DRUG_NAME] for s in SPLITS]).nunique():,}",
        # knowledge base
        "KBVocab": f"{len(kb):,}",
        "KBFacts": f"{kb.n_facts:,}",
        # leakage
        "LeakEvidenceTest": f"{by[('evidence-only 3c', 'TEST')]['macro_f1']:.4f}",
        "LeakEvidenceCdst": f"{by[('evidence-only 3c', 'CDST_TEST')]['macro_f1']:.4f}",
        "LeakClaimTest": f"{by[('claim-only 3c', 'TEST')]['macro_f1']:.4f}",
        "LeakClaimCdst": f"{by[('claim-only 3c', 'CDST_TEST')]['macro_f1']:.4f}",
        "LeakTemplatePct": f"{100 * cov['matched'] / cov['total']:.1f}",
        "LeakTemplateN": f"{cov['matched']:,}",
        # The audit runs on train+test+cdst_test of the ORIGINAL leaky corpus,
        # so its denominator differs from the honest-split total. Quoting the
        # wrong one would be a small but real misstatement.
        "LeakTemplateTotal": f"{cov['total']:,}",
        # headline
        "OursTest": f"{gx_test:.3f}",
        "OursCdst": f"{gx_cdst:.3f}",
        "OracleTest": f"{or_test:.3f}",
        "OracleCdst": f"{or_cdst:.3f}",
        "NliCdst": f"{nli_cdst:.3f}",
        "TfidfClaimCdst": f"{tf_cdst:.3f}",
        "GainOverNliCdst": f"{gx_cdst - nli_cdst:.3f}",
        "OracleGapCdst": f"{or_cdst - gx_cdst:.3f}",
        "OracleGapTest": f"{or_test - gx_test:.3f}",
        # dataset repairs (from 11_build_honest_dataset.py)
        "NAmbClaims": f"{amb.get('claim_strings', 0):,}",
        "NAmbRows": f"{amb.get('rows', 0):,}",
        "NAmbPct": f"{amb.get('pct', 0):.1f}",
        "NOverlapDropped": f"{build.get('train_eval_overlap_dropped', 0):,}",
        "NCollisionsDropped":
            f"{sum(build.get('collisions_dropped', {}).values()):,}",
    }
    # Per-split: decidable-only score, and the recall on hallucinated claims.
    # Macro-F1 alone hides the safety-relevant quantity: how many CONTRADICTED
    # claims the system lets through. Both are quoted in the paper.

    # The fine-tuned transformer exists only once the GPU notebook has been run
    # and its predictions dropped into results/extern_preds/. Defining the
    # macros conditionally means an un-run notebook is a LaTeX "undefined
    # control sequence" at the citation site, not a silent zero in the table.
    if "deberta-honest" in main:
        db_test = f1("deberta-honest", "test")
        db_cdst = f1("deberta-honest", "cdst_test")
        m["DebertaTest"] = f"{db_test:.3f}"
        m["DebertaCdst"] = f"{db_cdst:.3f}"
        m["DebertaSeeds"] = f"{len(main['deberta-honest']['cdst_test'])}"
        m["OursOverDebertaCdst"] = f"{gx_cdst - db_cdst:+.3f}"
        m["OursOverDebertaTest"] = f"{gx_test - db_test:+.3f}"

    for sp in EVALS:
        tag = "Test" if sp == "test" else "Cdst"
        s = bench.get("slices", {}).get(sp, {})
        if s.get("ece_10bin") is not None:
            m["Ece" + tag] = f"{s['ece_10bin']:.3f}"
        if s.get("decidable_only"):
            m["Decidable" + tag] = f"{s['decidable_only']['macro_f1']:.3f}"
            m["NDecidable" + tag] = f"{s['decidable_only']['n']:,}"
            m["NAmb" + tag] = f"{s.get('n_ambiguous', 0):,}"
        con = s.get("per_class", {}).get("CONTRADICTED")
        if con:
            m["HallucRecall" + tag] = f"{con['recall']:.3f}"
            m["HallucPrec" + tag] = f"{con['precision']:.3f}"
    lines = ["% AUTO-GENERATED by 12_make_paper_assets.py — do not edit by hand.",
             "% Every number the prose quotes is defined here, from the result files.",
             ""]
    lines += [rf"\newcommand{{\{k}}}{{{v}\xspace}}" for k, v in m.items()]
    return "\n".join(lines)


def main():
    print("Generating paper assets…")
    audit = load_json(C.RESULTS_DIR / "08_leakage_audit.json",
                      "run 08_leakage_audit.py first")
    bench = load_json(C.RESULTS_DIR / "09_benchmark_results.json",
                      "run 09_run_benchmark.py first")
    if "main" not in bench:
        sys.exit("ERROR: 09_benchmark_results.json is from an older run "
                 "(no 'main' key) — re-run 09_run_benchmark.py")
    dfs = {}
    for sp in SPLITS:
        p = HONEST / f"{sp}.csv"
        if not p.exists():
            sys.exit(f"ERROR: {p} missing — run 11_build_honest_dataset.py first")
        dfs[sp] = pd.read_csv(p, dtype=str).fillna("")

    from kb.drug_kb import DrugKB
    kb = DrugKB.load()
    build = load_json(C.RESULTS_DIR / "11_honest_build_stats.json",
                      "re-run 11_build_honest_dataset.py")

    write(TABLES / "tab_leakage.tex", table_leakage(audit))
    write(TABLES / "tab_templates.tex", table_templates(audit))
    write(TABLES / "tab_dataset.tex", table_dataset(dfs))
    write(TABLES / "tab_main.tex", table_main(bench))
    write(TABLES / "tab_slices.tex", table_slices(bench))
    write(PAPER / "generated_macros.tex", macros(audit, bench, dfs, kb, build))
    print("\nOK: paper assets regenerated from results/ — no number is hand-typed.")
    print("Figures live in 13_make_figures.py — run that too.")


if __name__ == "__main__":
    main()
