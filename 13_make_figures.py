#!/usr/bin/env python3
r"""
Script 13 — Every figure in the paper, generated from the result artifacts
=========================================================================
Companion to ``12_make_paper_assets.py`` (which owns the tables and the inline
number macros). This script owns ``paper/figures/`` and nothing else writes
there, so a figure cannot disagree with the table beside it.

Inputs
------
    results/08_leakage_audit.json      -> fig_leakage
    results/09_benchmark_results.json  -> fig_main, fig_types, fig_slices
    results/09_calibration.npz         -> fig_confusion, fig_safety, fig_reliability

Outputs (PDF for LaTeX, PNG at 200 dpi for quick eyeballing)
------------------------------------------------------------
    fig_leakage      the audit: macro-F1 by which text field is the input
    fig_main         leakage-controlled benchmark, all systems, bootstrap CIs
    fig_types        macro-F1 by hallucination type — what is solved, what is not
    fig_slices       seen/unseen drug, difficulty, entity type
    fig_confusion    row-normalised confusion matrices for the fusion model
    fig_safety       precision/recall on hallucinated claims as the flag moves
    fig_reliability  calibration of the fusion model's confidence

Design notes
------------
Colour does one job per figure. Where a figure compares systems on a single
measure it uses ONE hue with the system of interest emphasised and the rest
recessive, rather than a different hue per bar — bar length already encodes the
value, so spending hue on it too would buy nothing and cost legibility. Where a
figure genuinely carries two series (the two evaluation splits) they take
categorical slots 1 and 2, which have clear colour-vision-deficiency separation
(worst-pair OKLab dE 24.7 protan) and are additionally separated by texture, so
the figures survive greyscale printing.

Two things that are easy to get wrong and are handled deliberately here:

* **A slice absent from a split is drawn as an absence, never as zero.**
  ``cdst_test`` has no H7 rows and ``test`` has no LASA rows; a 0.000 bar would
  read as "the model fails here" instead of "there is nothing here to measure".
* **Figures are saved at exactly the width they are used at**, via constrained
  layout rather than a tight bounding box. A tight box silently returns a
  wider-than-the-column image, LaTeX scales it down to fit, and every label
  ends up smaller than the size chosen for it.

Usage:
    python 13_make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import config as C

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# A hairline surface outline, so an annotation stays readable where it has to sit
# on top of a curve or a gridline.
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]

PAPER = C.PROJECT_ROOT / "paper"
FIGS = PAPER / "figures"

# ── geometry ──────────────────────────────────────────────────────────────────
# main.tex is \documentclass[10pt,twocolumn]{article} with margin=0.85in: text
# width 6.8in, so a column is ~3.27in. Sizing a figure to its final width means
# \includegraphics[width=\linewidth] scales it by 1.0 and the 7pt tick labels
# stay 7pt.
COL_W = 3.27
FULL_W = 6.80

# ── palette ───────────────────────────────────────────────────────────────────
BLUE = "#2a78d6"        # categorical slot 1: `test`, and "ours"
ORANGE = "#eb6834"      # categorical slot 2: `cdst_test`
RECESSIVE = "#a9a8a2"   # de-emphasised bars (baselines)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
EMPTY = "#f2f1ec"       # a cell with no data, distinct from a cell whose value is 0
# Single-hue sequential ramp, light -> dark, for the confusion matrices.
SEQ = ["#e8f1fd", "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
       "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95",
       "#104281", "#0d366b"]

SPLIT_STYLE = {
    # colour + a 45-degree texture on the second series, so the two stay
    # distinguishable when the paper is printed in greyscale or read with a
    # colour deficiency.
    "test": dict(color=BLUE, hatch="", label="test"),
    "cdst_test": dict(color=ORANGE, hatch="//", label="cdst_test"),
}
EVALS = ["test", "cdst_test"]
LABELS = ["SUPPORTED", "CONTRADICTED", "NOT_SUPPORTED"]
SHORT_LABEL = {"SUPPORTED": "SUP", "CONTRADICTED": "CON", "NOT_SUPPORTED": "NSUP"}
ABSENT = "not in this split"

SYSTEM_LABEL = [
    ("majority", "Majority class"),
    ("tfidf-claim", "TF-IDF (claim only)"),
    ("tfidf-premise+claim", "TF-IDF (KB premise + claim)"),
    ("nli-zeroshot", "Zero-shot NLI"),
    ("deberta-honest", "Fine-tuned DeBERTa-v3"),
    ("guardx-fusion (ours)", "PharmaGuard-X (ours)"),
    ("[oracle] tfidf-evidence(LEAKY)", "TF-IDF on leaky $\\it{evidence}$"),
]
ORACLE = "[oracle] tfidf-evidence(LEAKY)"
OURS = "guardx-fusion (ours)"

TYPE_LABEL = {
    "S1_FACTUAL": "S1  faithful",
    "H1_FICTITIOUS_DRUG": "H1  drug not real",
    "H2_NEAR_REAL_DRUG": "H2  misspelled drug",
    "H3_LASA_CONFUSABLE": "H3  look-alike name",
    "H4_WRONG_CLASS": "H4  wrong class",
    "H5_WRONG_MECHANISM": "H5  wrong mechanism",
    "H6_WRONG_INDICATION": "H6  wrong indication",
    "H7_MIXED": "H7  several errors",
    "U1_UNSUPPORTED": "U1  not in the KB",
}


# ── style ─────────────────────────────────────────────────────────────────────
def set_style() -> None:
    plt.rcParams.update({
        # Prefer a real Helvetica/Arial when the machine has one; DejaVu Sans is
        # matplotlib's guaranteed fallback so this never errors on a fresh box.
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK2,
        "ytick.labelcolor": INK2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        # Solid hairline gridlines, one shade off the surface. Never dashed:
        # dashing reads as "threshold", which is what reference lines use.
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "hatch.linewidth": 0.55,
        "pdf.fonttype": 42,   # embed TrueType, not Type-3: arXiv rejects Type-3
        "ps.fonttype": 42,
    })


def despine(ax, keep=("left", "bottom")) -> None:
    for side, sp in ax.spines.items():
        sp.set_visible(side in keep)


def value_axis(ax, xmax: float = 1.16, ticks=(0, 0.25, 0.5, 0.75, 1.0)) -> None:
    ax.set_xlim(0, xmax)
    ax.set_xticks(list(ticks))
    ax.set_xlabel("macro-F1")
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)


def mono(s: str) -> str:
    """A split name set in monospace, underscore escaped for mathtext."""
    return "$\\tt{" + s.replace("_", chr(92) + "_") + "}$"


def save(fig, name: str) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        # No bbox_inches="tight": the saved width must equal the width the
        # figure was designed for, or LaTeX rescales the type.
        fig.savefig(FIGS / f"{name}.{ext}", dpi=200)
    w, h = fig.get_size_inches()
    plt.close(fig)
    print(f"  wrote paper/figures/{name}.pdf (+.png)  {w:.2f} x {h:.2f} in")


def load_json(path: Path, what: str) -> dict:
    if not path.exists():
        sys.exit(f"ERROR: {path} missing — {what}")
    return json.loads(path.read_text(encoding="utf-8"))


def bar_label(ax, x: float, y: float, text: str, strong: bool = False) -> None:
    ax.text(x, y, text, va="center", ha="left", fontsize=6.4,
            color=INK if strong else INK2,
            fontweight="bold" if strong else "normal", zorder=5)


def absent_note(ax, y: float, size: float = 6.0) -> None:
    ax.text(0.014, y, ABSENT, va="center", ha="left", fontsize=size,
            color=MUTED, style="italic", zorder=5)


def grouped_barh(ax, categories: list[str], series: dict[str, list],
                 bar_h: float = 0.34, gap: float = 0.06) -> None:
    """Two-series horizontal bars, first series on top, direct value labels.

    A ``None`` value means the group does not exist in that split. It gets no
    bar and an explicit note, because a zero-length bar in a chart of scores
    reads as a score of zero.
    """
    y = np.arange(len(categories))
    offs = [-(bar_h + gap) / 2, +(bar_h + gap) / 2]
    for k, off in zip(series, offs):
        st = SPLIT_STYLE[k]
        vals = series[k]
        ax.barh(y + off, [v if v is not None else 0.0 for v in vals],
                height=bar_h, color=st["color"], hatch=st["hatch"],
                edgecolor="white", linewidth=0.0, label=st["label"], zorder=3)
        for yi, v in zip(y + off, vals):
            if v is None:
                absent_note(ax, yi, size=5.8)
            else:
                bar_label(ax, v + 0.014, yi, f"{v:.3f}")
    ax.set_yticks(y)
    ax.set_yticklabels(categories)
    ax.set_ylim(len(categories) - 0.5, -0.5)   # first category at the top


def split_legend(fig) -> None:
    """One legend for the whole figure, below it, outside the plotting area."""
    fig.legend(handles=[Patch(facecolor=SPLIT_STYLE[s]["color"],
                              hatch=SPLIT_STYLE[s]["hatch"],
                              edgecolor="white",
                              label=SPLIT_STYLE[s]["label"]) for s in EVALS],
               loc="outside lower center", ncols=2, handlelength=1.3,
               handleheight=0.9, columnspacing=1.6)


# ── Figure: the leakage audit ─────────────────────────────────────────────────
def fig_leakage(audit: dict) -> None:
    """Macro-F1 as a function of which text field the classifier is given.

    This is the paper's central claim, so it gets the simplest possible form:
    identical model, identical splits, one variable.
    """
    by = {(r["probe"], r["split"]): r for r in audit["shortcut"]}
    rows = [("evidence-only 3c", "$\\it{evidence}$ only\n(claim never seen)"),
            ("claim+evidence 3c", "claim $+$ $\\it{evidence}$\n(as shipped)"),
            ("claim-only 3c", "$\\it{atomic\\_claim}$ only")]
    cats = [lbl for _, lbl in rows]
    series = {sp: [by[(p, sp.upper())]["macro_f1"] for p, _ in rows]
              for sp in EVALS}

    fig, ax = plt.subplots(figsize=(COL_W, 2.20), layout="constrained")
    grouped_barh(ax, cats, series)
    value_axis(ax, xmax=1.14)
    d_test = series["test"][0] - series["test"][2]
    d_cdst = series["cdst_test"][0] - series["cdst_test"][2]
    # The finding as a subtitle: the reader should not have to do the subtraction.
    ax.set_title(f"reading the label-derived field is worth\n"
                 f"$+${d_test:.3f} macro-F1 on test, $+${d_cdst:.3f} on cdst_test",
                 fontsize=7, color=INK2, loc="left", pad=5)
    split_legend(fig)
    save(fig, "fig_leakage")


# ── Figure: the main benchmark ────────────────────────────────────────────────
def fig_main(bench: dict) -> None:
    """All systems on the honest splits, with bootstrap CIs.

    One measure across systems, so one hue with emphasis rather than a hue per
    bar. The oracle is textured and unfilled because it is not a competing
    system — it marks the ceiling that leakage manufactures.
    """
    main = bench["main"]
    present = [(k, lbl) for k, lbl in SYSTEM_LABEL if k in main]
    n = len(present)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 0.30 * n + 1.05),
                             sharey=True, layout="constrained")

    for ax, sp in zip(axes, EVALS):
        y = np.arange(n)
        for i, (k, _) in enumerate(present):
            runs = main[k][sp]
            mu = float(np.mean([m["macro_f1"] for m in runs]))
            ci = runs[0].get("ci95") or [mu, mu]
            lo, hi = max(0.0, mu - ci[0]), max(0.0, ci[1] - mu)
            is_ours, is_oracle = k == OURS, k == ORACLE
            ax.barh(y[i], mu, height=0.6,
                    color=BLUE if is_ours else ("white" if is_oracle else RECESSIVE),
                    hatch="//" if is_oracle else "",
                    edgecolor=MUTED if is_oracle else "white",
                    linewidth=0.6 if is_oracle else 0.0, zorder=3)
            ax.errorbar(mu, y[i], xerr=[[lo], [hi]], fmt="none", ecolor=INK2,
                        elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=4)
            bar_label(ax, mu + hi + 0.022, y[i], f"{mu:.3f}", strong=is_ours)
        ax.set_yticks(y)
        ax.set_yticklabels([lbl for _, lbl in present])
        ax.set_ylim(n - 0.5, -0.5)
        value_axis(ax)
        ax.set_title(mono(sp), color=INK)

    # Emphasis is carried by fill, so it needs naming somewhere that is not
    # colour alone.
    fig.legend(handles=[
        Patch(facecolor=BLUE, label="ours"),
        Patch(facecolor=RECESSIVE, label="baseline"),
        Patch(facecolor="white", edgecolor=MUTED, hatch="//",
              label="leakage ceiling (not a competing system)")],
        loc="outside lower center", ncols=3, handlelength=1.3, handleheight=0.9,
        columnspacing=1.6)
    save(fig, "fig_main")


# ── Figure: per hallucination type ────────────────────────────────────────────
def fig_types(bench: dict) -> None:
    """Where the detector works and where it does not, per taxonomy class.

    Small multiples rather than paired bars: the two splits do not contain the
    same types, so side-by-side bars would spend half the figure on gaps. One
    panel per split also frees enough width to print the row count beside each
    score, which is what stops 0.635 over 73 rows reading as a solid result.
    """
    key = C.COL_HALLUCINATION_TYPE
    per = {sp: {g["group"]: g for g in bench["slices"][sp][key]} for sp in EVALS}
    types = [t for t in TYPE_LABEL if any(t in per[sp] for sp in EVALS)]
    # Rank by the worst score the type gets on any split that contains it: the
    # point of the figure is the headroom, not the wins.
    types.sort(key=lambda t: min(per[sp][t]["macro_f1"] for sp in EVALS
                                 if t in per[sp]))

    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 0.29 * len(types) + 1.00),
                             sharey=True, layout="constrained")
    for ax, sp in zip(axes, EVALS):
        y = np.arange(len(types))
        for i, t in enumerate(types):
            g = per[sp].get(t)
            if g is None:
                absent_note(ax, y[i])
                continue
            # No texture here: each panel holds a single series, so a hatch
            # would be decoration rather than a second channel for telling two
            # series apart.
            ax.barh(y[i], g["macro_f1"], height=0.6,
                    color=SPLIT_STYLE[sp]["color"], zorder=3)
            bar_label(ax, g["macro_f1"] + 0.022, y[i],
                      f"{g['macro_f1']:.3f}   $n$={g['n']:,}")
        ax.set_yticks(y)
        ax.set_yticklabels([TYPE_LABEL[t] for t in types])
        ax.set_ylim(len(types) - 0.5, -0.5)
        value_axis(ax, xmax=1.44)
        ax.set_title(mono(sp), color=INK)
    save(fig, "fig_types")


# ── Figure: generalisation slices ─────────────────────────────────────────────
def fig_slices(bench: dict) -> None:
    """Seen vs unseen drugs, difficulty tier, entity type.

    Three panels because the three groupings answer different questions; a
    single axis mixing them would invite a comparison that means nothing.

    Each panel gets an explicit row order. Sorting by score would have put
    ``medium`` third in the difficulty panel — it has the highest score on one
    split and the lowest on the other — and would have shuffled easy/medium/hard
    out of the order the annotation guideline defines them in.
    """
    PANELS = [
        ("drug_seen_in_train", "drug seen in training",
         ["True", "False"], {"True": "seen", "False": "unseen"}),
        ("difficulty", "annotated difficulty",
         ["easy", "medium", "hard", "adversarial"], None),
        (C.COL_ENTITY_TYPE, "entity type",
         ["LASA_CONFUSABLE", "REAL", "NEAR_REAL", "FICTITIOUS"], None),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.15), layout="constrained")
    for ax, (key, title, order, remap) in zip(axes, PANELS):
        per = {sp: {g["group"]: g for g in bench["slices"][sp].get(key, [])}
               for sp in EVALS}
        found = {g for sp in EVALS for g in per[sp]}
        # Anything the results file has that the order above does not name is
        # appended rather than silently dropped.
        groups = [g for g in order if g in found] + sorted(found - set(order))
        cats = [(remap or {}).get(g, g.lower().replace("_", " ")) for g in groups]
        series = {sp: [per[sp][g]["macro_f1"] if g in per[sp] else None
                       for g in groups] for sp in EVALS}
        grouped_barh(ax, cats, series, bar_h=0.34)
        value_axis(ax, xmax=1.22, ticks=(0, 0.5, 1.0))
        ax.set_title(title, color=INK)
    split_legend(fig)
    save(fig, "fig_slices")


# ── Figure: confusion matrices ────────────────────────────────────────────────
def fig_confusion(npz) -> None:
    """Row-normalised confusion for the fusion model.

    A ground-truth class with no rows in a split is drawn as an empty row rather
    than a row of zeros: ``cdst_test`` contains no NOT_SUPPORTED items, and an
    all-zero row would read as total failure on that class.
    """
    classes = [str(c) for c in npz["classes"]]
    order = [c for c in LABELS if c in classes]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ)
    cmap = cmap.with_extremes(bad=EMPTY)
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.80, 2.40),
                             layout="constrained")
    for ax, sp in zip(axes, EVALS):
        probs = npz[f"probs_{sp}"]
        y = np.array([str(v) for v in npz[f"ytrue_{sp}"]])
        pred = np.array([classes[i] for i in probs.argmax(axis=1)])
        M = np.array([[int(((y == t) & (pred == p)).sum()) for p in order]
                      for t in order], dtype=float)
        totals = M.sum(axis=1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            Rn = np.ma.masked_invalid(M / np.where(totals == 0, np.nan, totals))
        ax.imshow(Rn, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i in range(len(order)):
            if totals[i, 0] == 0:
                ax.text((len(order) - 1) / 2, i, ABSENT, ha="center",
                        va="center", fontsize=6.2, color=MUTED, style="italic")
                continue
            for j in range(len(order)):
                # Flip the ink to the light end of the ramp only where the fill
                # is dark enough that dark ink would fail contrast.
                dark = Rn[i, j] > 0.55
                ax.text(j, i - 0.11, f"{Rn[i, j] * 100:.1f}%", ha="center",
                        va="center", fontsize=7, color="white" if dark else INK)
                ax.text(j, i + 0.20, f"{int(M[i, j]):,}", ha="center",
                        va="center", fontsize=6,
                        color="#dce9fb" if dark else INK2)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([SHORT_LABEL[c] for c in order])
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([SHORT_LABEL[c] for c in order])
        ax.set_xlabel("predicted")
        ax.set_ylabel("ground truth")
        ax.set_title(mono(sp), color=INK)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        # A hairline surface gap between cells, instead of a stroke per cell.
        # The limits are nudged out by half a linewidth so the separators at the
        # outer edges are not clipped in half, which would leave a sliver of
        # cell fill showing along the border.
        ax.set_xlim(-0.53, len(order) - 0.47)
        ax.set_ylim(len(order) - 0.47, -0.53)
        ax.set_xticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.6)
        ax.tick_params(which="minor", length=0)
    save(fig, "fig_confusion")


# ── Figure: the safety operating curve ────────────────────────────────────────
def fig_safety(npz, bench: dict) -> None:
    """Precision and recall on hallucinated claims as the flag threshold moves.

    Macro-F1 hides the quantity a deployed filter is judged on: how many
    hallucinated claims it lets through. The curve sweeps a threshold on
    P(CONTRADICTED); the ringed marker is the system as actually deployed, which
    takes the argmax over all three classes and therefore need not sit on the
    curve. Both are drawn so the distinction is visible rather than implied.
    """
    from sklearn.metrics import precision_recall_curve

    classes = [str(c) for c in npz["classes"]]
    ci = classes.index("CONTRADICTED")
    fig, ax = plt.subplots(figsize=(COL_W, 2.50), layout="constrained")
    for sp in EVALS:
        probs, st = npz[f"probs_{sp}"], SPLIT_STYLE[sp]
        y = np.array([str(v) for v in npz[f"ytrue_{sp}"]])
        yb = (y == "CONTRADICTED").astype(int)
        prec, rec, _ = precision_recall_curve(yb, probs[:, ci])
        ax.plot(rec, prec, lw=1.8, color=st["color"], label=st["label"],
                solid_capstyle="round", zorder=3)

        pred = np.array([classes[i] for i in probs.argmax(axis=1)])
        flag = pred == "CONTRADICTED"
        p = float((yb[flag] == 1).mean()) if flag.sum() else 0.0
        r = float(flag[yb == 1].mean())
        # Cross-check against the report the tables are built from: if these
        # disagree, one of the two is computed over the wrong rows.
        rep = bench["slices"][sp]["per_class"]["CONTRADICTED"]
        if abs(r - rep["recall"]) > 5e-3 or abs(p - rep["precision"]) > 5e-3:
            print(f"  WARNING: {sp} operating point ({p:.3f},{r:.3f}) disagrees "
                  f"with 09_benchmark_results.json "
                  f"({rep['precision']:.3f},{rep['recall']:.3f})")
        # A surface ring so the marker stays legible where it crosses a curve.
        ax.plot([r], [p], "o", ms=6.5, color=st["color"], mec="white", mew=1.6,
                zorder=5)
        # cdst_test's curve runs flat along P=1, so its label has to sit below
        # the point rather than beside it.
        dy = -13 if sp == "cdst_test" else -2
        ax.annotate(f"argmax: R$=${r:.3f}, P$=${p:.3f}", (r, p),
                    textcoords="offset points", xytext=(-10, dy),
                    ha="right", va="center", fontsize=6.2, color=st["color"],
                    path_effects=HALO, zorder=6)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("recall on hallucinated claims")
    ax.set_ylabel("precision on flagged claims")
    ax.grid(True, zorder=0)
    ax.set_axisbelow(True)
    despine(ax)
    ax.legend(loc="lower left", handlelength=1.4, labelspacing=0.3)
    save(fig, "fig_safety")


# ── Figure: reliability ───────────────────────────────────────────────────────
def fig_reliability(npz, bench: dict) -> None:
    """Observed accuracy against predicted confidence, 10 equal-width bins.

    Point area is proportional to how many claims fall in the bin, so a bin
    resting on five examples cannot be mistaken for one resting on nine hundred.
    That goes in the mark rather than on a second axis, and the thinnest bin is
    labelled outright.
    """
    classes = [str(c) for c in npz["classes"]]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W * 0.74, 2.35), sharey=True,
                             layout="constrained")
    for ax, sp in zip(axes, EVALS):
        probs = npz[f"probs_{sp}"]
        y = np.array([str(v) for v in npz[f"ytrue_{sp}"]])
        conf = probs.max(axis=1)
        pred = np.array([classes[i] for i in probs.argmax(axis=1)])
        correct = (pred == y).astype(float)
        edges = np.linspace(0, 1, 11)
        xs, ys, ws = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf > lo) & (conf <= hi)
            if m.sum() == 0:
                continue
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
            ws.append(int(m.sum()))
        xs, ys, ws = np.array(xs), np.array(ys), np.array(ws)
        st = SPLIT_STYLE[sp]
        ax.plot([0, 1], [0, 1], ls=(0, (3, 2)), lw=0.8, color=AXIS,
                label="perfect calibration", zorder=2)
        ax.plot(xs, ys, "-", lw=1.2, color=st["color"], zorder=3)
        # sqrt so that area, not radius, tracks the count.
        area = 14 + 74 * np.sqrt(ws / ws.max())
        ax.scatter(xs, ys, s=area, color=st["color"], edgecolor="white",
                   linewidth=1.1, zorder=4,
                   label="observed (area $\\propto n$)")
        i = int(ws.argmin())
        ax.annotate(f"$n$={ws[i]:,}", (xs[i], ys[i]), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=6.2, color=MUTED,
                    path_effects=HALO)
        ece = bench["slices"][sp].get("ece_10bin")
        ax.set_title(mono(sp)
                     + (f"    ECE $=$ {ece:.3f}" if ece is not None else ""),
                     color=INK)
        ax.set_xlabel("mean predicted confidence")
        # Headroom for the largest marker, which sits near (1, 1) and would
        # otherwise be sliced by the axes edge.
        ax.set_xlim(0, 1.08)
        ax.set_ylim(0, 1.08)
        ax.grid(True, zorder=0)
        ax.set_axisbelow(True)
        despine(ax)
    axes[0].set_ylabel("observed accuracy")
    axes[0].legend(loc="upper left", handlelength=1.4, labelspacing=0.35,
                   borderpad=0.2)
    save(fig, "fig_reliability")


def main() -> None:
    set_style()
    audit = load_json(C.RESULTS_DIR / "08_leakage_audit.json",
                      "run 08_leakage_audit.py first")
    bench = load_json(C.RESULTS_DIR / "09_benchmark_results.json",
                      "run 09_run_benchmark.py first")
    npz_path = C.RESULTS_DIR / "09_calibration.npz"
    print("Generating paper figures…")
    fig_leakage(audit)
    fig_main(bench)
    fig_types(bench)
    fig_slices(bench)
    if npz_path.exists():
        npz = np.load(npz_path, allow_pickle=True)
        fig_confusion(npz)
        fig_safety(npz, bench)
        fig_reliability(npz, bench)
    else:
        print(f"  ({npz_path.name} missing — skipping the three figures that "
              f"need per-claim probabilities; re-run 09_run_benchmark.py "
              f"without --skip-nli)")
    print("\nOK: paper/figures/ regenerated from results/ — no number is "
          "hand-drawn.")


if __name__ == "__main__":
    main()
