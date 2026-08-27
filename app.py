"""
PharmaGuard-X  —  Medical Hallucination Detector
=================================================
Streamlit UI for the LASA-aware hallucination-detection pipeline.
Run:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pipeline import run_pipeline, PipelineResult, DrugEntity, ClaimVerdict
from config import (
    RAW_CSV,
    COL_QUESTION,
    COL_GENERATED_ANSWER,
    COL_HALLUCINATION_TYPE,
    COL_IS_LASA,
    COL_DRUG_NAME,
    COL_EXAMPLE_ID,
)


# ═══════════════════════════════════════════════════════════════════════════
# Page configuration
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="PharmaGuard-X",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════
# CSS — clinical, low-clutter style
# ═══════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<style>
/* ── Import clean sans-serif ─────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root variables ──────────────────────────────────────────────────── */
:root {
    --pg-blue:        #1b6b8a;
    --pg-blue-light:  #e8f4f8;
    --pg-blue-muted:  #2a8fb5;
    --pg-teal:        #0d9488;
    --pg-teal-bg:     #f0fdfa;
    --pg-amber:       #d97706;
    --pg-amber-bg:    #fffbeb;
    --pg-amber-border:#fbbf24;
    --pg-red:         #dc2626;
    --pg-red-bg:      #fef2f2;
    --pg-red-border:  #f87171;
    --pg-green:       #16a34a;
    --pg-green-bg:    #f0fdf4;
    --pg-green-border:#4ade80;
    --pg-gray-50:     #f9fafb;
    --pg-gray-100:    #f3f4f6;
    --pg-gray-200:    #e5e7eb;
    --pg-gray-300:    #d1d5db;
    --pg-gray-500:    #6b7280;
    --pg-gray-700:    #374151;
    --pg-gray-900:    #111827;
    --pg-radius:      8px;
    --pg-shadow:      0 1px 3px rgba(0,0,0,.08), 0 1px 2px rgba(0,0,0,.06);
    --pg-shadow-md:   0 4px 6px rgba(0,0,0,.07), 0 2px 4px rgba(0,0,0,.05);
}

/* ── Typography ──────────────────────────────────────────────────────── */
html, body, [class*="st-"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
code, .mono, .drug-name {
    font-family: 'JetBrains Mono', 'Consolas', monospace !important;
}

/* ── Sidebar ─────────────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f3d4f 0%, #16576e 100%);
}
section[data-testid="stSidebar"] * {
    color: #e2eef2 !important;
}
section[data-testid="stSidebar"] .stRadio label,
section[data-testid="stSidebar"] .stSelectbox label {
    color: #b0d0dc !important;
    font-size: 0.82rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-weight: 600;
}
section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label span {
    color: #e2eef2 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,.12) !important;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton > button {
    background: linear-gradient(135deg, var(--pg-blue) 0%, var(--pg-blue-muted) 100%);
    color: #fff !important;
    border: none;
    border-radius: var(--pg-radius);
    padding: 0.55rem 2rem;
    font-weight: 600;
    font-size: 0.92rem;
    letter-spacing: 0.3px;
    transition: all 0.2s ease;
    box-shadow: var(--pg-shadow);
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: var(--pg-shadow-md);
    filter: brightness(1.08);
}
.stButton > button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
    transform: none;
    box-shadow: none;
}

/* ── Cards ───────────────────────────────────────────────────────────── */
.pg-card {
    background: #fff;
    border: 1px solid var(--pg-gray-200);
    border-radius: var(--pg-radius);
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
    box-shadow: var(--pg-shadow);
    transition: box-shadow 0.15s ease;
}
.pg-card:hover {
    box-shadow: var(--pg-shadow-md);
}

/* Status-specific card borders */
.pg-card-green  { border-left: 4px solid var(--pg-green-border); background: var(--pg-green-bg); }
.pg-card-amber  { border-left: 4px solid var(--pg-amber-border); background: var(--pg-amber-bg); }
.pg-card-red    { border-left: 4px solid var(--pg-red-border);   background: var(--pg-red-bg); }

/* ── Verdict badges ──────────────────────────────────────────────────── */
.badge {
    display: inline-block;
    padding: 0.18rem 0.65rem;
    border-radius: 99px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.3px;
}
.badge-supported    { background: var(--pg-green-bg); color: var(--pg-green);  border: 1px solid var(--pg-green-border); }
.badge-hallucinated { background: var(--pg-red-bg);   color: var(--pg-red);    border: 1px solid var(--pg-red-border); }
.badge-uncertain    { background: var(--pg-amber-bg); color: var(--pg-amber);  border: 1px solid var(--pg-amber-border); }

/* ── Drug name highlight (inline) ────────────────────────────────────── */
.drug-hl {
    background: var(--pg-blue-light);
    border-bottom: 2px solid var(--pg-blue-muted);
    padding: 0.08rem 0.35rem;
    border-radius: 3px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.92em;
    font-weight: 500;
}
.drug-hl-amber {
    background: var(--pg-amber-bg);
    border-bottom: 2px solid var(--pg-amber);
}
.drug-hl-red {
    background: var(--pg-red-bg);
    border-bottom: 2px solid var(--pg-red);
}

/* ── LASA comparison table ───────────────────────────────────────────── */
.lasa-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    margin-top: 0.5rem;
}
.lasa-table th {
    text-align: left;
    padding: 0.35rem 0.6rem;
    background: var(--pg-gray-100);
    color: var(--pg-gray-700);
    font-weight: 600;
    border-bottom: 1px solid var(--pg-gray-300);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.4px;
}
.lasa-table td {
    padding: 0.35rem 0.6rem;
    border-bottom: 1px solid var(--pg-gray-200);
    color: var(--pg-gray-900);
}
.lasa-table .mono {
    font-size: 0.85em;
}

/* ── Stage score bars ────────────────────────────────────────────────── */
.score-bar-track {
    background: var(--pg-gray-200);
    border-radius: 4px;
    height: 8px;
    width: 100%;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.4s ease;
}

/* ── Section headers ─────────────────────────────────────────────────── */
.section-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin: 1.5rem 0 0.75rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid var(--pg-gray-200);
}
.section-header h3 {
    margin: 0;
    color: var(--pg-gray-900);
    font-weight: 700;
    font-size: 1.05rem;
}

/* ── Footer ──────────────────────────────────────────────────────────── */
.pg-footer {
    margin-top: 3rem;
    padding: 1rem 0;
    border-top: 1px solid var(--pg-gray-200);
    text-align: center;
    color: var(--pg-gray-500);
    font-size: 0.78rem;
    line-height: 1.6;
}

/* ── Pipeline diagram (sidebar) ──────────────────────────────────────── */
.pipeline-diagram {
    display: flex;
    flex-direction: column;
    gap: 0;
    padding: 0.5rem 0;
}
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 0.55rem;
    padding: 0.45rem 0.6rem;
    background: rgba(255,255,255,.07);
    border-radius: 6px;
    margin-bottom: 2px;
    font-size: 0.82rem;
    font-weight: 500;
}
.pipeline-step .step-num {
    background: rgba(255,255,255,.15);
    border-radius: 50%;
    width: 22px;
    height: 22px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.72rem;
    font-weight: 700;
    flex-shrink: 0;
}
.pipeline-arrow {
    text-align: center;
    color: rgba(255,255,255,.35);
    font-size: 0.7rem;
    line-height: 1;
}

/* ── Misc ────────────────────────────────────────────────────────────── */
.confidence-value {
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    font-size: 0.88rem;
}
.neutral-msg {
    background: var(--pg-gray-100);
    border: 1px solid var(--pg-gray-200);
    border-radius: var(--pg-radius);
    padding: 0.85rem 1rem;
    color: var(--pg-gray-500);
    font-size: 0.88rem;
    text-align: center;
}
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# Dataset loader (cached)
# ═══════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load PharmaConfuse-10k and return as a DataFrame."""
    try:
        return pd.read_csv(str(RAW_CSV))
    except FileNotFoundError:
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # ── Branding ──
    st.markdown(
        """
        <div style="padding:0.4rem 0 0.6rem 0;">
            <span style="font-size:1.55rem;font-weight:700;letter-spacing:-0.5px;">
                🛡️ PharmaGuard-X
            </span>
            <br/>
            <span style="font-size:0.78rem;color:#9ec5d4;line-height:1.45;">
                Detecting confusable drug-name hallucinations<br/>in LLM medical answers
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")

    # ── Input mode ──
    input_mode = st.radio(
        "INPUT MODE",
        ["Paste your own text", "Load example from PharmaConfuse-10k"],
        index=0,
        key="input_mode",
    )

    # ── Example selector ──
    example_question = ""
    example_answer = ""

    if input_mode == "Load example from PharmaConfuse-10k":
        df = load_dataset()
        if df.empty:
            st.warning("Dataset not found at expected path.")
        else:
            # Filter controls
            h_types = sorted(df[COL_HALLUCINATION_TYPE].dropna().unique().tolist())
            selected_htype = st.selectbox(
                "HALLUCINATION TYPE",
                ["All"] + h_types,
                key="htype_filter",
            )

            lasa_options = ["All", "LASA only", "Non-LASA only"]
            selected_lasa = st.selectbox(
                "LASA STATUS",
                lasa_options,
                key="lasa_filter",
            )

            # Apply filters
            filtered = df.copy()
            if selected_htype != "All":
                filtered = filtered[filtered[COL_HALLUCINATION_TYPE] == selected_htype]
            if selected_lasa == "LASA only":
                filtered = filtered[filtered[COL_IS_LASA] == True]  # noqa: E712
            elif selected_lasa == "Non-LASA only":
                filtered = filtered[filtered[COL_IS_LASA] != True]  # noqa: E712

            if filtered.empty:
                st.info("No examples match current filters.")
            else:
                # Group by question to show unique Q/A pairs
                grouped = (
                    filtered.groupby(COL_QUESTION)
                    .first()
                    .reset_index()
                )

                # Build display labels
                labels = []
                for _, row in grouped.head(50).iterrows():
                    drug = row.get(COL_DRUG_NAME, "")
                    q_short = str(row[COL_QUESTION])[:60]
                    labels.append(f"[{drug}] {q_short}…")

                selected_label = st.selectbox(
                    "SELECT EXAMPLE",
                    labels,
                    key="example_selector",
                )

                if selected_label:
                    idx = labels.index(selected_label)
                    chosen = grouped.iloc[idx]
                    example_question = str(chosen[COL_QUESTION])
                    example_answer = str(chosen[COL_GENERATED_ANSWER])

    st.markdown("---")

    # ── Pipeline diagram ──
    with st.expander("ℹ️ About this pipeline", expanded=False):
        st.markdown(
            """
<div class="pipeline-diagram">
    <div class="pipeline-step"><span class="step-num">1</span> Drug NER</div>
    <div class="pipeline-arrow">↓</div>
    <div class="pipeline-step"><span class="step-num">2</span> RxNorm + LASA Check</div>
    <div class="pipeline-arrow">↓</div>
    <div class="pipeline-step"><span class="step-num">3</span> NLI vs. Knowledge Base</div>
    <div class="pipeline-arrow">↓</div>
    <div class="pipeline-step"><span class="step-num">4</span> Calibrated Fusion</div>
</div>

<div style="font-size:0.75rem;color:#9ec5d4;margin-top:0.6rem;line-height:1.5;">
Drug names are extracted with character offsets, then
resolved against a <b>662-drug RxNorm knowledge base</b>
(orthographic + phonetic LASA scoring for look-alike
names). Each atomic claim is checked by NLI against
<i>label-independent</i> KB facts — never a precomputed
evidence field. Fusion combines the three signals into a
final <b>Supported / Hallucinated / Uncertain</b> verdict.
</div>
""",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Main area
# ═══════════════════════════════════════════════════════════════════════════

# ── Header ──
st.markdown(
    """
<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.25rem;">
    <span style="font-size:1.6rem;">🛡️</span>
    <span style="font-size:1.35rem;font-weight:700;color:#111827;letter-spacing:-0.3px;">
        PharmaGuard-X
    </span>
    <span style="font-size:0.82rem;color:#6b7280;margin-left:0.3rem;">
        Medical Hallucination Detector
    </span>
</div>
""",
    unsafe_allow_html=True,
)

# ══════════════════════════════════════════════════════════════════════════
# 1. INPUT PANEL
# ══════════════════════════════════════════════════════════════════════════
st.markdown(
    '<div class="section-header"><h3>📝 Input</h3></div>',
    unsafe_allow_html=True,
)

col_q, col_a = st.columns(2, gap="medium")

with col_q:
    question = st.text_area(
        "Drug-related question",
        value=example_question,
        height=120,
        placeholder="e.g. What is metformin used for?",
        key="question_input",
    )

with col_a:
    answer = st.text_area(
        "LLM-generated answer to verify",
        value=example_answer,
        height=120,
        placeholder="Paste the LLM answer here…",
        key="answer_input",
    )

# Analyze button — disabled when answer is empty
can_analyze = bool(answer and answer.strip())
analyze_clicked = st.button(
    "🔬  Analyze",
    disabled=not can_analyze,
    use_container_width=False,
    key="analyze_btn",
)


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _highlight_drugs_in_text(text: str, entities: list[DrugEntity]) -> str:
    """Return *text* with drug names wrapped in styled spans."""
    # Sort by start offset descending so insertions don't shift earlier offsets
    sorted_ents = sorted(entities, key=lambda e: e.start_char, reverse=True)
    for ent in sorted_ents:
        css_class = "drug-hl"
        if ent.rxnorm_status == "lasa_risk":
            css_class += " drug-hl-amber"
        elif ent.rxnorm_status == "not_found":
            css_class += " drug-hl-red"
        tag = f'<span class="{css_class}">{ent.name}</span>'
        text = text[: ent.start_char] + tag + text[ent.end_char :]
    return text


def _status_icon(status: str) -> str:
    if status == "verified":
        return "✅"
    elif status == "lasa_risk":
        return "🔶"
    else:
        return "⚠️"


def _status_label(status: str) -> str:
    if status == "verified":
        return "Verified real drug"
    elif status == "lasa_risk":
        return "LASA risk detected"
    else:
        return "Not found in RxNorm (possible fictitious)"


def _verdict_badge(verdict: str) -> str:
    v = verdict.lower()
    return f'<span class="badge badge-{v}">{verdict}</span>'


def _score_bar(value: float, color: str) -> str:
    pct = max(0, min(100, int(value * 100)))
    return (
        f'<div class="score-bar-track">'
        f'<div class="score-bar-fill" style="width:{pct}%;background:{color};"></div>'
        f"</div>"
    )


def _card_class(status: str) -> str:
    if status == "verified":
        return "pg-card pg-card-green"
    elif status == "lasa_risk":
        return "pg-card pg-card-amber"
    else:
        return "pg-card pg-card-red"


# ═══════════════════════════════════════════════════════════════════════════
# Run pipeline & render results
# ═══════════════════════════════════════════════════════════════════════════

if analyze_clicked and can_analyze:
    with st.spinner("Running detection pipeline…"):
        st.session_state["pg_result"] = run_pipeline(question, answer)
        st.session_state["pg_answer"] = answer

# Render from session_state so sidebar/filter reruns don't wipe the panel.
result: PipelineResult | None = st.session_state.get("pg_result")
if result is not None:
    answer = st.session_state.get("pg_answer", answer)
    # ══════════════════════════════════════════════════════════════════════
    # 2. ENTITY + LASA CHECK PANEL
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(
        '<div class="section-header"><h3>💊 Entity &amp; LASA Check</h3></div>',
        unsafe_allow_html=True,
    )

    if not result.entities:
        st.markdown(
            '<div class="neutral-msg">No drug names detected in this answer.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Highlighted answer text
        hl_text = _highlight_drugs_in_text(answer, result.entities)
        st.markdown(
            f'<div class="pg-card" style="line-height:1.7;font-size:0.92rem;">{hl_text}</div>',
            unsafe_allow_html=True,
        )

        # Entity cards
        for ent in result.entities:
            icon = _status_icon(ent.rxnorm_status)
            label = _status_label(ent.rxnorm_status)
            card_cls = _card_class(ent.rxnorm_status)

            # Build entire card as ONE string — no leading spaces (avoids
            # Streamlit's markdown parser treating ≥4 leading spaces as a
            # code block before unsafe_allow_html takes effect).
            card_html = (
                f'<div class="{card_cls}">'
                f'<div style="display:flex;align-items:baseline;gap:0.6rem;margin-bottom:0.35rem;">'
                f'<span style="font-size:1.05rem;">{icon}</span>'
                f'<span class="drug-name" style="font-size:0.95rem;font-weight:600;">{ent.name}</span>'
                f'<span style="font-size:0.78rem;color:#6b7280;">{label}</span>'
                f'</div>'
            )

            # RxCUI + class + indication row (when available)
            if ent.rxcui:
                card_html += (
                    '<div style="display:flex;gap:1.5rem;font-size:0.8rem;color:#374151;margin-left:1.8rem;">'
                    f'<span>RxCUI: <span class="mono" style="font-weight:600;">{ent.rxcui}</span></span>'
                    f'<span>Class: {ent.drug_class or "—"}</span>'
                    f'<span>Indication: {ent.indication or "—"}</span>'
                    '</div>'
                )

            # LASA comparison table
            if ent.rxnorm_status == "lasa_risk" and ent.lasa_confused_with:
                ortho_pct = int((ent.lasa_ortho_score or 0) * 100)
                phonetic_pct = int((ent.lasa_phonetic_score or 0) * 100)
                card_html += (
                    '<div style="margin-top:0.6rem;margin-left:1.8rem;">'
                    '<div style="font-size:0.75rem;font-weight:600;color:#d97706;'
                    'text-transform:uppercase;letter-spacing:0.4px;margin-bottom:0.3rem;">'
                    'Closest real drug confusion</div>'
                    '<table class="lasa-table">'
                    '<tr><th></th><th>Extracted name</th><th>Possible intended drug</th></tr>'
                    f'<tr><td style="font-weight:600;">Name</td>'
                    f'<td><span class="mono">{ent.name}</span></td>'
                    f'<td><span class="mono">{ent.lasa_confused_with}</span></td></tr>'
                    f'<tr><td style="font-weight:600;">RxCUI</td>'
                    f'<td><span class="mono">{ent.rxcui or "—"}</span></td>'
                    f'<td><span class="mono">{ent.lasa_confused_rxcui or "—"}</span></td></tr>'
                    f'<tr><td style="font-weight:600;">Drug class</td>'
                    f'<td>{ent.drug_class or "—"}</td>'
                    f'<td>{ent.lasa_confused_drug_class or "—"}</td></tr>'
                    f'<tr><td style="font-weight:600;">Indication</td>'
                    f'<td>{ent.indication or "—"}</td>'
                    f'<td>{ent.lasa_confused_indication or "—"}</td></tr>'
                    '</table>'
                    '<div style="display:flex;gap:1.2rem;margin-top:0.55rem;font-size:0.8rem;">'
                    f'<div><span style="color:#6b7280;">Orthographic:</span> '
                    f'<span class="confidence-value" style="color:#d97706;">{ortho_pct}%</span></div>'
                    f'<div><span style="color:#6b7280;">Phonetic:</span> '
                    f'<span class="confidence-value" style="color:#d97706;">{phonetic_pct}%</span></div>'
                    '</div>'
                    '</div>'
                )

            card_html += "</div>"
            st.markdown(card_html, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════
    # 3. CLAIM-LEVEL VERDICT PANEL
    # ══════════════════════════════════════════════════════════════════════
    st.markdown(
        '<div class="section-header"><h3>📋 Claim-Level Verdicts</h3></div>',
        unsafe_allow_html=True,
    )

    if not result.claims:
        st.markdown(
            '<div class="neutral-msg">No atomic claims could be extracted.</div>',
            unsafe_allow_html=True,
        )
    else:
        # Group claims by referenced drug for compactness
        # (claims referencing the same drug are rendered under one group)
        drug_claim_map: dict[str, list[ClaimVerdict]] = {}
        ungrouped: list[ClaimVerdict] = []

        for claim in result.claims:
            if claim.referenced_drugs:
                key = claim.referenced_drugs[0]  # primary drug
                drug_claim_map.setdefault(key, []).append(claim)
            else:
                ungrouped.append(claim)

        def _render_claim(claim: ClaimVerdict, idx: int) -> None:
            """Render a single claim verdict row as ONE self-contained HTML block."""
            badge = _verdict_badge(claim.verdict)
            conf_pct = int(claim.confidence * 100)

            if claim.verdict == "Supported":
                conf_color = "#16a34a"
            elif claim.verdict == "Hallucinated":
                conf_color = "#dc2626"
            else:
                conf_color = "#d97706"

            # ── Stage score bars (built as inline HTML) ──────────────
            scores = claim.stage_scores
            stage_data = [
                ("Lexical Triage",     scores.cnn_triage,       "#3b82f6"),
                ("NLI Entailment",     scores.nli_entailment,   "#8b5cf6"),
                ("RxNorm KB Check",    scores.rag_verification, "#0d9488"),
            ]

            rows_html = ""
            for stage_name, score, color in stage_data:
                score_pct = int(score * 100)
                rows_html += (
                    f'<span style="font-size:0.78rem;color:#374151;">{stage_name}</span>'
                    f'{_score_bar(score, color)}'
                    f'<span class="mono" style="font-size:0.75rem;color:#6b7280;text-align:right;">'
                    f'{score_pct}%</span>'
                )

            # ── Assemble complete card as ONE string ─────────────────
            full_html = (
                '<div class="pg-card">'
                '<div style="display:flex;align-items:baseline;justify-content:space-between;'
                'gap:0.8rem;margin-bottom:0.4rem;flex-wrap:wrap;">'
                '<div style="flex:1;min-width:200px;">'
                f'<span style="font-size:0.78rem;color:#6b7280;font-weight:600;">CLAIM {idx}</span>'
                f'<div style="font-size:0.9rem;color:#111827;margin-top:0.15rem;line-height:1.5;">'
                f'{claim.claim_text}</div>'
                '</div>'
                '<div style="display:flex;align-items:center;gap:0.8rem;flex-shrink:0;">'
                f'{badge}'
                f'<span class="confidence-value" style="color:{conf_color};">{conf_pct}%</span>'
                '</div></div>'
                f'<div style="font-size:0.82rem;color:#6b7280;margin-bottom:0.4rem;font-style:italic;">'
                f'{claim.rationale}</div>'
                '<div style="margin-top:0.4rem;padding-top:0.4rem;border-top:1px solid #e5e7eb;">'
                '<div style="font-size:0.72rem;font-weight:600;color:#6b7280;'
                'text-transform:uppercase;letter-spacing:0.4px;margin-bottom:0.4rem;">Stage Scores</div>'
                '<div style="display:grid;grid-template-columns:120px 1fr 40px;'
                'gap:0.25rem 0.6rem;align-items:center;">'
                f'{rows_html}'
                '</div></div>'
                '</div>'
            )

            st.markdown(full_html, unsafe_allow_html=True)

            # Evidence expander
            if claim.evidence_text:
                with st.expander(f"📄 Evidence — Claim {idx}", expanded=False):
                    st.markdown(
                        f'<div style="font-size:0.85rem;line-height:1.6;color:#374151;'
                        f'padding:0.3rem 0;">{claim.evidence_text}</div>'
                        f'<div style="font-size:0.75rem;color:#6b7280;margin-top:0.4rem;">'
                        f'Source: <span class="mono" style="font-weight:500;">'
                        f'{claim.evidence_source or "N/A"}</span></div>',
                        unsafe_allow_html=True,
                    )
            elif claim.verdict == "Uncertain":
                with st.expander(f"📄 Evidence — Claim {idx}", expanded=False):
                    st.markdown(
                        '<div style="font-size:0.85rem;color:#6b7280;font-style:italic;">'
                        "No supporting evidence found in the knowledge base. "
                        "Verdict set to Uncertain.</div>",
                        unsafe_allow_html=True,
                    )

        # Render grouped by drug
        claim_counter = 1
        for drug_name, claims_for_drug in drug_claim_map.items():
            if len(drug_claim_map) + len(ungrouped) > 1 and len(claims_for_drug) > 0:
                st.markdown(
                    f'<div style="font-size:0.82rem;font-weight:600;color:#1b6b8a;'
                    f'margin:0.8rem 0 0.3rem 0;">'
                    f'<span class="drug-name">{drug_name}</span> — '
                    f'{len(claims_for_drug)} claim{"s" if len(claims_for_drug) != 1 else ""}'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            for claim in claims_for_drug:
                _render_claim(claim, claim_counter)
                claim_counter += 1

        # Render ungrouped claims
        if ungrouped:
            if drug_claim_map:
                st.markdown(
                    '<div style="font-size:0.82rem;font-weight:600;color:#6b7280;'
                    'margin:0.8rem 0 0.3rem 0;">General claims</div>',
                    unsafe_allow_html=True,
                )
            for claim in ungrouped:
                _render_claim(claim, claim_counter)
                claim_counter += 1


# ═══════════════════════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════════════════════
st.markdown(
    """
<div class="pg-footer">
    <strong>Research prototype — not for clinical use.</strong><br/>
    Evaluation dataset: <span class="mono">PharmaConfuse-10k</span>&ensp;·&ensp;
    Drug-identity source: <span class="mono">RxNorm (NLM)</span>&ensp;·&ensp;
    Similarity scoring: <span class="mono">jellyfish</span>
</div>
""",
    unsafe_allow_html=True,
)
