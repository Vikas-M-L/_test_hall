"""
PharmaConfuse project configuration.

Column names and paths. Script 00 prints every column it finds in the CSV —
run it first and fix anything here that doesn't match your actual data.
"""
from pathlib import Path

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR     = PROJECT_ROOT / "data"
FROZEN_DIR   = DATA_DIR / "frozen"
RESULTS_DIR  = PROJECT_ROOT / "results"

RAW_CSV          = DATA_DIR / "pharmaconfuse_raw.csv"
TRAIN_CSV        = FROZEN_DIR / "train.csv"
VALIDATION_CSV   = FROZEN_DIR / "validation.csv"
TEST_CSV         = FROZEN_DIR / "test.csv"
CDST_TEST_CSV    = FROZEN_DIR / "cdst_test.csv"

# ── Column names (matches pharmaconfuse_10k_expanded.csv) ───────────────────
# Identity / metadata
COL_EXAMPLE_ID        = "example_id"
COL_DRUG_NAME         = "drug_name"
COL_RXCUI             = "rxcui"
COL_DRUG_CLASS        = "drug_class"
COL_BROAD_CLASS       = "broad_class"
COL_INDICATION        = "indication"
COL_MECHANISM         = "mechanism"
COL_IS_LASA           = "is_lasa"
COL_ENTITY_TYPE       = "entity_type"
COL_PRODRUG_GROUP     = "prodrug_group"

# Input text columns
COL_QUESTION          = "question"
COL_QUESTION_TYPE     = "question_type"
COL_GENERATED_ANSWER  = "generated_answer"
COL_ATOMIC_CLAIM      = "atomic_claim"

# Labels / targets
COL_CLAIM_LABEL       = "claim_label"       # SUPPORTED / CONTRADICTED
COL_HALLUCINATION_TYPE = "hallucination_type"
COL_DIFFICULTY        = "difficulty"
COL_CONFIDENCE        = "confidence"

# Split / provenance
COL_SPLIT             = "split"
COL_ANSWER_TYPE       = "answer_type"
COL_EVIDENCE          = "evidence"
COL_EVIDENCE_SOURCE   = "evidence_source"
COL_LLM_SOURCE        = "llm_source"
COL_SOURCE            = "source"
COL_SOURCE_ID         = "source_id"
COL_TIMESTAMP         = "timestamp"
COL_EXAMPLE_ID_ORIG   = "example_id_original"
COL_SCHEMA_BATCH      = "schema_batch"
COL_CLAIM_INDEX       = "claim_index"
COL_QUESTION_ID       = "question_id"

# ── Modelling ───────────────────────────────────────────────────────────────
DEFAULT_BACKBONE   = "bert-base-uncased"       # cached locally; swap to roberta-large if GPU available
NLI_BASELINE_MODEL = "cross-encoder/nli-deberta-v3-base"  # 184M, 3x faster on CPU than bart-large-mnli

VAL_FRACTION       = 0.10     # fraction of TRAIN rows held out for validation
RANDOM_SEED        = 42

# ── Split labels used in the CSV ────────────────────────────────────────────
SPLIT_TRAIN       = "train"
SPLIT_VALIDATION  = "val"         # CSV uses 'val', not 'validation'
SPLIT_TEST        = "test"
SPLIT_CDST_TEST   = "cdst_test"
