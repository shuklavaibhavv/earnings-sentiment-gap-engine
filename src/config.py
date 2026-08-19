import os

# Base Directories
DATA_DIR = "data"
RAW_TRANSCRIPTS_DIR = os.path.join(DATA_DIR, "raw", "transcripts")
RAW_PRICES_DIR = os.path.join(DATA_DIR, "raw", "prices")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

# Output Artifact Paths
SECTIONS_PARQUET_PATH = os.path.join(PROCESSED_DIR, "sections_split.parquet")
DIAGNOSTICS_CSV_PATH = os.path.join(PROCESSED_DIR, "split_diagnostics.csv")
WARNINGS_LOG_PATH = os.path.join(PROCESSED_DIR, "split_warnings.log")
MANUAL_REVIEW_SAMPLE_PATH = os.path.join(PROCESSED_DIR, "split_manual_review_sample.txt")

# Section Splitting Configuration
HIGH_PRECISION_MARKERS = [
    "question-and-answer session",
    "questions and answers",
    "questions & answers",
    "question-and-answer",
    "question and answer",
    "q&a session",
    "q&a",
    "first question",
]

LONE_OPERATOR_MARKER = "operator"
OPERATOR_MIN_POS_FRACTION = 0.40  # Operator split must occur at >= 40% of call

# Suspect Presentation Fraction Boundaries
SUSPECT_MIN_PRESENTATION_FRACTION = 0.15
SUSPECT_MAX_PRESENTATION_FRACTION = 0.85

# Sentence Tokenization Configuration
SPACY_MODEL_NAME = "en_core_web_sm"
MIN_SENTENCE_LENGTH = 5

# Phase 3 Configuration
FINBERT_MODEL_NAME = "ProsusAI/finbert"
FINBERT_BATCH_SIZE = 32
PARTIAL_FINBERT_DIR = os.path.join(PROCESSED_DIR, "finbert_scores_partial")
SENTENCE_SCORES_PARQUET = os.path.join(PROCESSED_DIR, "finbert_sentence_scores.parquet")
NSS_SCORES_PARQUET = os.path.join(PROCESSED_DIR, "nss_scores.parquet")
NSS_WARNINGS_LOG = os.path.join(PROCESSED_DIR, "nss_warnings.log")
MISSING_SUE_LOG = os.path.join(PROCESSED_DIR, "missing_sue.log")
FINBERT_ERRORS_LOG = os.path.join(PROCESSED_DIR, "finbert_errors.log")
FINAL_DIR = os.path.join(DATA_DIR, "final")
MASTER_DATASET_PARQUET = os.path.join(FINAL_DIR, "master_dataset.parquet")

