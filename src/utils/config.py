"""Central configuration and path constants for ReviewTrust Phase 1 & 2."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"
DATA_SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

RAW_ARCHIVE_PATH = DATA_RAW_DIR / "op_spam_v1.4.zip"
RAW_EXTRACTED_DIR = DATA_RAW_DIR / "op_spam_v1.4"
RAW_CSV_PATH = DATA_RAW_DIR / "ott_op_spam_raw.csv"
DATASET_METADATA_PATH = DATA_RAW_DIR / "dataset_metadata.json"

CLEAN_CSV_PATH = DATA_PROCESSED_DIR / "ott_reviews_clean.csv"
WITH_DUPLICATES_CSV_PATH = DATA_PROCESSED_DIR / "ott_reviews_with_duplicates.csv"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"
EDA_REPORT_PATH = REPORTS_DIR / "eda_report.md"

TRAIN_SPLIT_PATH = DATA_SPLITS_DIR / "train.csv"
VAL_SPLIT_PATH = DATA_SPLITS_DIR / "val.csv"
TEST_SPLIT_PATH = DATA_SPLITS_DIR / "test.csv"
SPLIT_METADATA_PATH = DATA_SPLITS_DIR / "split_metadata.json"

MODEL_PATH = MODELS_DIR / "reviewtrust_logreg_v1.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

EVAL_METRICS_PATH = REPORTS_DIR / "evaluation_metrics.json"
METRICS_TABLE_PATH = REPORTS_DIR / "metrics_table.csv"
CLASSIFICATION_REPORT_PATH = REPORTS_DIR / "classification_report.csv"
ERROR_ANALYSIS_JSON_PATH = REPORTS_DIR / "error_analysis.json"
ERROR_ANALYSIS_MD_PATH = REPORTS_DIR / "error_analysis.md"

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

POSITIVE_CLASS_LABEL = 1
NEGATIVE_CLASS_LABEL = 0
LABEL_TO_NAME = {
    NEGATIVE_CLASS_LABEL: "truthful",
    POSITIVE_CLASS_LABEL: "deceptive",
}
NAME_TO_LABEL = {v: k for k, v in LABEL_TO_NAME.items()}

MODEL_ID = "reviewtrust-tfidf-logreg-v1.0.0"
MODEL_VERSION = "1.0.0-phase1-baseline"

OTT_CORPUS_URL = "https://myleott.com/op_spam_v1.4.zip"
OTT_LICENSE = "Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)"

# Phase 2 NLP & Evidence Engine Configuration
SENTIMENT_MODEL_NAME = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SENTIMENT_FALLBACK_MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EVIDENCE_SCHEMA_VERSION = "1.0.0"

PHASE2_DEMO_REPORT_PATH = REPORTS_DIR / "phase2_analysis_demo.json"
PHASE2_SIMILARITY_REPORT_PATH = REPORTS_DIR / "semantic_similarity_report.json"

DOMAIN_SHIFT_WARNING = (
    "This classifier was trained on hotel-review data (Ott Deceptive Opinion Spam Corpus v1.4). "
    "Its performance on this product category has not been independently validated. "
    "Predictions should be treated as exploratory risk indicators."
)

# Phase 3 Google Gemini GenAI Configuration
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_GEMINI_TEMPERATURE = 0.2
DEFAULT_GEMINI_MAX_OUTPUT_TOKENS = 2048
DEFAULT_GEMINI_TIMEOUT_SECONDS = 30.0
DEFAULT_GEMINI_MAX_RETRIES = 3
GEMINI_CACHE_DIR = PROJECT_ROOT / ".cache" / "gemini"
PHASE3_DEMO_REPORT_PATH = REPORTS_DIR / "phase3_genai_demo.json"
PHASE3_VERIFICATION_REPORT_PATH = REPORTS_DIR / "phase3_verification_report.json"

