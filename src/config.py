"""
Central configuration for NLP Project II: EN -> TR Translation & Metric Evaluation.
All reproducibility settings (model, quantization, seed, context length, temperatures)
are defined in one place so every script and notebook cell stays consistent.
"""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_JSON = DATA_DIR / "wmt16_en_tr_150.json"
DATASET_CSV = DATA_DIR / "wmt16_en_tr_150.csv"

# Dataset settings
DATASET_NAME = "wmt/wmt16"
DATASET_CONFIG = "tr-en"
DATASET_SPLIT = "test"
NUM_SAMPLES = 150
SAMPLE_SEED = 42

# Local LLM (Ollama) settings
MODEL_NAME = "qwen2.5:7b"  # 7.6B parameters, Q4_K_M quantization
QUANTIZATION = "Q4_K_M"
OLLAMA_VERSION = "0.40.19"

# Fixed generation parameters (kept constant while sweeping temperature)
GENERATION_SEED = 42
NUM_CTX = 2048
MAX_TOKENS = 256
TEMPERATURES = [0.1, 0.7, 1.2]

# Evaluation settings
BERTSCORE_MODEL = "bert-base-multilingual-cased"
BERTSCORE_LANG = "tr"

# System prompt for EN -> TR translation
SYSTEM_PROMPT = (
    "You are a professional English-to-Turkish news translator. "
    "Translate the given English sentence accurately and naturally into Turkish. "
    "Output ONLY the Turkish translation without any explanations, notes, or quotation marks."
)
