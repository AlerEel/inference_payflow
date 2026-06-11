"""Общая конфигурация inference-модуля."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Итоговая связка: rubert-tiny2 (fine-tune 3 эпохи) + qwen2.5:7b для RAG
EMB_MODEL_HF = "cointegrated/rubert-tiny2"
EMB_MODEL_PATH = ROOT / "saved_finetuned_models" / "cointegrated_rubert-tiny2"
CLASSIFIER_PATH = EMB_MODEL_PATH / "classifier.joblib"
TARGET_DIM = 312
FINETUNE_EPOCHS = 3
LLM_MODEL = "qwen2.5:7b"

MODEL_BUNDLE = {
    "embedder": EMB_MODEL_HF,
    "embedder_path": str(EMB_MODEL_PATH),
    "classifier": "LogisticRegression",
    "classifier_file": str(CLASSIFIER_PATH),
    "finetune_epochs": FINETUNE_EPOCHS,
    "vector_dim": TARGET_DIM,
    "llm": LLM_MODEL,
}

DEPT_RU_TO_KEY = {
    "Техподдержка": "support",
    "Продажи": "sales",
    "Работа с клиентами": "client",
    "Аналитика": "analytics",
    "Задолженность": "debt",
}

DEPT_KEY_TO_RU = {v: k for k, v in DEPT_RU_TO_KEY.items()}
