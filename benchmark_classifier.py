"""
Офлайн-бенчмарк классификатора отделов (без API и Telegram).

Берёт первые сообщения клиентов из data_ds_payflow/, прогоняет через
rubert-tiny2 + LogisticRegression и выводит метрики.

Использование:
    python benchmark_classifier.py
    python benchmark_classifier.py --per-dept 20 --seed 42
    python benchmark_classifier.py --show-errors
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from config import (
    CLASSIFIER_PATH,
    DEPT_KEY_TO_RU,
    DEPT_RU_TO_KEY,
    EMB_MODEL_PATH,
    MODEL_BUNDLE,
)

ROOT = Path(__file__).resolve().parent
TICKETS_DIR = ROOT / "data_ds_payflow"


def client_message(ticket: dict) -> str:
    thread = ticket.get("thread") or []
    if thread and isinstance(thread[0], dict):
        msg = thread[0].get("text") or thread[0].get("content") or ""
        if msg:
            return msg
    return ticket.get("text", "")


def load_samples(per_dept: int, seed: int) -> list[dict]:
    by_dept: dict[str, list[dict]] = defaultdict(list)

    if not TICKETS_DIR.is_dir():
        raise SystemExit(f"❌ Не найдена папка: {TICKETS_DIR}")

    for path in sorted(TICKETS_DIR.glob("*.json")):
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            items = [items]
        for ticket in items:
            dept_ru = (ticket.get("labels") or {}).get("department", "")
            dept_key = DEPT_RU_TO_KEY.get(dept_ru)
            text = client_message(ticket).strip()
            if not dept_key or not text:
                continue
            by_dept[dept_key].append({
                "query": text,
                "expected": dept_key,
                "expected_name": dept_ru,
                "ticket_id": ticket.get("ticket_id", ""),
                "source_file": path.name,
            })

    rng = random.Random(seed)
    samples: list[dict] = []
    for dept_key in DEPT_KEY_TO_RU:
        pool = by_dept.get(dept_key, [])
        if len(pool) < per_dept:
            print(f"⚠️  {DEPT_KEY_TO_RU[dept_key]}: только {len(pool)} тикетов (нужно {per_dept})")
        picked = pool.copy()
        rng.shuffle(picked)
        samples.extend(picked[:per_dept])

    rng.shuffle(samples)
    return samples


def load_models():
    if not EMB_MODEL_PATH.is_dir():
        raise SystemExit(f"❌ Модель не найдена: {EMB_MODEL_PATH}")
    if not CLASSIFIER_PATH.is_file():
        raise SystemExit(f"❌ Классификатор не найден: {CLASSIFIER_PATH}")

    embedder = SentenceTransformer(str(EMB_MODEL_PATH))
    loaded = joblib.load(CLASSIFIER_PATH)
    if isinstance(loaded, dict):
        clf = loaded.get("clf") or loaded.get("model")
        le = loaded.get("le") or loaded.get("encoder")
    else:
        raise SystemExit("❌ Неизвестный формат classifier.joblib")

    if le is None:
        le = LabelEncoder()
        le.classes_ = np.array(list(DEPT_RU_TO_KEY.keys()))

    return embedder, clf, le


def predict_department(embedder, clf, le, text: str) -> tuple[str, str, float]:
    emb = embedder.encode([text], show_progress_bar=False)
    pred_idx = clf.predict(emb)[0]
    dept_label = str(le.inverse_transform([pred_idx])[0])

    if dept_label in DEPT_KEY_TO_RU:
        dept_key = dept_label
        dept_name = DEPT_KEY_TO_RU[dept_label]
    else:
        dept_key = DEPT_RU_TO_KEY.get(dept_label, "support")
        dept_name = dept_label if dept_label in DEPT_RU_TO_KEY.values() else DEPT_KEY_TO_RU[dept_key]

    try:
        proba = float(np.max(clf.predict_proba(emb)))
    except Exception:
        proba = 0.0

    return dept_key, dept_name, proba


def run_benchmark(per_dept: int, seed: int, show_errors: bool) -> int:
    print("=" * 70)
    print("Бенчмарк классификатора PayFlow (офлайн)")
    print("=" * 70)
    print(f"Модель:     {MODEL_BUNDLE['embedder']}")
    print(f"Путь:       {EMB_MODEL_PATH}")
    print(f"Классификатор: {CLASSIFIER_PATH}")
    print(f"Выборка:    {per_dept} x {len(DEPT_KEY_TO_RU)} отделов")
    print()

    samples = load_samples(per_dept, seed)
    if not samples:
        raise SystemExit("❌ Нет тестовых примеров")

    print(f"📥 Загружено примеров: {len(samples)}")
    for key in DEPT_KEY_TO_RU:
        n = sum(1 for s in samples if s["expected"] == key)
        print(f"   • {DEPT_KEY_TO_RU[key]}: {n}")

    print("\n🧠 Загрузка модели...")
    t0 = time.perf_counter()
    embedder, clf, le = load_models()
    load_sec = time.perf_counter() - t0
    print(f"   Готово за {load_sec:.1f} с")

    print("\n⚙️  Инференс...")
    t1 = time.perf_counter()
    texts = [s["query"] for s in samples]
    embeddings = embedder.encode(texts, show_progress_bar=True, batch_size=32)
    pred_indices = clf.predict(embeddings)
    try:
        probas = np.max(clf.predict_proba(embeddings), axis=1)
    except Exception:
        probas = np.zeros(len(samples))

    results = []
    for sample, pred_idx, proba in zip(samples, pred_indices, probas):
        dept_label = str(le.inverse_transform([pred_idx])[0])
        if dept_label in DEPT_KEY_TO_RU:
            predicted = dept_label
        else:
            predicted = DEPT_RU_TO_KEY.get(dept_label, "support")

        results.append({
            **sample,
            "predicted": predicted,
            "predicted_name": DEPT_KEY_TO_RU.get(predicted, predicted),
            "confidence": round(float(proba), 3),
            "ok": predicted == sample["expected"],
        })

    infer_sec = time.perf_counter() - t1
    print(f"   {len(samples)} запросов за {infer_sec:.1f} с ({infer_sec / len(samples) * 1000:.0f} мс/запрос)")

    y_true = [r["expected"] for r in results]
    y_pred = [r["predicted"] for r in results]
    labels = list(DEPT_KEY_TO_RU.keys())
    label_names = [DEPT_KEY_TO_RU[k] for k in labels]

    correct = sum(1 for r in results if r["ok"])
    accuracy = correct / len(results)

    print("\n" + "=" * 70)
    print(f"ИТОГО: {correct}/{len(results)} верно  →  accuracy {accuracy * 100:.2f}%")
    print("=" * 70)

    print("\n📊 Отчёт по классам:")
    print(classification_report(y_true, y_pred, labels=labels, target_names=label_names, zero_division=0))

    print("📋 Матрица ошибок (строка = ожидалось, столбец = предсказано):")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = " " * 16 + "".join(f"{k:>12}" for k in labels)
    print(header)
    for i, row_label in enumerate(labels):
        row = "".join(f"{cm[i][j]:>12}" for j in range(len(labels)))
        print(f"{DEPT_KEY_TO_RU[row_label]:16}{row}")

    errors = [r for r in results if not r["ok"]]
    if errors:
        print(f"\n❌ Ошибки классификации: {len(errors)}")
        limit = len(errors) if show_errors else min(15, len(errors))
        for r in errors[:limit]:
            print(f"\n  [{r['ticket_id']}] {r['source_file']}")
            print(f"  Ожидалось:  {r['expected_name']} ({r['expected']})")
            print(f"  Получено:   {r['predicted_name']} ({r['predicted']}) — {r['confidence']*100:.0f}%")
            print(f"  Текст:      {r['query'][:120]}...")
        if not show_errors and len(errors) > limit:
            print(f"\n  ... и ещё {len(errors) - limit} (запустите с --show-errors)")

    return 0 if accuracy >= 0.5 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Офлайн-бенчмарк классификатора отделов")
    parser.add_argument("--per-dept", type=int, default=20, help="Примеров на отдел (по умолчанию 20 → 100 всего)")
    parser.add_argument("--seed", type=int, default=42, help="Seed для выборки")
    parser.add_argument("--show-errors", action="store_true", help="Показать все ошибки")
    args = parser.parse_args()
    sys.exit(run_benchmark(args.per_dept, args.seed, args.show_errors))


if __name__ == "__main__":
    main()
