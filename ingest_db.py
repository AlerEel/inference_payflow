"""
Загрузка регламентов и тикетов в PostgreSQL с векторными эмбеддингами.

Требует предварительного запуска: python setup_postgres.py

Использование:
    python ingest_db.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import psycopg2
from psycopg2.extras import execute_batch
from sentence_transformers import SentenceTransformer

from config import EMB_MODEL_HF, EMB_MODEL_PATH, TARGET_DIM

ROOT = Path(__file__).resolve().parent
REGLAMENTS_DIR = ROOT / "reglaments_realistic"
TICKETS_DIR = ROOT / "data_ds_payflow"

DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:diplom123@localhost:5432/diplom_db",
)
BATCH_SIZE = 64

DEPT_MAP = {
    "техподдержка": "Техподдержка",
    "работа_с_клиентами": "Работа с клиентами",
    "продажи": "Продажи",
    "задолженность": "Задолженность",
    "аналитика": "Аналитика",
}
DOC_TYPES = {"faq", "reglament", "script", "guide"}


def parse_markdown_doc(path: Path) -> dict:
    content = path.read_text(encoding="utf-8")
    title = None

    match = re.search(r"---\s*\n(.*?)\n\s*---", content, re.DOTALL)
    if match:
        for line in match.group(1).split("\n"):
            if line.strip().lower().startswith("title:"):
                title = line.split(":", 1)[1].strip().strip("\"'")
                break
        body = content.split("---", 2)[-1].strip()
    else:
        body = content.strip()

    parts = path.stem.split("_")
    type_idx = next((i for i, p in enumerate(parts) if p.lower() in DOC_TYPES), -1)
    if type_idx > 0:
        dept_key = "_".join(parts[:type_idx]).lower()
        doc_type = parts[type_idx].lower()
        department = DEPT_MAP.get(dept_key, dept_key.replace("_", " ").title())
    else:
        department = "Unknown"
        doc_type = "guide"

    return {
        "doc_id": path.stem,
        "department": department,
        "doc_type": doc_type,
        "title": title,
        "content": body,
        "source_file": path.name,
    }


def client_message(ticket: dict) -> str:
    thread = ticket.get("thread") or []
    if thread and isinstance(thread[0], dict):
        msg = thread[0].get("text") or thread[0].get("content") or ""
        if msg:
            return msg
    return ticket.get("text", "")


def ticket_to_text(ticket: dict) -> str:
    parts = [ticket.get("text", "")]
    for msg in ticket.get("thread", []):
        if isinstance(msg, dict):
            parts.append(f"{msg.get('role', '?')}: {msg.get('text', msg.get('content', ''))}")
    return "\n".join(parts)


def load_tickets() -> list[dict]:
    tickets: list[dict] = []
    for file in sorted(TICKETS_DIR.glob("*.json")):
        items = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            items = [items]
        tickets.extend(items)
    return tickets


def vector_str(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def ingest_kb(conn, model: SentenceTransformer) -> int:
    files = sorted(REGLAMENTS_DIR.glob("*.md"))
    if not files:
        raise SystemExit(f"❌ Не найдены регламенты: {REGLAMENTS_DIR}")

    docs = [parse_markdown_doc(f) for f in files]
    texts = [d["content"] for d in docs]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=BATCH_SIZE)

    with conn.cursor() as cur:
        cur.execute("TRUNCATE kb_documents")
        rows = [
            (
                d["doc_id"], d["department"], d["doc_type"],
                d["title"], d["content"], d["source_file"],
                vector_str(emb.tolist()),
            )
            for d, emb in zip(docs, embeddings)
        ]
        execute_batch(
            cur,
            """
            INSERT INTO kb_documents
                (doc_id, department, doc_type, title, content, source_file, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            """,
            rows,
            page_size=50,
        )
    conn.commit()
    return len(docs)


def ingest_tickets(conn, model: SentenceTransformer) -> int:
    tickets = load_tickets()
    if not tickets:
        raise SystemExit(f"❌ Не найдены тикеты: {TICKETS_DIR}")

    texts = [ticket_to_text(t) for t in tickets]
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=BATCH_SIZE)

    with conn.cursor() as cur:
        cur.execute("TRUNCATE tickets RESTART IDENTITY")
        rows = []
        for ticket, emb in zip(tickets, embeddings):
            labels = ticket.get("labels") or {}
            department = labels.get("department", "")
            cm = client_message(ticket)
            if not department or not cm:
                continue
            rows.append((
                ticket["ticket_id"],
                department,
                labels.get("task_type"),
                labels.get("priority"),
                labels.get("status"),
                ticket.get("text", ""),
                cm,
                json.dumps(ticket.get("thread") or [], ensure_ascii=False),
                json.dumps(labels, ensure_ascii=False),
                json.dumps(ticket.get("metadata") or {}, ensure_ascii=False),
                labels.get("resolution_hours"),
                labels.get("sla_met"),
                vector_str(emb.tolist()),
            ))

        execute_batch(
            cur,
            """
            INSERT INTO tickets
                (ticket_id, department, task_type, priority, status, text,
                 client_message, thread, labels, metadata,
                 resolution_hours, sla_met, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s::vector)
            """,
            rows,
            page_size=200,
        )
    conn.commit()
    return len(rows)


def print_stats(conn) -> None:
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) FROM kb_documents")
        kb_count = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM tickets")
        ticket_count = cur.fetchone()[0]
        cur.execute("SELECT department, COUNT(*) FROM tickets GROUP BY department ORDER BY department")
        dept_stats = cur.fetchall()
        cur.execute("SELECT doc_type, COUNT(*) FROM kb_documents GROUP BY doc_type ORDER BY doc_type")
        doc_stats = cur.fetchall()

    print(f"\n📊 Итого в БД:")
    print(f"   • kb_documents: {kb_count}")
    print(f"   • tickets:      {ticket_count}")
    print("   • Тикеты по отделам:")
    for dept, cnt in dept_stats:
        print(f"     - {dept}: {cnt}")
    print("   • Документы по типам:")
    for dtype, cnt in doc_stats:
        print(f"     - {dtype}: {cnt}")


def main() -> None:
    if not REGLAMENTS_DIR.is_dir():
        raise SystemExit(f"❌ Папка не найдена: {REGLAMENTS_DIR}")
    if not TICKETS_DIR.is_dir():
        raise SystemExit(f"❌ Папка не найдена: {TICKETS_DIR}")

    print("=" * 60)
    print("PayFlow — загрузка данных в PostgreSQL")
    print("=" * 60)
    print(f"🗄  {DB_URL.split('@')[-1]}")
    print(f"📚 Регламенты: {len(list(REGLAMENTS_DIR.glob('*.md')))} файлов")
    print(f"🎫 Тикеты:     {len(load_tickets())} записей")
    print()

    print(f"🧠 Загрузка модели {EMB_MODEL_HF} (fine-tuned)")
    print(f"   Путь: {EMB_MODEL_PATH}")
    model = SentenceTransformer(str(EMB_MODEL_PATH))

    conn = psycopg2.connect(DB_URL)
    try:
        print("\n📚 Загрузка kb_documents...")
        kb_n = ingest_kb(conn, model)
        print(f"   ✅ {kb_n} документов")

        print("\n🎫 Загрузка tickets...")
        ticket_n = ingest_tickets(conn, model)
        print(f"   ✅ {ticket_n} тикетов")

        print_stats(conn)
        print("\n✅ Ингестия завершена")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
