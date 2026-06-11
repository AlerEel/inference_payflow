"""
Поднятие PostgreSQL с pgvector в Docker и инициализация схемы БД.

Использование:
    python setup_postgres.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import psycopg2

from config import TARGET_DIM

CONTAINER_NAME = "payflow-postgres"
IMAGE = "pgvector/pgvector:pg16"
VOLUME = "payflow_pgdata"
PORT = 5432

DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "diplom123")
DB_NAME = os.getenv("POSTGRES_DB", "diplom_db")
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")

INIT_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS tickets;
DROP TABLE IF EXISTS kb_documents;

CREATE TABLE kb_documents (
    doc_id      TEXT PRIMARY KEY,
    department  TEXT NOT NULL,
    doc_type    TEXT NOT NULL,
    title       TEXT,
    content     TEXT NOT NULL,
    source_file TEXT NOT NULL,
    embedding   vector({TARGET_DIM})
);

CREATE TABLE tickets (
    id               SERIAL PRIMARY KEY,
    ticket_id        TEXT NOT NULL,
    department       TEXT NOT NULL,
    task_type        TEXT,
    priority         TEXT,
    status           TEXT,
    text             TEXT,
    client_message   TEXT NOT NULL,
    thread           JSONB NOT NULL DEFAULT '[]',
    labels           JSONB NOT NULL DEFAULT '{{}}',
    metadata         JSONB NOT NULL DEFAULT '{{}}',
    resolution_hours DOUBLE PRECISION,
    sla_met          BOOLEAN,
    embedding        vector({TARGET_DIM})
);

CREATE INDEX IF NOT EXISTS idx_kb_department ON kb_documents(department);
CREATE INDEX IF NOT EXISTS idx_kb_doc_type ON kb_documents(doc_type);
CREATE INDEX IF NOT EXISTS idx_tickets_department ON tickets(department);
CREATE INDEX IF NOT EXISTS idx_tickets_ticket_id ON tickets(ticket_id);

CREATE TABLE IF NOT EXISTS incoming_requests (
    request_id        TEXT PRIMARY KEY,
    client_id         BIGINT,
    client_name       TEXT,
    query             TEXT NOT NULL,
    department_key    TEXT NOT NULL,
    department_name   TEXT NOT NULL,
    priority          TEXT,
    task_type         TEXT,
    confidence        DOUBLE PRECISION,
    resolution_hours  DOUBLE PRECISION,
    status            TEXT NOT NULL DEFAULT 'new',
    channel           TEXT NOT NULL DEFAULT 'telegram',
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_incoming_client ON incoming_requests(client_id);
CREATE INDEX IF NOT EXISTS idx_incoming_status ON incoming_requests(status);
CREATE INDEX IF NOT EXISTS idx_incoming_created ON incoming_requests(created_at DESC);
"""


def run(cmd: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.run(cmd, check=check, capture_output=True, text=True, encoding="utf-8")


def docker_available() -> bool:
    try:
        run(["docker", "version"], check=True)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def container_exists() -> bool:
    result = run(["docker", "ps", "-a", "--filter", f"name=^{CONTAINER_NAME}$", "--format", "{{.Names}}"], check=False)
    return CONTAINER_NAME in (result.stdout or "").strip()


def container_running() -> bool:
    result = run(["docker", "ps", "--filter", f"name=^{CONTAINER_NAME}$", "--format", "{{.Names}}"], check=False)
    return CONTAINER_NAME in (result.stdout or "").strip()


def start_container() -> None:
    if container_running():
        print(f"✅ Контейнер {CONTAINER_NAME} уже запущен")
        return

    if container_exists():
        print(f"🔄 Запуск существующего контейнера {CONTAINER_NAME}...")
        run(["docker", "start", CONTAINER_NAME])
        return

    print(f"🐳 Создание контейнера {CONTAINER_NAME} ({IMAGE})...")
    run([
        "docker", "run", "-d",
        "--name", CONTAINER_NAME,
        "-e", f"POSTGRES_USER={DB_USER}",
        "-e", f"POSTGRES_PASSWORD={DB_PASSWORD}",
        "-e", f"POSTGRES_DB={DB_NAME}",
        "-p", f"{PORT}:5432",
        "-v", f"{VOLUME}:/var/lib/postgresql/data",
        IMAGE,
    ])


def wait_for_postgres(timeout: int = 60) -> None:
    dsn = f"host={DB_HOST} port={PORT} dbname={DB_NAME} user={DB_USER} password={DB_PASSWORD}"
    print("⏳ Ожидание готовности PostgreSQL...")
    for attempt in range(1, timeout + 1):
        try:
            conn = psycopg2.connect(dsn)
            conn.close()
            print(f"✅ PostgreSQL готов ({attempt} с)")
            return
        except psycopg2.OperationalError:
            time.sleep(1)
    raise SystemExit(f"❌ PostgreSQL не ответил за {timeout} с")


def init_schema() -> None:
    dsn = f"host={DB_HOST} port={PORT} dbname={DB_NAME} user={DB_USER} password={DB_PASSWORD}"
    conn = psycopg2.connect(dsn)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(INIT_SQL)
        print("✅ Схема БД создана (kb_documents, tickets, incoming_requests)")
    finally:
        conn.close()


def main() -> None:
    print("=" * 60)
    print("PayFlow — настройка PostgreSQL + pgvector")
    print("=" * 60)

    if not docker_available():
        raise SystemExit("❌ Docker не найден или не запущен. Установите Docker Desktop.")

    start_container()
    wait_for_postgres()
    init_schema()

    print()
    print("Готово. Строка подключения:")
    print(f"  postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{PORT}/{DB_NAME}")
    print()
    print("Следующий шаг:")
    print("  python ingest_db.py")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        print(f"❌ Ошибка Docker: {e.stderr or e.stdout or e}", file=sys.stderr)
        sys.exit(1)
