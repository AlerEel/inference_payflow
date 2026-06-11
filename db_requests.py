"""Запись живых обращений клиентов в PostgreSQL."""
from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timezone

import psycopg2

logger = logging.getLogger(__name__)

DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:diplom123@localhost:5432/diplom_db")

INCOMING_REQUESTS_DDL = """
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


def generate_request_id() -> str:
    return f"PF-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"


def ensure_schema(db_url: str = DB_URL) -> None:
    conn = psycopg2.connect(db_url)
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(INCOMING_REQUESTS_DDL)
    finally:
        conn.close()


def save_incoming_request(
    *,
    query: str,
    department_key: str,
    department_name: str,
    priority: str,
    task_type: str,
    confidence: float,
    resolution_hours: float | None,
    client_id: int | None = None,
    client_name: str | None = None,
    status: str = "new",
    channel: str = "telegram",
    db_url: str = DB_URL,
) -> str:
    request_id = generate_request_id()
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO incoming_requests (
                    request_id, client_id, client_name, query,
                    department_key, department_name, priority, task_type,
                    confidence, resolution_hours, status, channel
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    request_id,
                    client_id,
                    client_name,
                    query,
                    department_key,
                    department_name,
                    priority,
                    task_type,
                    confidence,
                    resolution_hours,
                    status,
                    channel,
                ),
            )
        conn.commit()
        logger.info("Сохранено обращение %s (client=%s, dept=%s)", request_id, client_id, department_key)
        return request_id
    finally:
        conn.close()


def update_request_status(
    request_id: str,
    status: str,
    *,
    db_url: str = DB_URL,
) -> bool:
    conn = psycopg2.connect(db_url)
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE incoming_requests
                SET status = %s, updated_at = %s
                WHERE request_id = %s
                """,
                (status, datetime.now(timezone.utc), request_id),
            )
            updated = cur.rowcount > 0
        conn.commit()
        if updated:
            logger.info("Обращение %s → статус %s", request_id, status)
        return updated
    finally:
        conn.close()
