# api_server.py
import json
import logging
import os
import re

import joblib
import numpy as np
import psycopg2
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import LabelEncoder

from config import (
    CLASSIFIER_PATH,
    DEPT_KEY_TO_RU,
    DEPT_RU_TO_KEY,
    EMB_MODEL_PATH,
    LLM_MODEL as DEFAULT_LLM_MODEL,
    MODEL_BUNDLE,
    TARGET_DIM,
)
from db_requests import ensure_schema, save_incoming_request, update_request_status

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)
DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:diplom123@localhost:5432/diplom_db")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "3"))

client = OpenAI(base_url=OLLAMA_URL, api_key="not-needed", timeout=30.0)

embedder = None
clf = None
le = None


def call_llm_for_ticket(query: str, context: str = "") -> dict:
    context_block = f"\nКонтекст из базы знаний:\n{context}\n" if context else ""
    prompt = f"""Ты — эксперт по маршрутизации обращений Service Desk PayFlow.
{context_block}
Запрос клиента: "{query}"

Верни СТРОГО валидный JSON объект с полями:
- task_type (snake_case, например api_error, demo_request)
- priority (P1-Критичный | P2-Высокий | P3-Средний | P4-Низкий)
- resolution_hours (число, 2-72)
- confidence (0-1)

Верни только JSON, без пояснений."""

    raw = ""
    try:
        resp = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=250,
        )
        raw = resp.choices[0].message.content.strip()
        logger.info(f"LLM RAW: {raw[:300]}")

        m = re.search(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL)
        cleaned = m.group(1).strip() if m else raw
        s, e = cleaned.find("{"), cleaned.rfind("}")
        if s != -1 and e != -1 and e > s:
            parsed = json.loads(cleaned[s : e + 1])
            logger.info(f"LLM PARSED: {parsed}")
            return parsed
    except json.JSONDecodeError as e:
        logger.error(f"JSON Parse Error: {e} | Raw: {raw[:100]}")
    except Exception as e:
        logger.error(f"LLM Call Failed: {e}")
    return {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global embedder, clf, le

    logger.info("Загрузка модели: %s", EMB_MODEL_PATH)
    embedder = SentenceTransformer(str(EMB_MODEL_PATH))

    logger.info("Загрузка классификатора: %s", CLASSIFIER_PATH)
    try:
        loaded = joblib.load(CLASSIFIER_PATH)
        if isinstance(loaded, dict):
            clf = loaded.get("clf") or loaded.get("model") or loaded.get("classifier")
            le = loaded.get("le") or loaded.get("encoder")
        elif isinstance(loaded, tuple) and len(loaded) == 2:
            clf, le = loaded
        else:
            clf = loaded

        if clf is None or not hasattr(clf, "predict"):
            raise ValueError("Невалидный классификатор")
        if le is None or not hasattr(le, "classes_"):
            le = LabelEncoder()
            le.classes_ = np.array(list(DEPT_RU_TO_KEY.keys()))

        logger.info("Классификатор: %s | классы: %s", type(clf).__name__, list(le.classes_))
    except FileNotFoundError:
        logger.warning("Классификатор не найден, используется заглушка")
        from sklearn.dummy import DummyClassifier

        clf = DummyClassifier(strategy="most_frequent")
        le = LabelEncoder()
        le.classes_ = np.array(list(DEPT_RU_TO_KEY.keys()))
        clf.fit(np.random.randn(5, TARGET_DIM).astype(np.float32), np.arange(5))
    except Exception as e:
        logger.error("Ошибка загрузки классификатора: %s", e)
        raise

    ensure_schema(DB_URL)
    logger.info("Бэкенд готов")
    yield


app = FastAPI(title="PatFlow Routing API", lifespan=lifespan)


class RouteRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    client_id: int | None = None
    client_name: str | None = None


class RagHit(BaseModel):
    department: str
    doc_type: str
    title: str | None = None
    snippet: str
    score: float | None = None


class RouteResponse(BaseModel):
    department: str
    department_name: str
    confidence: float = Field(..., ge=0, le=1)
    priority: str = "P3-Средний"
    resolution_hours: float | None = Field(default=None, ge=2, le=72)
    task_type: str = "auto_routed"
    rag_context: list[RagHit] = Field(default_factory=list)
    request_id: str | None = None


class CreateRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    client_id: int
    client_name: str | None = None
    department_key: str
    department_name: str
    priority: str = "P3-Средний"
    task_type: str = "auto_routed"
    confidence: float = Field(..., ge=0, le=1)
    resolution_hours: float | None = None
    status: str = "accepted"


class StatusUpdate(BaseModel):
    status: str = Field(..., pattern="^(new|forwarded|accepted|replied|closed)$")


def normalize_emb(emb: np.ndarray, target: int = TARGET_DIM) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32).flatten()
    if len(emb) >= target:
        return emb[:target]
    return np.pad(emb, (0, target - len(emb)))


def to_dept_key(label: str) -> tuple[str, str]:
    """Русское название или ключ API → (key, name)."""
    if label in DEPT_KEY_TO_RU:
        return label, DEPT_KEY_TO_RU[label]
    key = DEPT_RU_TO_KEY.get(label)
    if key:
        return key, label
    return "support", DEPT_KEY_TO_RU["support"]


def retrieve_context(query: str, top_k: int = RAG_TOP_K) -> list[RagHit]:
    try:
        emb = embedder.encode([query], show_progress_bar=False)[0]
        emb_norm = normalize_emb(emb).tolist()
        emb_str = "[" + ",".join(f"{v:.6f}" for v in emb_norm) + "]"

        conn = psycopg2.connect(DB_URL)
        cur = conn.cursor()
        cur.execute(
            """
            SELECT department, doc_type, title, LEFT(content, 200),
                   1 - (embedding <=> %s::vector) AS score
            FROM kb_documents
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (emb_str, emb_str, top_k),
        )
        hits = [
            RagHit(
                department=r[0],
                doc_type=r[1],
                title=r[2],
                snippet=(r[3] or "").strip(),
                score=round(float(r[4]), 3) if r[4] is not None else None,
            )
            for r in cur.fetchall()
        ]
        cur.close()
        conn.close()
        return hits
    except Exception as e:
        logger.error("DB search error: %s", e)
        return []


def rag_to_prompt(hits: list[RagHit]) -> str:
    if not hits:
        return ""
    lines = []
    for h in hits:
        title = f" ({h.title})" if h.title else ""
        lines.append(f"- [{h.department}/{h.doc_type}]{title}: {h.snippet}")
    return "\n".join(lines)


@app.post("/api/route", response_model=RouteResponse)
async def route_request(req: RouteRequest):
    try:
        emb = embedder.encode([req.query], show_progress_bar=False)
        pred_idx = clf.predict(emb)[0]
        dept_label = le.inverse_transform([pred_idx])[0]
        dept_key, dept_name = to_dept_key(str(dept_label))

        rag_hits = retrieve_context(req.query)
        rag_prompt = rag_to_prompt(rag_hits)
        llm_result = call_llm_for_ticket(req.query, rag_prompt)

        priority = llm_result.get("priority", "P3-Средний")
        resolution = llm_result.get("resolution_hours", 24)
        task_type = llm_result.get("task_type", "auto_routed")

        try:
            conf = float(llm_result.get("confidence", np.max(clf.predict_proba(emb))))
        except Exception:
            conf = 0.5

        confidence = round(max(0.0, min(1.0, conf)), 3)

        logger.info(
            "ROUTE: dept=%s | priority=%s | rag=%d",
            dept_key,
            priority,
            len(rag_hits),
        )

        return RouteResponse(
            department=dept_key,
            department_name=dept_name,
            confidence=confidence,
            priority=priority,
            resolution_hours=float(resolution),
            task_type=task_type,
            rag_context=rag_hits,
        )
    except Exception as e:
        logger.error("Routing error: %s", e, exc_info=True)
        return RouteResponse(
            department="support",
            department_name=DEPT_KEY_TO_RU["support"],
            confidence=0.0,
            priority="P3-Средний",
            resolution_hours=24,
            task_type="fallback",
            rag_context=[],
        )


@app.post("/api/requests")
async def create_request(body: CreateRequest):
    try:
        request_id = save_incoming_request(
            query=body.query,
            client_id=body.client_id,
            client_name=body.client_name,
            department_key=body.department_key,
            department_name=body.department_name,
            priority=body.priority,
            task_type=body.task_type,
            confidence=body.confidence,
            resolution_hours=body.resolution_hours,
            status=body.status,
            db_url=DB_URL,
        )
        return {"request_id": request_id, "status": body.status}
    except Exception as e:
        logger.error("Ошибка создания обращения: %s", e)
        raise HTTPException(500, "Не удалось сохранить обращение")


@app.patch("/api/requests/{request_id}/status")
async def patch_request_status(request_id: str, body: StatusUpdate):
    if not update_request_status(request_id, body.status, db_url=DB_URL):
        raise HTTPException(404, "Обращение не найдено")
    return {"request_id": request_id, "status": body.status}


@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_bundle": MODEL_BUNDLE,
        "llm": LLM_MODEL,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api_server:app", host="127.0.0.1", port=8000, reload=False)
