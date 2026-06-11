# Telegram Inference — PayFlow Service Desk

Продакшн-модуль автоматизации Service Desk **ООО «ПлатФлоу»**: Telegram-боты, ML-маршрутизация, RAG и запись обращений в PostgreSQL.

## Содержание

1. [Возможности](#возможности)
2. [Связка моделей](#связка-моделей)
3. [Архитектура](#архитектура)
4. [Структура проекта](#структура-проекта)
5. [Установка](#установка)
6. [Запуск](#запуск)
7. [Сценарий работы](#сценарий-работы)
8. [API](#api)
9. [Тестирование](#тестирование)
10. [База данных](#база-данных)
11. [Конфигурация](#конфигурация)
12. [Выгрузка в Git](#выгрузка-в-git)

---

## Возможности

- Приём обращений клиентов через **клиентский Telegram-бот**
- Автоматическая **классификация отдела** (rubert-tiny2 + LogisticRegression)
- **RAG** по базе знаний (100 регламентов в pgvector) + **LLM** (приоритет, срок, тип задачи)
- Пересылка в чат отдела с кнопками **«Принять»** / **«Перенаправить»**
- Запись в БД **только после принятия** сотрудником
- Ответ клиенту через `/reply` из чата отдела
- Офлайн-бенчмарк классификатора без сервера и Telegram

## Связка моделей

Зафиксирована в `config.py`:

| Компонент | Значение |
|-----------|----------|
| Эмбеддер | `cointegrated/rubert-tiny2` + fine-tuning (3 эпохи) |
| Классификатор | `LogisticRegression` → `classifier.joblib` |
| Размерность вектора | 312 |
| LLM | Ollama `qwen2.5:7b` |
| RAG | PostgreSQL `kb_documents` + pgvector |

Обучение: модуль `model-training` → `fine_tuning.py`.

## Архитектура

```
Клиент (Telegram)
       │
       ▼
bot_system.py ──POST /api/route──► api_server.py
       │                    ┌──────┴──────┐
       │                    │ rubert-tiny2│ → отдел
       │                    │ pgvector RAG│ → контекст для LLM
       │                    │ qwen2.5:7b  │ → приоритет, срок
       │                    └──────┬──────┘
       ▼                           │
Чат отдела: [Принять] [Перенаправить]
       │
       ▼ (после «Принять»)
POST /api/requests → incoming_requests (PostgreSQL)
```

## Структура проекта

```
telegram-inference/
├── api_server.py           # REST API: маршрутизация, RAG, LLM
├── bot_system.py           # Telegram: клиент + 5 ботов отделов
├── benchmark_classifier.py # Офлайн-бенчмарк (~100 запросов)
├── config.py               # Модели, маппинг отделов
├── db_requests.py          # Запись живых обращений в БД
├── ingest_db.py            # Загрузка KB и тикетов в PostgreSQL
├── setup_postgres.py       # Docker: PostgreSQL + pgvector
├── requirements.txt
├── .env.example            # Шаблон переменных (скопировать в .env)
│
├── data_ds_payflow/        # 10 000 синтетических тикетов (25 JSON)
├── reglaments_realistic/   # 100 регламентов (.md)
├── saved_finetuned_models/
│   └── cointegrated_rubert-tiny2/   # Эмбеддер + classifier.joblib
└── tests/
    ├── test_messages.json  # 10 ручных тест-кейсов
    └── test_routing.py     # Прогон через API
```

### Отделы

| Ключ | Название |
|------|----------|
| `support` | Техподдержка |
| `sales` | Продажи |
| `client` | Работа с клиентами |
| `analytics` | Аналитика |
| `debt` | Задолженность |

## Установка

```bash
git clone <url> telegram-inference
cd telegram-inference

python -m venv .venv

# Windows PowerShell:
$env:Path = "$PWD\.venv\Scripts;$env:Path"

pip install -r requirements.txt
cp .env.example .env   # Linux/macOS
# copy .env.example .env   # Windows — заполнить токены ботов
```

**Требования:** Python 3.10+, Docker Desktop (для PostgreSQL), Ollama (для LLM).

## Запуск

### 1. База данных

```bash
python setup_postgres.py    # контейнер payflow-postgres, порт 5432
python ingest_db.py         # 100 KB + 10 000 тикетов с эмбеддингами (~10–20 мин)
```

> `setup_postgres.py` пересоздаёт таблицы `kb_documents` и `tickets`. Таблица `incoming_requests` создаётся автоматически при старте API.

### 2. Ollama

```bash
ollama pull qwen2.5:7b
ollama serve
```

### 3. Сервисы

```bash
# Терминал 1
python api_server.py

# Терминал 2
python bot_system.py
```

При старте боты проверяют доступ к чатам отделов. В группе отдела: `/chatid` — узнать ID для `.env`.

## Сценарий работы

1. **Клиент** пишет обращение → система определяет отдел (ML + LLM).
2. **Сообщение** приходит в чат отдела с кнопками:
   - **Принять в работу** — записывает тикет `PF-YYYYMMDD-XXXXXX` в БД, уведомляет клиента.
   - **Перенаправить в...** — выбор другого отдела, то же сообщение с кнопками.
3. **Сотрудник** отвечает клиенту: `/reply <ID_клиента> текст`.
4. Клиент видит: сначала «ожидайте подтверждения», после принятия — номер тикета.

RAG используется внутри API для LLM; в Telegram клиенту и отделу контекст регламентов **не показывается**.

## API

| Метод | Путь | Описание |
|-------|------|----------|
| `POST` | `/api/route` | Маршрутизация (без записи в БД) |
| `POST` | `/api/requests` | Создать обращение (после «Принять») |
| `PATCH` | `/api/requests/{id}/status` | Обновить статус (`replied`, …) |
| `GET` | `/health` | Состояние сервиса |

### Пример маршрутизации

```bash
curl -X POST http://localhost:8000/api/route \
  -H "Content-Type: application/json" \
  -d '{"query": "Не работает API, ошибка 500"}'
```

```json
{
  "department": "support",
  "department_name": "Техподдержка",
  "confidence": 0.87,
  "priority": "P2-Высокий",
  "resolution_hours": 8,
  "task_type": "api_error",
  "rag_context": []
}
```

## Тестирование

### Офлайн-бенчмарк классификатора (рекомендуется)

Без API, Telegram и Ollama — только ML:

```bash
python benchmark_classifier.py              # 100 запросов (20 × 5 отделов)
python benchmark_classifier.py --show-errors
python benchmark_classifier.py --per-dept 30 --seed 42
```

Вывод: accuracy, F1 по отделам, матрица ошибок, примеры промахов.

### Интеграционный тест API

```bash
python api_server.py
python tests/test_routing.py
```

Тест-кейсы: `tests/test_messages.json` (10 сообщений, по 2 на отдел).

## База данных

| Таблица | Содержимое |
|---------|------------|
| `kb_documents` | 100 регламентов + эмбеддинги (RAG) |
| `tickets` | 10 000 синтетических тикетов (обучение/тесты) |
| `incoming_requests` | Живые обращения из Telegram |

Статусы живых обращений: `accepted` → `replied`.

```sql
SELECT request_id, client_name, department_name, priority, status, created_at
FROM incoming_requests
ORDER BY created_at DESC
LIMIT 20;
```

## Конфигурация

Скопируйте `.env.example` → `.env` и заполните:

- `PATFLOW_FORYOU_BOT` — клиентский бот
- `PAYFLOW_*_BOT` / `PAYFLOW_*_CHAT` — боты и группы отделов
- `DATABASE_URL` — PostgreSQL
- `OLLAMA_URL`, `LLM_MODEL` — Ollama

**Не коммитьте `.env`** — он в `.gitignore`.

## Выгрузка в Git

Проект готов к публикации:

```bash
git init
git add .
git status          # убедитесь: .env не в списке
git commit -m "PayFlow telegram-inference: боты, API, RAG, бенчмарк"
git remote add origin <url>
git push -u origin main
```

### Что включено в репозиторий

- Исходный код, данные (`data_ds_payflow`, `reglaments_realistic`)
- Fine-tuned модель `saved_finetuned_models/cointegrated_rubert-tiny2/` (~115 MB)

### Что исключено (.gitignore)

- `.env` (токены ботов, пароли)
- `.venv/`, `__pycache__/`

### Связанные модули (отдельные репозитории)

| Модуль | Роль |
|--------|------|
| `Dataset_generation` | Генерация тикетов и регламентов |
| `model-training` | Fine-tuning rubert-tiny2 |

## Примечания

- Контекст активных обращений в боте — in-memory (сбрасывается при перезапуске).
- Для супергрупп Telegram ID чата может быть в формате `-100...`; бот подбирает рабочий вариант при старте.
- RabbitMQ-воркеры удалены — обработка через ботов + API.
