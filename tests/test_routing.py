"""
Проверка маршрутизации по набору тестовых сообщений.

Использование:
    python tests/test_routing.py
    python tests/test_routing.py --url http://localhost:8000/api/route
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
MESSAGES_FILE = Path(__file__).resolve().parent / "test_messages.json"
DEFAULT_URL = "http://localhost:8000/api/route"


def load_cases() -> list[dict]:
    return json.loads(MESSAGES_FILE.read_text(encoding="utf-8"))


def run_tests(api_url: str) -> int:
    cases = load_cases()
    passed = 0
    failed = 0

    print("=" * 70)
    print(f"Тест маршрутизации: {len(cases)} сообщений")
    print(f"API: {api_url}")
    print("=" * 70)

    with httpx.Client(timeout=60.0) as client:
        for case in cases:
            resp = client.post(api_url, json={"query": case["query"]})
            resp.raise_for_status()
            data = resp.json()

            got = data.get("department")
            expected = case["expected_department"]
            ok = got == expected
            rag_n = len(data.get("rag_context") or [])

            status = "OK" if ok else "FAIL"
            if ok:
                passed += 1
            else:
                failed += 1

            print(f"\n[{status}] {case['id']}")
            print(f"  Описание:  {case['description']}")
            print(f"  Ожидался:  {expected}")
            print(f"  Получен:   {got} ({data.get('department_name', '')})")
            print(f"  Приоритет: {data.get('priority')} | Уверенность: {data.get('confidence')}")
            print(f"  RAG:       {rag_n} документ(ов)")
            if rag_n:
                hit = data["rag_context"][0]
                print(f"  Top RAG:   [{hit.get('department')}/{hit.get('doc_type')}] {hit.get('snippet', '')[:80]}...")

    print("\n" + "=" * 70)
    print(f"Итого: {passed} OK, {failed} FAIL из {len(cases)}")
    print("=" * 70)
    return 0 if failed == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()

    if not MESSAGES_FILE.exists():
        print(f"❌ Не найден файл: {MESSAGES_FILE}", file=sys.stderr)
        sys.exit(1)

    try:
        sys.exit(run_tests(args.url))
    except httpx.ConnectError:
        print("❌ API недоступен. Запустите: python api_server.py", file=sys.stderr)
        sys.exit(2)
    except httpx.HTTPStatusError as e:
        print(f"❌ HTTP {e.response.status_code}: {e.response.text[:200]}", file=sys.stderr)
        sys.exit(3)


if __name__ == "__main__":
    main()
