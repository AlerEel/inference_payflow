import asyncio
import html
import logging
import os
import re
import uuid
from datetime import datetime

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.filters import Command
from aiogram.fsm.storage.memory import MemoryStorage
from aiogram.types import (
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from dotenv import load_dotenv

from config import DEPT_KEY_TO_RU

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CLIENT_BOT_TOKEN = os.getenv("PATFLOW_FORYOU_BOT")
ROUTING_API_URL = os.getenv("ROUTING_API_URL", "http://localhost:8000/api/route")
API_BASE = ROUTING_API_URL.rsplit("/route", 1)[0]
REQUESTS_API_URL = os.getenv("REQUESTS_API_URL", f"{API_BASE}/requests")

DEPTS = {
    "support":   {"token": os.getenv("PAYFLOW_SUPPORT_BOT"),   "chat_id": os.getenv("PAYFLOW_SUPPORT_CHAT"),   "name": "Техподдержка"},
    "sales":     {"token": os.getenv("PAYFLOW_SALES_BOT"),     "chat_id": os.getenv("PAYFLOW_SALES_CHAT"),     "name": "Продажи"},
    "client":    {"token": os.getenv("PAYFLOW_ORK_BOT"),       "chat_id": os.getenv("PAYFLOW_ORK_CHAT"),       "name": "Работа с клиентами"},
    "analytics": {"token": os.getenv("PAYFLOW_ANALITICS_BOT"), "chat_id": os.getenv("PAYFLOW_ANALITICS_CHAT"), "name": "Аналитика"},
    "debt":      {"token": os.getenv("PAYFLOW_DEBT_BOT"),      "chat_id": os.getenv("PAYFLOW_DEBT_CHAT"),      "name": "Задолженность"},
}


def chat_id_candidates(raw: str | int | None) -> list[int]:
    if raw is None:
        return []
    try:
        chat_id = int(raw)
    except (TypeError, ValueError):
        return []
    cid = str(chat_id)
    candidates = [chat_id]
    if cid.startswith("-") and not cid.startswith("-100"):
        candidates.append(int("-100" + cid[1:]))
    elif cid.startswith("-100"):
        short = int("-" + cid[4:])
        if short not in candidates:
            candidates.append(short)
    return candidates


for k, v in DEPTS.items():
    v["chat_id_raw"] = v["chat_id"]
    v["chat_id"] = None
    if not chat_id_candidates(v["chat_id_raw"]):
        logger.error("Не задан или неверный chat_id для %s", k)

bots: dict[str, Bot] = {}
context: dict[int, dict] = {}
pending_requests: dict[str, dict] = {}

PRIORITY_ICON = {
    "P1-Критичный": "🔴",
    "P2-Высокий": "🟠",
    "P3-Средний": "🟡",
    "P4-Низкий": "🟢",
}


async def get_route(text: str) -> dict | None:
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(ROUTING_API_URL, json={"query": text})
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.error("Routing API error: %s", e)
        return None


async def save_request_to_db(pending: dict, dept_key: str) -> str | None:
    dept_name = DEPT_KEY_TO_RU.get(dept_key, dept_key)
    route = pending["route_data"]
    payload = {
        "query": pending["text"],
        "client_id": pending["client_id"],
        "client_name": pending["client_name"],
        "department_key": dept_key,
        "department_name": dept_name,
        "priority": route.get("priority", "P3-Средний"),
        "task_type": route.get("task_type", "auto_routed"),
        "confidence": route.get("confidence", 0),
        "resolution_hours": route.get("resolution_hours"),
        "status": "accepted",
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(REQUESTS_API_URL, json=payload)
            resp.raise_for_status()
            return resp.json().get("request_id")
    except Exception as e:
        logger.error("Ошибка записи в БД: %s", e)
        return None


async def set_request_status(request_id: str | None, status: str) -> None:
    if not request_id:
        return
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.patch(
                f"{REQUESTS_API_URL}/{request_id}/status",
                json={"status": status},
            )
            resp.raise_for_status()
    except Exception as e:
        logger.error("Не удалось обновить статус %s: %s", request_id, e)


def sanitize_telegram_text(text: str) -> str:
    if not text:
        return ""
    plain = re.sub(r"<[^>]+>", " ", text)
    plain = re.sub(r"\s+", " ", plain).strip()
    return html.escape(plain)


def format_resolution(resolution) -> str:
    if resolution is None:
        return "уточняется"
    try:
        res_val = float(resolution)
        return f"{int(res_val)} ч" if res_val == int(res_val) else f"{res_val} ч"
    except (ValueError, TypeError):
        return "уточняется"


def new_pending_id() -> str:
    return uuid.uuid4().hex[:8]


def action_keyboard(pending_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="✅ Принять в работу", callback_data=f"acc:{pending_id}")],
        [InlineKeyboardButton(text="↪️ Перенаправить в...", callback_data=f"redir:{pending_id}")],
    ])


def redirect_keyboard(pending_id: str, exclude_dept: str) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(text=cfg["name"], callback_data=f"to:{pending_id}:{key}")]
        for key, cfg in DEPTS.items()
        if key != exclude_dept
    ]
    rows.append([InlineKeyboardButton(text="« Назад", callback_data=f"back:{pending_id}")])
    return InlineKeyboardMarkup(inline_keyboard=rows)


def format_dept_message(
    client: dict,
    text: str,
    route_data: dict,
    *,
    suggested_dept_key: str,
    header_note: str = "",
    request_id: str | None = None,
) -> str:
    dept_name = sanitize_telegram_text(
        route_data.get("department_name") or DEPT_KEY_TO_RU.get(suggested_dept_key, suggested_dept_key)
    )
    priority = sanitize_telegram_text(route_data.get("priority", "P3-Средний"))
    confidence = route_data.get("confidence", 0)
    task_type = sanitize_telegram_text(route_data.get("task_type", "auto_routed"))
    priority_icon = PRIORITY_ICON.get(route_data.get("priority", "P3-Средний"), "⚪")
    client_name = sanitize_telegram_text(client["full_name"])
    safe_text = sanitize_telegram_text(text)
    note = f"{header_note}\n" if header_note else ""
    ticket_line = f"🎫 Тикет: <code>{request_id}</code>\n" if request_id else "⏳ <i>Ожидает принятия в работу</i>\n"

    return (
        f"{priority_icon} <b>Новое обращение</b> [{priority}]\n"
        f"{note}"
        f"{ticket_line}"
        f"👤 Клиент: <code>{client['id']}</code> ({client_name})\n"
        f"🏢 Авто-отдел: {dept_name}\n"
        f"⏱ Срок решения: {format_resolution(route_data.get('resolution_hours'))}\n"
        f"🎯 Задача: {task_type}\n"
        f"🔍 Уверенность: {confidence * 100:.0f}%\n"
        f"⏰ Время: {datetime.now().strftime('%H:%M %d.%m.%Y')}\n"
        f"──────────────\n"
        f"{safe_text}\n"
        f"──────────────\n"
        f"<i>После принятия: /reply {client['id']} ваш текст</i>"
    )


async def send_to_dept(
    dept_key: str,
    pending_id: str,
    *,
    header_note: str = "",
) -> bool:
    pending = pending_requests.get(pending_id)
    if not pending:
        return False

    dept_cfg = DEPTS.get(dept_key)
    dept_bot = bots.get(dept_key)
    chat_id = dept_cfg.get("chat_id") if dept_cfg else None
    if not dept_bot or not chat_id:
        return False

    client_info = {"id": pending["client_id"], "full_name": pending["client_name"]}
    text = format_dept_message(
        client_info,
        pending["text"],
        pending["route_data"],
        suggested_dept_key=pending["route_data"].get("department", dept_key),
        header_note=header_note,
    )
    await dept_bot.send_message(chat_id, text, reply_markup=action_keyboard(pending_id))
    pending["current_dept"] = dept_key
    return True


async def handle_accept(callback: CallbackQuery, dept_key: str) -> None:
    pending_id = callback.data.split(":", 1)[1]
    pending = pending_requests.get(pending_id)
    if not pending:
        await callback.answer("Обращение устарело", show_alert=True)
        return
    if pending.get("accepted"):
        await callback.answer("Уже принято", show_alert=True)
        return

    request_id = await save_request_to_db(pending, dept_key)
    if not request_id:
        await callback.answer("Ошибка записи в БД", show_alert=True)
        return

    pending["accepted"] = True
    pending["request_id"] = request_id
    worker = callback.from_user.full_name or "сотрудник"
    dept_name = DEPTS[dept_key]["name"]

    client_info = {"id": pending["client_id"], "full_name": pending["client_name"]}
    updated = format_dept_message(
        client_info,
        pending["text"],
        pending["route_data"],
        suggested_dept_key=dept_key,
        header_note=f"✅ <b>Принято в работу</b> — {sanitize_telegram_text(worker)}",
        request_id=request_id,
    )
    await callback.message.edit_text(updated, reply_markup=None)

    context[pending["client_id"]] = {
        "dept": dept_key,
        "priority": pending["route_data"].get("priority"),
        "task_type": pending["route_data"].get("task_type"),
        "request_id": request_id,
        "timestamp": datetime.now().isoformat(),
        "last_msg_id": pending.get("client_msg_id"),
    }

    client_bot = bots.get("client")
    if client_bot:
        priority = pending["route_data"].get("priority", "P3-Средний")
        icon = PRIORITY_ICON.get(priority, "⚪")
        await client_bot.send_message(
            pending["client_id"],
            f"{icon} ✅ Обращение принято в работу отделом «{dept_name}»\n"
            f"🎫 Тикет: <code>{request_id}</code>\n"
            f"Специалист свяжется с вами в ближайшее время.",
        )

    await callback.answer(f"Принято. Тикет {request_id}")
    logger.info("Принято %s → %s (%s)", pending_id, request_id, dept_key)


async def handle_redirect_select(callback: CallbackQuery, dept_key: str) -> None:
    parts = callback.data.split(":")
    if len(parts) != 3:
        await callback.answer("Ошибка данных")
        return

    _, pending_id, target_dept = parts
    pending = pending_requests.get(pending_id)
    if not pending or pending.get("accepted"):
        await callback.answer("Обращение недоступно", show_alert=True)
        return

    target_name = DEPTS[target_dept]["name"]
    if not await send_to_dept(
        target_dept,
        pending_id,
        header_note=f"↪️ <b>Перенаправлено</b> из «{DEPTS[dept_key]['name']}»",
    ):
        await callback.answer(f"Чат «{target_name}» недоступен", show_alert=True)
        return

    body = callback.message.html_text or callback.message.text or ""
    await callback.message.edit_text(
        body + f"\n\n↪️ Перенаправлено в «{sanitize_telegram_text(target_name)}»",
        reply_markup=None,
        parse_mode=ParseMode.HTML,
    )
    await callback.answer(f"Отправлено в {target_name}")


def setup_client_bot() -> tuple[Dispatcher, Bot]:
    bot = Bot(token=CLIENT_BOT_TOKEN, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(storage=MemoryStorage())

    @dp.message(Command("start"))
    async def cmd_start(msg: Message):
        await msg.answer(
            "👋 Здравствуйте! Я бот поддержки ООО «ПлатФлоу».\n"
            "Опишите вашу проблему, и я направлю её в нужный отдел."
        )

    @dp.message(F.text)
    async def handle_client_message(msg: Message):
        route_data = await get_route(msg.text)
        dept_key = route_data.get("department") if route_data else None

        if not dept_key or dept_key not in DEPTS:
            return await msg.answer("⚠️ Не удалось определить отдел. Попробуйте переформулировать запрос.")

        dept_cfg = DEPTS[dept_key]
        if not bots.get(dept_key) or not dept_cfg.get("chat_id"):
            return await msg.answer(f"⚠️ Отдел «{dept_cfg['name']}» временно недоступен.")

        pending_id = new_pending_id()
        pending_requests[pending_id] = {
            "client_id": msg.from_user.id,
            "client_name": msg.from_user.full_name,
            "text": msg.text,
            "route_data": route_data,
            "client_msg_id": msg.message_id,
            "accepted": False,
        }

        if not await send_to_dept(dept_key, pending_id):
            pending_requests.pop(pending_id, None)
            return await msg.answer(f"⚠️ Не удалось отправить в «{dept_cfg['name']}».")

        priority = route_data.get("priority", "P3-Средний")
        icon = PRIORITY_ICON.get(priority, "⚪")
        await msg.answer(
            f"{icon} 📨 Обращение направлено в отдел «{dept_cfg['name']}»\n"
            f"⚡ Приоритет: {priority}\n"
            f"⏳ Ожидайте подтверждения от специалиста."
        )

    @dp.message(Command("status"))
    async def cmd_status(msg: Message):
        ctx = context.get(msg.from_user.id)
        if not ctx:
            return await msg.answer("У вас нет принятых обращений.")
        dept_name = DEPTS[ctx["dept"]]["name"]
        ticket = f"• Тикет: {ctx['request_id']}\n" if ctx.get("request_id") else ""
        await msg.answer(
            f"📋 Статус:\n"
            f"{ticket}"
            f"• Отдел: {dept_name}\n"
            f"• Приоритет: {ctx.get('priority', '—')}\n"
            f"• Время: {ctx['timestamp'][:16]}"
        )

    return dp, bot


def setup_dept_bot(key: str, cfg: dict) -> tuple[Dispatcher, Bot]:
    bot = Bot(token=cfg["token"], default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher(storage=MemoryStorage())

    @dp.message(Command("start"))
    async def cmd_start(msg: Message):
        await msg.answer(
            f"🤖 Бот отдела «{cfg['name']}» готов к работе.\n"
            f"Ответ клиенту: <code>/reply 123456789 ваш текст</code>\n"
            f"ID чата для .env: /chatid"
        )

    @dp.message(Command("chatid"))
    async def cmd_chatid(msg: Message):
        await msg.answer(
            f"📌 ID этого чата:\n<code>{msg.chat.id}</code>\n\n"
            f"Для .env (отдел «{cfg['name']}»):\n"
            f"<code>{msg.chat.id}</code>"
        )

    @dp.callback_query(F.data.startswith("acc:"))
    async def on_accept(callback: CallbackQuery):
        await handle_accept(callback, key)

    @dp.callback_query(F.data.startswith("redir:"))
    async def on_redirect_menu(callback: CallbackQuery):
        pending_id = callback.data.split(":", 1)[1]
        if pending_id not in pending_requests:
            await callback.answer("Обращение устарело", show_alert=True)
            return
        await callback.message.edit_reply_markup(reply_markup=redirect_keyboard(pending_id, key))
        await callback.answer("Выберите отдел")

    @dp.callback_query(F.data.startswith("back:"))
    async def on_redirect_back(callback: CallbackQuery):
        pending_id = callback.data.split(":", 1)[1]
        await callback.message.edit_reply_markup(reply_markup=action_keyboard(pending_id))
        await callback.answer()

    @dp.callback_query(F.data.startswith("to:"))
    async def on_redirect_to(callback: CallbackQuery):
        await handle_redirect_select(callback, key)

    @dp.message(F.text.startswith("/reply "))
    async def handle_reply(msg: Message):
        try:
            parts = msg.text.split(maxsplit=2)
            if len(parts) < 3:
                return await msg.answer("❌ Формат: <code>/reply ID_клиента текст ответа</code>")

            _, client_id_str, reply_text = parts
            client_id = int(client_id_str)

            if client_id not in context:
                return await msg.answer(f"⚠️ Клиент #{client_id} не найден в принятых обращениях.")

            client_bot = bots.get("client")
            if not client_bot:
                return await msg.answer("⚠️ Клиентский бот недоступен.")

            await client_bot.send_message(
                client_id,
                f"📨 <b>Ответ от отдела «{cfg['name']}»:</b>\n{sanitize_telegram_text(reply_text)}",
                reply_to_message_id=context[client_id].get("last_msg_id"),
            )
            await set_request_status(context[client_id].get("request_id"), "replied")
            await msg.answer(f"✅ Ответ отправлен клиенту #{client_id}")

        except ValueError:
            await msg.answer("❌ Неверный ID клиента.")
        except Exception as e:
            logger.error("Reply error: %s", e)
            await msg.answer("⚠️ Ошибка отправки.")

    return dp, bot


async def resolve_dept_chats() -> None:
    logger.info("Проверка доступа к чатам отделов...")
    for key, cfg in DEPTS.items():
        bot = bots.get(key)
        candidates = chat_id_candidates(cfg.get("chat_id_raw"))
        if not bot or not candidates:
            logger.warning("⚠️ %s: бот или chat_id не настроен", cfg["name"])
            continue

        resolved = None
        for cid in candidates:
            try:
                chat = await bot.get_chat(cid)
                resolved = cid
                logger.info(
                    "✅ %s: чат доступен (%s, id=%s)",
                    cfg["name"], chat.title or "—", cid,
                )
                break
            except Exception:
                pass

        if resolved is not None:
            cfg["chat_id"] = resolved
        else:
            logger.error("❌ %s: чат недоступен (%s)", cfg["name"], candidates)


async def main():
    if not CLIENT_BOT_TOKEN:
        logger.error("❌ Не задан PATFLOW_FORYOU_BOT")
        return

    dp_client, bot_client = setup_client_bot()
    bots["client"] = bot_client
    tasks = [dp_client.start_polling(bot_client)]
    logger.info("✅ Клиентский бот запущен")

    for key, cfg in DEPTS.items():
        token = cfg.get("token")
        if not token or ":" not in token:
            logger.warning("⚠️ Пропущен отдел «%s»: токен отсутствует", cfg["name"])
            continue
        try:
            dp_dept, bot_dept = setup_dept_bot(key, cfg)
            bots[key] = bot_dept
            tasks.append(dp_dept.start_polling(bot_dept))
            logger.info("✅ Бот отдела «%s» запущен", cfg["name"])
        except Exception as e:
            logger.error("❌ Ошибка инициализации бота «%s»: %s", cfg["name"], e)

    await resolve_dept_chats()
    logger.info("🚀 Все боты запущены. Ожидание сообщений...")
    await asyncio.gather(*tasks)


if __name__ == "__main__":
    asyncio.run(main())
