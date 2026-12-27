"""Запуск из CMD командой python bot.py."""

import logging
import os
from time import perf_counter

from telegram import Update
from telegram.error import TelegramError
from telegram.ext import Application, ContextTypes, MessageHandler, filters

from sales import MAX_BYTES, CsvError, analyze
from summary import summarize

LOG = logging.getLogger(__name__)
HELP = ("Пришлите один файл .csv в UTF-8 до 1 МБ за три последовательных дня. "
        "Первая строка — date,sku,orders,revenue,ad_spend,stock. "
        "Для рекомендаций отклонения без артикулов отправляются в OpenAI.")


async def handle(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message:
        return
    owner = context.bot_data.get("allowed_user")
    if owner and (not message.from_user or str(message.from_user.id) != owner):
        return
    doc = message.document
    if not doc or not (doc.file_name or "").lower().endswith(".csv"):
        await message.reply_text(HELP)
        return
    started = perf_counter()
    try:
        if doc.file_size and doc.file_size > MAX_BYTES:
            raise CsvError("Пришлите CSV размером до 1 МБ.")
        remote = await doc.get_file()
        data = await remote.download_as_bytearray()
        report = analyze(data)
        answer = await summarize(report, context.bot_data["api_key"])
    except CsvError as exc:
        answer = str(exc)
    except TelegramError:
        answer = "Не удалось скачать CSV из Telegram. Пришлите файл повторно."
    await message.reply_text(answer)
    LOG.info("От получения документа до отправки ответа %.2f с", perf_counter() - started)


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Не записываем URL Telegram с токеном, содержимое CSV или данные чата.
    LOG.error("Ошибка обработки Telegram (%s)", type(context.error).__name__)


async def ready(app: Application) -> None:
    LOG.info("Бот @%s запущен. Для остановки нажмите Ctrl+C.", app.bot.username)
    if not app.bot_data["allowed_user"]:
        LOG.warning("TELEGRAM_USER_ID не задан. Бот принимает файлы от всех пользователей.")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for name in ("telegram", "httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.CRITICAL)

    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not token or not key:
        raise SystemExit("Задайте TELEGRAM_BOT_TOKEN и OPENAI_API_KEY в окружении.")
    try:
        app = Application.builder().token(token).post_init(ready).build()
        app.bot_data.update(api_key=key, allowed_user=os.getenv("TELEGRAM_USER_ID", "").strip())
        app.add_handler(MessageHandler(
            filters.UpdateType.MESSAGE & (filters.Document.ALL | filters.TEXT), handle
        ))
        app.add_error_handler(on_error)
        app.run_polling(allowed_updates=["message"])
    except TelegramError as exc:
        raise SystemExit(f"Не удалось запустить Telegram ({type(exc).__name__}). "
                         "Проверьте токен и подключение.") from None


if __name__ == "__main__":
    main()
