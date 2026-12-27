import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from telegram import Bot, Update
from telegram.error import TelegramError

from bot import handle, main
from sales import MAX_BYTES, analyze
from summary import FALLBACK_NOTE, MAX_MESSAGE, PROMPT, TOO_LONG, fits, render
from test_sales import HEADER, SAMPLE, rows


def incoming(data):
    remote = SimpleNamespace(download_as_bytearray=AsyncMock(return_value=bytearray(data)))
    doc = SimpleNamespace(file_name="sales.CSV", file_size=len(data),
                          get_file=AsyncMock(return_value=remote))
    message = SimpleNamespace(document=doc, reply_text=AsyncMock())
    return SimpleNamespace(message=message)


def response(actions):
    return {
        "choices": [{"message": {"content": json.dumps(actions)}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10},
    }


def long_report(width=40):
    return (HEADER + "".join(rows(sku=str(i).zfill(width), last="6,100,20,1")
                             for i in range(15))).encode()


class BotTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx = SimpleNamespace(bot_data={})
        mock = patch("summary.load_model")
        self.loader = mock.start()
        self.generate = self.loader.return_value.create_chat_completion
        self.addCleanup(mock.stop)

    def test_only_telegram_token_required(self):
        with patch.dict("os.environ", {"TELEGRAM_BOT_TOKEN": "dummy"}, clear=True), \
                patch("bot.Application.builder") as builder:
            main()
            builder.return_value.token.assert_called_once_with("dummy")
            app = builder.return_value.token.return_value.post_init.return_value.build.return_value
            app.run_polling.assert_called_once_with(allowed_updates=["message"])

    async def reply(self, update):
        await handle(update, self.ctx)
        update.message.reply_text.assert_awaited_once()
        return update.message.reply_text.await_args.args[0]

    async def test_sample(self):
        actions = {
            "item_2": "Сверьте ставки и допустимую ДРР.",
            "item_0": "Уточните срок ближайшей поставки.",
            "item_1": "Проверьте наличие, цену и трафик карточки.",
        }
        self.generate.return_value = response(actions)
        with self.assertLogs("summary", "INFO") as logs:
            text = await self.reply(incoming(SAMPLE))
        self.assertIn("100 входных и 10 выходных", str(logs.output))
        self.generate.assert_called_once()
        body = self.generate.call_args.kwargs
        self.assertEqual(body["messages"][0]["content"], PROMPT)
        prompt_data = body["messages"][1]["content"]
        self.assertEqual(prompt_data.splitlines(), ["item_0: low", "item_1: drop", "item_2: ads"])
        self.assertEqual(body["response_format"]["schema"]["required"], sorted(actions))
        self.assertEqual(text.count("•"), 3)
        self.assertIn("03.12.2026", text)
        self.assertNotIn(FALLBACK_NOTE, text)
        for i, sku in enumerate(("LAMP-01", "TOWEL-03", "PILLOW-06")):
            self.assertNotIn(sku, prompt_data)
            item = text.split("•")[i+1]
            self.assertIn(sku, item)
            self.assertIn(actions[f"item_{i}"], item)

    async def test_multiple_signals_one_action(self):
        action = "Уточните срок поставки, проверьте наличие, цену, трафик, ставки и ДРР."
        self.generate.return_value = response({"item_0": action})
        text = await self.reply(incoming((HEADER + rows(last="6,100,20,1")).encode()))
        self.assertEqual(text.count("•"), 1)
        for part in ("40%", "20%", "запас", action):
            self.assertIn(part, text)

    async def test_reject_unrelated_or_extra_instructions(self):
        for unsafe in ("Сверьте поставку и ДРР.",
                       "Проверьте ставку и ДРР, срочно остановите рекламу.",
                       "Сверьте ставки и целевую ДРР, повысьте цену."):
            with self.subTest(advice=unsafe):
                self.generate.return_value = response({
                    "item_0": "Уточните срок поставки.",
                    "item_1": "Проверьте наличие, цену и трафик карточки.",
                    "item_2": unsafe,
                })
                text = await self.reply(incoming(SAMPLE))
                self.assertNotIn(unsafe, text)
                self.assertIn("* Проверьте ставки и целевую ДРР.", text)
                self.assertEqual(text.count("* "), 2)  # Один совет и пояснение.
                self.assertIn(FALLBACK_NOTE, text)

    async def test_advice_must_cover_all_signals(self):
        data = (HEADER + rows(last="0,0,120,0")).encode()
        good = ("Проверьте расходы на рекламу и учёт выручки, уточните срок поставки, "
                "проверьте цену и трафик карточки.")
        self.generate.return_value = response({"item_0": good})
        self.assertIn(good, await self.reply(incoming(data)))
        for advice in ("Уточните срок поставки, проверьте цену и трафик карточки.",
                       good.replace("цену", "наличие, цену")):
            with self.subTest(advice=advice):
                self.generate.return_value = response({"item_0": advice})
                text = await self.reply(incoming(data))
                self.assertIn(FALLBACK_NOTE, text)
                self.assertNotIn("наличие", text)
                self.assertIn("учёт выручки", text)

    async def test_no_signals(self):
        for count, noun in [(1, "товар"), (2, "товара"), (15, "товаров")]:
            data = HEADER + "".join(rows(sku=str(i)) for i in range(count))
            text = await self.reply(incoming(data.encode()))
            self.assertEqual(text, f"Проверено {count} {noun}. Отклонений по заданным правилам не обнаружено")
        self.loader.assert_not_called()

    async def test_telegram_chat_and_document(self):
        bot = Mock(spec=Bot)
        bot.get_file.return_value.download_as_bytearray = AsyncMock(
            return_value=bytearray((HEADER + rows()).encode()))
        update = Update.de_json({"update_id": 1, "message": {
            "message_id": 2, "date": 1700000000,
            "chat": {"id": 123, "type": "private"},
            "from": {"id": 123, "is_bot": False, "first_name": "Test"},
            "document": {"file_id": "file", "file_unique_id": "unique",
                         "file_name": "sales.csv"},
        }}, bot)
        self.ctx.bot_data["allowed_user"] = "321"
        await handle(update, self.ctx)
        bot.get_file.assert_not_awaited()
        self.ctx.bot_data["allowed_user"] = "123"
        await handle(update, self.ctx)
        bot.get_file.assert_awaited_once()
        bot.send_message.assert_awaited_once()
        self.assertEqual(bot.send_message.await_args.kwargs["chat_id"], 123)
        self.loader.assert_not_called()

    async def test_invalid_uploads(self):
        self.assertIn("заголовки", await self.reply(incoming(b"date")))
        update = incoming(SAMPLE)
        update.message.document.file_name = "sales.xlsx"
        self.assertIn(".csv", await self.reply(update))
        update = incoming(SAMPLE)
        update.message.document.file_size = MAX_BYTES + 1
        self.assertIn("1 МБ", await self.reply(update))
        update.message.document.get_file.assert_not_awaited()
        update = incoming(SAMPLE)
        update.message.document.get_file.side_effect = TelegramError("unavailable")
        self.assertIn("скачать", await self.reply(update))
        self.loader.assert_not_called()

    async def test_broken_or_unreliable_ai(self):
        data = (HEADER + rows(last="10,100,20,90")).encode()
        self.generate.side_effect = [
            RuntimeError("model error"), response({}), response({"item_0": "Убыток 50%."}),
            response({"item_0": "Проверьте срок поставки."}),
            {"choices": [{"message": {"content": "{"}}], "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
        ]
        with self.assertLogs("summary", "WARNING"):
            for _ in range(5):
                text = await self.reply(incoming(data))
                self.assertIn("ДРР 20%", text)
                self.assertIn("Проверьте ставки", text)
                self.assertIn(FALLBACK_NOTE, text)
                self.assertNotIn("50%", text)

    async def test_missing_model(self):
        self.loader.side_effect = FileNotFoundError("missing")
        with self.assertLogs("summary", "WARNING"):
            text = await self.reply(incoming(SAMPLE))
        self.assertIn(FALLBACK_NOTE, text)
        self.assertEqual(text.count("•"), 3)
        self.assertIn("Проверьте срок ближайшей поставки.", text)

    async def test_short_model_advice_fits_when_full_backup_does_not(self):
        data = long_report()
        self.assertFalse(fits(render(analyze(data), {})))
        action = "Проверьте срок поставки, наличие, цену, трафик, ставки и ДРР."
        self.generate.return_value = response({f"item_{i}": action for i in range(15)})
        text = await self.reply(incoming(data))
        self.generate.assert_called_once()
        self.assertTrue(fits(text))
        self.assertEqual(text.count(action), 15)
        self.assertNotIn(FALLBACK_NOTE, text)

    async def test_compact_backup_preserves_every_sku_and_signal(self):
        self.loader.side_effect = FileNotFoundError("missing")
        with self.assertLogs("summary", "WARNING"):
            text = await self.reply(incoming(long_report()))
        self.assertTrue(fits(text))
        self.assertIn(FALLBACK_NOTE, text)
        items = text.split("•")[1:]
        self.assertEqual(len(items), 15)
        for i, item in enumerate(items):
            for part in (str(i).zfill(40), "40%", "ДРР 20%", "запас", "* ",
                         "поставк", "цену", "ставки"):
                self.assertIn(part, item)

    async def test_oversize_model_reply_uses_fitting_backup(self):
        action = ("Уточните срок ближайшей поставки, проверьте наличие, цену и трафик "
                  "карточки, сверьте ставки и допустимую ДРР товара.")
        self.generate.return_value = response({f"item_{i}": action for i in range(15)})
        data = long_report(width=35)
        report = analyze(data)
        self.assertTrue(fits(render(report, {})))
        self.assertFalse(fits(render(report, {f"item_{i}": action for i in range(15)})))
        self.assertEqual(await self.reply(incoming(data)), render(report, {}))

    async def test_only_mixed_compact_reply_fits(self):
        data = long_report(width=68)
        report = analyze(data)
        short = "Проверьте срок поставки, наличие, цену, трафик, ставки и ДРР."
        actions = {f"item_{i}": short for i in range(14)}
        actions["item_14"] = "Уточните срок поставки."
        self.assertFalse(fits(render(report, actions)))
        self.assertFalse(fits(render(report, {}, compact=True)))
        self.generate.return_value = response(actions)
        text = await self.reply(incoming(data))
        self.assertTrue(fits(text))
        self.assertEqual(text.count(short), 14)
        self.assertEqual(text.count("•"), 15)
        self.assertIn(FALLBACK_NOTE, text)

    async def test_no_truncation_when_even_compact_backup_is_too_long(self):
        data = long_report(width=80)
        self.loader.side_effect = FileNotFoundError("missing")
        with self.assertLogs("summary", "WARNING"):
            self.assertEqual(await self.reply(incoming(data)), TOO_LONG)

    def test_utf16_message_boundary(self):
        self.assertTrue(fits("я" * (MAX_MESSAGE - 2) + "📦"))
        self.assertFalse(fits("я" * (MAX_MESSAGE - 1) + "📦"))

    async def test_oversize_summary(self):
        data = HEADER + "".join(rows(sku=str(i), last="6,100,20,0") for i in range(60))
        self.assertEqual(await self.reply(incoming(data.encode())), TOO_LONG)
        self.loader.assert_not_called()
