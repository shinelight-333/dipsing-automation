"""Один запрос к OpenAI на весь отчёт с отклонениями."""

import json
import logging
import re
from pathlib import Path

import httpx

from sales import Report

LOG = logging.getLogger(__name__)
PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
MODEL = "gpt-5-mini"
MAX_MESSAGE = 4096
FALLBACK_NOTE = "* Совет по правилам без ИИ."
TOO_LONG = "Сводка не помещается в одно сообщение. Разделите CSV по товарам, сохранив все три дня."


def fallback(issues: dict[str, str]) -> str:
    steps = []
    if "empty" in issues or "low" in issues:
        steps.append("срок ближайшей поставки")
    if "ads" in issues:
        steps.append("ставки и целевую ДРР")
    if "no_revenue" in issues:
        steps.append("расходы кампании и учёт выручки")
    if "drop" in issues:
        steps.append("цену и трафик карточки" if "empty" in issues
                     else "наличие, цену и трафик карточки")
    return "Проверьте " + ", ".join(steps) + "."


def log_usage(usage: dict | None) -> None:
    if not usage:
        LOG.info("OpenAI не вернул данные о расходе.")
        return
    inputs = usage["input_tokens"]
    cached = (usage.get("input_tokens_details") or {}).get("cached_tokens", 0)
    outputs = usage["output_tokens"]
    # Стандартный тариф GPT-5 mini за 1 млн токенов. Это оценка, а не счёт.
    cost = ((inputs - cached) * 0.25 + cached * 0.025 + outputs * 2) / 1_000_000
    LOG.info("%s: вход %d, из кеша %d, выход %d, оценка $%.8f",
             MODEL, inputs, cached, outputs, cost)


async def recommend(groups: dict, api_key: str) -> dict[str, str]:
    schema = {
        "type": "object",
        "properties": {key: {"type": "string"} for key in groups},
        "required": list(groups),
        "additionalProperties": False,
    }
    payload = {
        "model": MODEL,
        "store": False,
        "reasoning": {"effort": "low"},
        "instructions": PROMPT,
        "input": json.dumps(groups, ensure_ascii=False),
        "text": {"format": {"type": "json_schema", "name": "actions",
                            "strict": True, "schema": schema}},
        "max_output_tokens": 4096,
    }
    async with httpx.AsyncClient(timeout=45) as client:
        response = await client.post(
            "https://api.openai.com/v1/responses",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        response.raise_for_status()
        body = response.json()
    log_usage(body.get("usage"))
    if body.get("status") != "completed":
        raise ValueError("Incomplete response")
    for item in body["output"]:
        if item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    actions = json.loads(part["text"])
                    if isinstance(actions, dict) and actions.keys() == groups.keys():
                        return actions
    raise ValueError("Missing or mismatched actions")


def valid_action(text: str, issues: dict) -> bool:
    if not isinstance(text, str) or len(text) > 120 or not re.fullmatch(
        r"(?:Проверьте|Сверьте|Сравните|Уточните) [А-Яа-яЁё ,«»\-–—]+\.", text
    ):
        return False
    # Отсекаем перепутанные товары и советы, пропускающие один из сигналов.
    keywords = {
        "drop": ("цен", "трафик"),
        "ads": ("став", "дрр"),
        "no_revenue": ("расход", "выруч"),
        "empty": ("постав",),
        "low": ("постав",),
    }
    return all(word in text.lower() for key in issues for word in keywords[key])


def render(report: Report, actions: dict) -> str:
    lines = [f"Сводка за {report.day:%d.%m.%Y}"]
    used_rules = False
    for i, (sku, issues) in enumerate(report.issues.items()):
        action = actions.get(f"item_{i}")
        if not valid_action(action, issues):
            used_rules = True
            action = "* " + fallback(issues)
        lines.append(f"• {sku} — {', '.join(issues.values())}.\n{action}")
    if used_rules:
        lines.append(FALLBACK_NOTE)
    return "\n\n".join(lines)


def fits(message: str) -> bool:
    return len(message.encode("utf-16-le")) // 2 <= MAX_MESSAGE


async def summarize(report: Report, api_key: str) -> str:
    if not report.issues:
        n = report.count
        noun = "товаров"
        if not 11 <= n % 100 <= 14:
            if n % 10 == 1:
                noun = "товар"
            elif 2 <= n % 10 <= 4:
                noun = "товара"
        LOG.info("Отклонений нет, OpenAI не вызывался.")
        return f"Проверено {n} {noun}. Отклонений по заданным правилам не обнаружено"

    backup = render(report, {})
    if not fits(backup):
        return TOO_LONG
    # Артикулы и прочие пользовательские поля остаются в Python.
    groups = {f"item_{i}": issues for i, issues in enumerate(report.issues.values())}
    try:
        actions = await recommend(groups, api_key)
    except httpx.HTTPStatusError as exc:
        LOG.warning("OpenAI HTTP %d. Использованы правила.", exc.response.status_code)
        return backup
    except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError) as exc:
        LOG.warning("Ошибка OpenAI (%s). Использованы правила.", type(exc).__name__)
        return backup
    message = render(report, actions)
    return message if fits(message) else backup
