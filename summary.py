"""Локальная сводка через llama.cpp. Запуск без Telegram — python summary.py."""

import json
import logging
import re
import sys
from functools import cache
from itertools import permutations
from pathlib import Path
from time import perf_counter

from download_model import MODEL
from sales import CsvError, Report, analyze

LOG = logging.getLogger(__name__)
PROMPT = Path(__file__).with_name("prompt.txt").read_text(encoding="utf-8")
MAX_MESSAGE = 4096
FALLBACK_NOTE = "* Совет по правилам без ИИ."
TOO_LONG = "Сводка не помещается в одно сообщение. Разделите CSV по товарам, сохранив все три дня."


def fallback(issues: dict[str, str], *, compact: bool = False) -> str:
    steps = []
    if "empty" in issues or "low" in issues:
        steps.append("срок поставки" if compact else "срок ближайшей поставки")
    if "ads" in issues:
        steps.append("ставки и ДРР" if compact else "ставки и целевую ДРР")
    if "no_revenue" in issues:
        steps.append("расходы и выручку" if compact else "расходы кампании и учёт выручки")
    if "drop" in issues:
        checks = "цену и трафик" if "empty" in issues else "наличие, цену и трафик"
        steps.append(checks if compact else checks + " карточки")
    return "Проверьте " + ", ".join(steps) + "."


@cache
def load_model():
    if not MODEL.is_file():
        raise FileNotFoundError("Запустите download_model.py")
    # Импорт и загрузка весов только при первом отчёте с отклонениями.
    from llama_cpp import Llama

    return Llama(model_path=str(MODEL), n_ctx=4096, n_threads=4, n_threads_batch=4,
                 n_gpu_layers=0, chat_format="chatml", verbose=False)


def recommend(groups: dict) -> dict[str, str]:
    started = perf_counter()
    model = load_model()
    schema = {
        "type": "object",
        "properties": {key: {"type": "string"} for key in groups},
        "required": list(groups),
        "additionalProperties": False,
    }
    result = model.create_chat_completion(
        messages=[
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": "\n".join(
                f"{key}: {', '.join(issues)}" for key, issues in groups.items()
            )},
        ],
        response_format={"type": "json_object", "schema": schema},
        temperature=0,
        max_tokens=min(100 * len(groups) + 32, 1800),
    )
    LOG.info("Qwen2.5 1.5B · %.2f с · %d входных и %d выходных токенов",
             perf_counter() - started, result["usage"]["prompt_tokens"],
             result["usage"]["completion_tokens"])
    actions = json.loads(result["choices"][0]["message"]["content"])
    if not isinstance(actions, dict) or actions.keys() != groups.keys():
        raise ValueError("Неверный список товаров")
    return actions


def valid_action(text: str | None, issues: dict) -> bool:
    if not isinstance(text, str) or len(text) > 120 or not issues:
        return False
    # У товара до трёх сигналов. Каждую проверку разрешаем ровно один раз,
    # в любом порядке, без произвольного текста до или после неё.
    stock = r"срок (?:ближайшей )?поставки"
    availability = "" if "empty" in issues else "наличие, "
    checks = {
        "low": stock,
        "empty": rf"(?:{stock}|возможность ускорить поставку)",
        "drop": availability + r"цену(?: и |, )трафик(?: карточки)?",
        "ads": r"ставки и (?:(?:допустимую|целевую) )?ДРР(?: товара)?",
        "no_revenue": r"расходы (?:кампании|на рекламу) и уч[её]т выручки",
    }
    verb = r"(?:Проверьте|Сверьте|Сравните|Уточните) "
    separator = rf", (?:{verb.lower()})?"
    return any(re.fullmatch(verb + separator.join(order) + r"\.", text)
               for order in permutations(checks[key] for key in issues))


def render(report: Report, actions: dict | None, *, compact: bool = False) -> str:
    """Без словаря советов считаем только обязательную часть сообщения."""
    lines = [f"Сводка за {report.day:%d.%m.%Y}"]
    used_rules = False
    for i, (sku, issues) in enumerate(report.issues.items()):
        facts = f"• {sku} — {', '.join(issues.values())}."
        if actions is None:
            lines.append(facts)
            continue
        action = actions.get(f"item_{i}")
        if not valid_action(action, issues):
            action = None
        if compact or action is None:
            alternative = "* " + fallback(issues, compact=compact)
            if action is None or len(alternative) < len(action):
                action = alternative
                used_rules = True
        lines.append(f"{facts}\n{action}")
    if used_rules:
        lines.append(FALLBACK_NOTE)
    return "\n\n".join(lines)


def fits(message: str) -> bool:
    return len(message.encode("utf-16-le")) // 2 <= MAX_MESSAGE


def summarize(report: Report) -> str:
    if not report.issues:
        n = report.count
        noun = "товаров"
        if not 11 <= n % 100 <= 14:
            if n % 10 == 1:
                noun = "товар"
            elif 2 <= n % 10 <= 4:
                noun = "товара"
        LOG.info("Отклонений нет, локальная модель не вызывалась.")
        return f"Проверено {n} {noun}. Отклонений по заданным правилам не обнаружено"

    # Если даже артикулы и расчёты не помещаются, модель уже не поможет.
    if not fits(render(report, None)):
        return TOO_LONG
    # Модель получает только коды сигналов. Ни артикулов, ни чисел из CSV.
    groups = {f"item_{i}": list(issues) for i, issues in enumerate(report.issues.values())}
    try:
        actions = recommend(groups)
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError, MemoryError) as exc:
        LOG.warning("Не удалось получить советы модели (%s). Использованы правила.", exc)
        actions = {}
    else:
        message = render(report, actions)
        if fits(message):
            return message

    backup = render(report, {})
    if fits(backup):
        return backup
    compact = render(report, actions, compact=True)
    return compact if fits(compact) else TOO_LONG


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "sales.csv"
    start = perf_counter()
    try:
        print(summarize(analyze(path.read_bytes())))
    except (OSError, CsvError) as error:
        raise SystemExit(str(error)) from None
    LOG.info("Время обработки CSV %.2f с", perf_counter() - start)
