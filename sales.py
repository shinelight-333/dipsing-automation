"""Чтение учебного CSV и расчёты без сети и вызовов модели."""

import csv
import io
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

FIELDS = ("date", "sku", "orders", "revenue", "ad_spend", "stock")
MAX_BYTES = 1024 * 1024


class CsvError(ValueError):
    """Сообщение, которое можно показать отправителю файла."""


@dataclass(frozen=True)
class Sales:
    orders: int
    revenue: Decimal
    ad_spend: Decimal
    stock: int


@dataclass(frozen=True)
class Report:
    day: date
    count: int
    issues: dict[str, dict[str, str]]


def read_sales(data: bytes) -> dict[str, dict[date, Sales]]:
    if len(data) > MAX_BYTES:
        raise CsvError("Пришлите CSV размером до 1 МБ.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CsvError("Сохраните CSV в кодировке UTF-8.") from None

    history = {}
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        header = [s.strip() for s in next(reader, [])]
        if len(set(header)) != len(header) or not set(FIELDS).issubset(header):
            raise CsvError("Проверьте заголовки и разделитель. Нужны столбцы без повторов — "
                           + ",".join(FIELDS))
        for cells in reader:
            if not cells:
                continue
            where = f"Строка {reader.line_num}."
            if len(cells) != len(header):
                raise CsvError(f"{where} Проверьте число столбцов и запятые.")
            row = dict(zip(header, (cell.strip() for cell in cells)))
            for key in FIELDS:
                if not row[key]:
                    raise CsvError(f"{where} Заполните {key}.")
            try:
                day = date.fromisoformat(row["date"])
                if day.isoformat() != row["date"]:
                    raise ValueError
            except ValueError:
                raise CsvError(f"{where} Укажите дату в формате ГГГГ-ММ-ДД.") from None
            sku = row["sku"]
            if not sku.isprintable() or len(sku) > 80:
                raise CsvError(f"{where} Укажите SKU до 80 символов без переносов строк.")
            days = history.setdefault(sku, {})
            if day in days:
                raise CsvError(f"{where} Удалите повтор для {sku} за {day}.")
            for key in ("orders", "stock"):
                if not re.fullmatch(r"[0-9]{1,18}", row[key]):
                    raise CsvError(f"{where} {key} — целое число от нуля, до 18 цифр.")
            for key in ("revenue", "ad_spend"):
                if not re.fullmatch(r"[0-9]{1,18}(?:\.[0-9]{1,6})?", row[key]):
                    raise CsvError(f"{where} {key} — сумма от нуля, до 18 цифр перед "
                                   "точкой и до 6 после неё.")
            days[day] = Sales(int(row["orders"]), Decimal(row["revenue"]),
                              Decimal(row["ad_spend"]), int(row["stock"]))
    except csv.Error:
        raise CsvError(f"Строка {reader.line_num}. Проверьте кавычки и длину полей.") from None

    if not history:
        raise CsvError("Добавьте в CSV данные о продажах за три дня.")
    reference = next(iter(history.values())).keys()
    for sku, days in history.items():
        if len(days) != 3 or (max(days) - min(days)).days != 2 or days.keys() != reference:
            raise CsvError(f"Проверьте даты для {sku}. У всех товаров должны быть одни "
                           "и те же три последовательных дня, по одной строке на день.")
    return history


def number(value: Decimal) -> str:
    return format(value, ",f").replace(",", " ").replace(".", ",")


def ratio(value: Decimal, boundary: int, direction: str) -> str:
    rounded = round(value, 2)
    if rounded == boundary and value != boundary:
        return f"{direction}{boundary}"
    if rounded == 0 and value > 0:
        return "<0,01"
    return number(rounded.normalize())


def signals(first: Sales, second: Sales, last: Sales) -> dict[str, str]:
    result = {}
    prior = first.orders + second.orders
    # Сравниваем до округления. Равенство порогу не считается отклонением.
    if prior and 20 * last.orders < 7 * prior:
        drop = 100 - Decimal(200 * last.orders) / prior
        # При ненулевых заказах округление не должно превращать спад в полный.
        percent = ">99,99" if last.orders and drop > Decimal("99.99") else ratio(drop, 30, ">")
        result["drop"] = (f"падение заказов на {percent}% "
                          f"({last.orders} шт. при среднем {number(Decimal(prior) / 2)})")
    if last.revenue:
        if last.ad_spend * 100 > last.revenue * 15:
            drr = last.ad_spend * 100 / last.revenue
            result["ads"] = (f"ДРР {ratio(drr, 15, '>')}% "
                             f"({number(last.ad_spend)} ₽ из {number(last.revenue)} ₽)")
    elif last.ad_spend:
        result["no_revenue"] = f"реклама без выручки — {number(last.ad_spend)} ₽"

    total = prior + last.orders
    if not last.stock:
        result["empty"] = "товар закончился (0 шт.)"
    elif total and 3 * last.stock < 7 * total:
        supply = Decimal(3 * last.stock) / total
        daily = number(round(Decimal(total) / 3, 2).normalize())
        result["low"] = (f"запас на {ratio(supply, 7, '<')} дн. "
                         f"({last.stock} шт. при среднем спросе {daily} шт./день)")
    return result


def analyze(data: bytes) -> Report:
    history = read_sales(data)
    days = sorted(next(iter(history.values())))
    issues = {}
    for sku, sales in history.items():
        found = signals(*(sales[day] for day in days))
        if found:
            issues[sku] = found
    return Report(days[-1], len(history), issues)
