import unittest
from pathlib import Path

from sales import CsvError, analyze

SAMPLE = (Path(__file__).resolve().parents[1] / "data" / "sales.csv").read_bytes()
HEADER = "date,sku,orders,revenue,ad_spend,stock\n"


def rows(first="10,100,10,90", second="10,100,10,80", last="10,100,10,70", sku="A"):
    return "".join(f"2026-12-0{i},{sku},{values}\n"
                   for i, values in enumerate((first, second, last), 1))


class SalesTests(unittest.TestCase):
    def test_sample(self):
        report = analyze(SAMPLE)
        self.assertEqual(report.count, 15)
        self.assertEqual(str(report.day), "2026-12-03")
        self.assertEqual(report.issues, {
            "LAMP-01": {"low": "запас на 2 дн. (40 шт. при среднем спросе 20 шт./день)"},
            "TOWEL-03": {"drop": "падение заказов на 40% (6 шт. при среднем 10)"},
            "PILLOW-06": {"ads": "ДРР 20% (2 000 ₽ из 10 000 ₽)"},
        })

    def test_unsorted_with_bom(self):
        head, *lines = SAMPLE.splitlines()
        data = b"\xef\xbb\xbf" + b"\r\n".join([head, *reversed(lines)])
        self.assertEqual(analyze(data), analyze(SAMPLE))

    def test_thresholds(self):
        for last in ("7,100,15,70", "10,100,15,70"):
            with self.subTest(last=last):
                self.assertFalse(analyze((HEADER + rows(last=last)).encode()).issues)
        report = analyze((HEADER + rows(last="6,100,15.001,60")).encode())
        self.assertEqual(set(report.issues["A"]), {"drop", "ads", "low"})
        self.assertIn(">15%", report.issues["A"]["ads"])

    def test_only_zero_orders_mean_a_complete_drop(self):
        baseline = "50000,100,10,500000"
        for orders, expected in [(0, "100%"), (1, ">99,99%"), (5, "99,99%")]:
            with self.subTest(orders=orders):
                data = HEADER + rows(baseline, baseline, f"{orders},100,10,500000")
                drop = analyze(data.encode()).issues["A"]["drop"]
                self.assertIn(f"на {expected} ({orders} шт.", drop)

    def test_zero_denominators(self):
        zero = "0,0,0,0"
        for last, expected in [
            ("0,0,0,10", set()), ("0,0,0,0", {"empty"}),
            ("0,0,120.50,0", {"empty", "no_revenue"}),
            ("5,100,20,1", {"low", "ads"}),
        ]:
            with self.subTest(last=last):
                report = analyze((HEADER + rows(zero, zero, last)).encode())
                self.assertEqual(set(report.issues.get("A", {})), expected)
        report = analyze((HEADER + rows(last="0,0,128,0")).encode())
        self.assertEqual(set(report.issues["A"]), {"drop", "no_revenue", "empty"})
        self.assertIn("128 ₽", report.issues["A"]["no_revenue"])

    def test_wrong_numbers(self):
        for col, value in [(0, "1.5"), (0, "-1"), (1, "NaN"), (1, "-0.01"),
                           (2, "Infinity"), (2, "abc"), (2, ""), (3, "-1"), (3, "2.1")]:
            with self.subTest(value=value):
                fields = ["10", "100", "10", "70"]
                fields[col] = value
                with self.assertRaisesRegex(CsvError, "Строка 4"):
                    analyze((HEADER + rows(last=",".join(fields))).encode())

    def test_bad_structure(self):
        full = HEADER + rows()
        for bad in ["", HEADER, full.replace("stock", "orders"), full.replace("sku", "id"),
                    full.replace(",A,", ", ,"), full + rows(), full + "2026",
                    full.replace("12-01", "02-30"), full.replace("12-03", "12-04"),
                    full.splitlines(keepends=True)[0] + rows().splitlines()[0],
                    full + rows(sku="B").replace("12-03", "11-30"),
                    full + '"unterminated']:
            with self.subTest(csv=bad), self.assertRaises(CsvError):
                analyze(bad.encode())
        with self.assertRaisesRegex(CsvError, "UTF-8"):
            analyze(b"\xff")
