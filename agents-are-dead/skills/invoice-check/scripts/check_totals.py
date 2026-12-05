"""Checks an invoice's arithmetic. Usage: check_totals.py '<invoice json>'"""

import json
import sys
from decimal import ROUND_HALF_UP, Decimal


def cents(value: object) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def check(invoice: dict) -> dict:
    mismatches = []
    subtotal = Decimal("0")
    for i, line in enumerate(invoice["lines"]):
        expected = cents(Decimal(str(line["qty"])) * cents(line["unit_price"]))
        if cents(line["total"]) != expected:
            mismatches.append(
                {
                    "field": f"lines[{i}].total",
                    "expected": str(expected),
                    "found": str(cents(line["total"])),
                }
            )
        subtotal += expected
    tax = cents(subtotal * Decimal(str(invoice["tax_rate"])))
    for field, expected in (("subtotal", subtotal), ("tax", tax), ("total", subtotal + tax)):
        if cents(invoice[field]) != cents(expected):
            mismatches.append(
                {
                    "field": field,
                    "expected": str(cents(expected)),
                    "found": str(cents(invoice[field])),
                }
            )
    return {"ok": not mismatches, "mismatches": mismatches}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: check_totals.py '<invoice json>'")
    try:
        result = check(json.loads(sys.argv[1]))
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(f"invalid invoice: {exc!r}")
    print(json.dumps(result))
