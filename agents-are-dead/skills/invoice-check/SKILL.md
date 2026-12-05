---
name: invoice-check
description: Checks the arithmetic of an invoice given as JSON (line totals, subtotal, tax, grand total) and lists every mismatch. Use when the user asks to verify, audit or check an invoice or its totals.
license: MIT
---

# Invoice check

1. Run `scripts/check_totals.py` with the invoice JSON as its only argument.
   Do not recompute the totals yourself; the script is the source of truth.
2. The script prints a JSON object: `{"ok": bool, "mismatches": [...]}`.
3. If `ok` is true, say the invoice adds up and give the grand total.
4. Otherwise list each mismatch as `field: expected X, found Y`, in the order printed.

Amounts are in the invoice's currency with two decimals. Tax applies to the subtotal.
