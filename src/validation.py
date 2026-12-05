import math
from datetime import date

REQUIRED = ("date", "open", "high", "low", "close", "volume")


def _parse_date(value):
    """Return a datetime.date or None. Accept only strict YYYY-MM-DD strings."""
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    # Rejects other 10-character ISO forms, such as '2025-W10-4'.
    return parsed if parsed.isoformat() == value else None


def _is_price(x):
    """True if x is a finite real number > 0 and NOT a bool."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    # ints are always finite; math.isfinite overflows on very large ones.
    if isinstance(x, float) and not math.isfinite(x):
        return False
    return x > 0


def _row_failure(bar):
    """Return a reason code or None. First failure wins."""
    if not all(_is_price(bar.get(k)) for k in ("open", "high", "low", "close")):
        return "BAD_NUMBER"
    low, high = bar["low"], bar["high"]
    if not (low <= bar["open"] <= high and low <= bar["close"] <= high):
        return "BAD_OHLC"
    volume = bar.get("volume")
    if isinstance(volume, bool) or not isinstance(volume, int) or volume < 0:
        return "BAD_VOLUME"
    return None


def validate_bars(bars, min_rows=30):
    """Return (clean_bars, report). Never mutates the input."""
    failures = {}

    def count(code):
        failures[code] = failures.get(code, 0) + 1

    received = 0
    dated = []  # (date, bar) in received order

    # 1. Parse dates. A row that is not a dict has no parseable date.
    for bar in bars:
        received += 1
        parsed = _parse_date(bar.get("date")) if isinstance(bar, dict) else None
        if parsed is None:
            count("BAD_DATE")
        else:
            dated.append((parsed, bar))

    # 2. Was the input out of order?
    dates = [d for d, _ in dated]
    reordered = dates != sorted(dates)

    # 3. Keep the last received copy of each date.
    by_date = {}
    for d, bar in dated:
        if d in by_date:
            count("DUPLICATE_DATE")
        by_date[d] = bar

    # 4 and 5. Sort, then validate each survivor.
    clean = []
    latest_bar_valid = False
    for d in sorted(by_date):
        bar = by_date[d]
        code = _row_failure(bar)
        if code is None:
            clean.append(dict(bar))  # copy, so callers can't alter the input
        else:
            count(code)
        # 6. The final iteration is the latest date.
        latest_bar_valid = code is None

    # 7. Decide.
    if not latest_bar_valid:
        decision = "INVALID_DATA"
    elif len(clean) < min_rows:
        decision = "INSUFFICIENT_DATA"
    else:
        decision = "OK"

    report = {
        "received": received,
        "valid": len(clean),
        "failures": failures,
        "reordered": reordered,
        "latest_bar_valid": latest_bar_valid,
        "decision": decision,
    }
    return clean, report