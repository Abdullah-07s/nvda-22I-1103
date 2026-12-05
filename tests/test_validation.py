import copy
import json
from datetime import date, timedelta

import pandas as pd
import pytest

from src.validation import validate_bars


def make_bars(n, start=date(2025, 1, 1)):
    bars = []
    for i in range(n):
        p = 100.0 + i
        bars.append({
            "date": (start + timedelta(days=i)).isoformat(),
            "open": p, "high": p + 2, "low": p - 2, "close": p + 1,
            "volume": 1000 + i,
        })
    return bars


def test_clean_snapshot_is_ok():
    clean, rep = validate_bars(make_bars(40), min_rows=30)
    assert len(clean) == 40
    assert rep["failures"] == {}
    assert rep["decision"] == "OK"
    assert rep["latest_bar_valid"] is True
    assert rep["reordered"] is False


BAD_ROWS = [
    ("close", None, "BAD_NUMBER"),
    ("close", float("nan"), "BAD_NUMBER"),
    ("high", float("inf"), "BAD_NUMBER"),
    ("open", -1.0, "BAD_NUMBER"),
    ("low", 0, "BAD_NUMBER"),
    ("date", "not-a-date", "BAD_DATE"),
    ("date", "2025-13-45", "BAD_DATE"),
    ("date", "20250306", "BAD_DATE"),
    ("high", 90.0, "BAD_OHLC"),
    ("open", 500.0, "BAD_OHLC"),
    ("close", 500.0, "BAD_OHLC"),
    ("volume", -5, "BAD_VOLUME"),
    ("volume", 10.5, "BAD_VOLUME"),
    ("volume", True, "BAD_VOLUME"),
]


@pytest.mark.parametrize("field,value,code", BAD_ROWS)
def test_bad_middle_row_is_dropped_and_counted(field, value, code):
    bars = make_bars(40)
    bars[10][field] = value
    clean, rep = validate_bars(bars, min_rows=30)
    assert len(clean) == 39
    assert rep["failures"] == {code: 1}
    assert rep["decision"] == "OK"


def test_zero_volume_is_valid():
    bars = make_bars(40)
    bars[10]["volume"] = 0
    clean, rep = validate_bars(bars, min_rows=30)
    assert len(clean) == 40
    assert rep["failures"] == {}


def test_duplicate_date_last_copy_wins():
    bars = make_bars(40)
    dup = dict(bars[10], close=bars[10]["close"] + 0.5)
    bars.insert(11, dup)
    clean, rep = validate_bars(bars, min_rows=30)
    assert len(clean) == 40
    assert rep["failures"] == {"DUPLICATE_DATE": 1}
    kept = [b for b in clean if b["date"] == dup["date"]]
    assert len(kept) == 1 and kept[0]["close"] == dup["close"]


def test_unsorted_input_is_sorted_and_reported():
    bars = list(reversed(make_bars(40)))
    clean, rep = validate_bars(bars, min_rows=30)
    dates = [b["date"] for b in clean]
    assert dates == sorted(dates)
    assert rep["reordered"] is True


def test_invalid_latest_bar_means_invalid_data():
    bars = make_bars(40)
    bars[-1]["close"] = None
    clean, rep = validate_bars(bars, min_rows=30)
    assert rep["latest_bar_valid"] is False
    assert rep["decision"] == "INVALID_DATA"


def test_too_few_valid_rows_means_insufficient_data():
    clean, rep = validate_bars(make_bars(5), min_rows=30)
    assert rep["decision"] == "INSUFFICIENT_DATA"


def test_input_is_not_mutated():
    bars = make_bars(40)
    bars[10]["close"] = None
    snapshot = copy.deepcopy(bars)
    validate_bars(bars, min_rows=30)
    assert bars == snapshot


def test_real_csv_has_no_failures():
    df = pd.read_csv("data/nvda.csv")
    bars = json.loads(df.to_json(orient="records"))
    clean, rep = validate_bars(bars)
    assert rep["failures"] == {}
    assert rep["decision"] == "OK"
    assert len(clean) == len(df)