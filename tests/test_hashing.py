import pytest

from src.hashing import canonical_json, data_sha256, safe_data_sha256

BAR = {"date": "2025-01-01", "open": 1, "high": 2, "low": 1, "close": 2, "volume": 5}


def test_canonical_json_is_exact():
    assert canonical_json([BAR]) == (
        '[{"close":2,"date":"2025-01-01","high":2,"low":1,"open":1,"volume":5}]'
    )


def test_hash_is_lowercase_hex_of_length_64():
    h = data_sha256([BAR])
    assert len(h) == 64
    assert h == h.lower()
    assert all(c in "0123456789abcdef" for c in h)


def test_hash_ignores_key_order():
    shuffled = {k: BAR[k] for k in reversed(list(BAR))}
    assert data_sha256([BAR]) == data_sha256([shuffled])


def test_hash_changes_when_a_value_changes():
    changed = dict(BAR, close=3)
    assert data_sha256([BAR]) != data_sha256([changed])


def test_hash_ignores_input_order_of_distinct_dates():
    a = dict(BAR, date="2025-01-01")
    b = dict(BAR, date="2025-01-02")
    assert data_sha256([a, b]) == data_sha256([b, a])


def test_duplicate_dates_keep_received_order():
    a = dict(BAR, close=2)
    b = dict(BAR, close=3)
    assert data_sha256([a, b]) != data_sha256([b, a])


def test_nan_cannot_be_hashed():
    bad = dict(BAR, close=float("nan"))
    with pytest.raises(ValueError):
        data_sha256([bad])
    assert safe_data_sha256([bad]) is None