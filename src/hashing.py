import hashlib
import json


def canonical_json(bars):
    """Canonical serialization from the brief: bars sorted by date (stable, so
    duplicate dates keep received order), sorted keys, compact separators,
    UTF-8-safe, no NaN. Raises ValueError/TypeError if bars cannot be serialized."""
    ordered = sorted(bars, key=lambda b: str(b.get("date", "")))
    return json.dumps(
        ordered,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def data_sha256(bars):
    """Lowercase SHA-256 hex of the canonical received snapshot."""
    return hashlib.sha256(canonical_json(bars).encode("utf-8")).hexdigest()


def safe_data_sha256(bars):
    """Like data_sha256 but returns None if serialization fails.
    The brief allows a null hash ONLY for INVALID_DATA abstentions;
    the caller must enforce that."""
    try:
        return data_sha256(bars)
    except (ValueError, TypeError):
        return None