"""Agent plumbing: durable decisions, idempotent submit, evidence outbox."""
import hashlib
import json
import os
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

_log_lock = threading.Lock()
_outbox = queue.Queue()


def ev() -> Path:
    p = Path(os.getenv("EVIDENCE_PATH", "evidence"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_jsonl(name, obj):
    line = json.dumps(obj, ensure_ascii=False, allow_nan=False)
    with _log_lock, open(ev() / name, "a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def write_json_atomic(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def canonical_sha(bars):
    """Brief's reference: bars sorted by date (stable), canonical JSON, sha256.
    Raises ValueError on NaN -> caller uses None only for INVALID_DATA."""
    ordered = sorted(bars, key=lambda b: str(b.get("date")))
    blob = json.dumps(ordered, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def make_envelope(roll_no, sess, *, status, probability_up=None, reason_code="OK",
                  model_version=None, model_sha256=None, trained_through=None,
                  data_sha256=None, drift_detected=False):
    direction = None
    if status == "PREDICTED":
        if not (probability_up is not None and 0.0 <= probability_up <= 1.0):
            raise ValueError("probability_up must be finite and in [0,1]")
        direction = "UP" if probability_up > 0.5 else "DOWN"
    return {
        "schema_version": "1.0", "roll_no": roll_no,
        "session_id": sess["session_id"], "event_id": sess["event_id"],
        "symbol": "NVDA", "as_of": sess["as_of"], "target_date": sess["next_session"],
        "status": status, "direction": direction, "probability_up": probability_up,
        "model_version": model_version, "model_sha256": model_sha256,
        "trained_through": trained_through, "data_sha256": data_sha256,
        "drift_detected": bool(drift_detected), "reason_code": reason_code,
    }


class Central:
    def __init__(self, base_url, token, session_id, roll_no):
        self.base = base_url.rstrip("/")
        self.session_id = session_id
        self.roll_no = roll_no
        self._auth = {"Authorization": f"Bearer {token}"}

    def get(self, path, **params):
        r = requests.get(self.base + path, headers=self._auth, params=params, timeout=10)
        r.raise_for_status()
        return r.json()

    def post_once(self, path, payload):
        """One attempt -> (http_status | None, body | None, error | None, retry_after)."""
        try:
            r = requests.post(
                self.base + path,
                headers={**self._auth, "Content-Type": "application/json"},
                data=json.dumps(payload, allow_nan=False).encode("utf-8"),
                timeout=10,
            )
        except requests.RequestException as exc:
            return None, None, repr(exc), None
        try:
            body = r.json()
        except ValueError:
            body = None
        ok = r.status_code in (200, 201)
        return (r.status_code, body, None if ok else (r.text[:300] or f"HTTP {r.status_code}"),
                r.headers.get("Retry-After"))


def _transient(status):
    return status is None or status in (429, 503) or status >= 500


def _delay(retry_after, attempt):
    try:
        return min(float(retry_after), 30.0)
    except (TypeError, ValueError):
        return min(0.5 * 2 ** attempt, 8.0)


def _seconds_left(deadline_utc):
    if not deadline_utc:
        return 60.0
    d = datetime.fromisoformat(deadline_utc.replace("Z", "+00:00"))
    return (d - datetime.now(timezone.utc)).total_seconds()


def decision_path(session_id, event_id):
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in f"{session_id}__{event_id}")
    return ev() / "decisions" / f"{safe}.json"


def get_or_create_decision(session_id, event_id, build):
    """Exactly one decision per event, durable across restarts and repeat polls."""
    path = decision_path(session_id, event_id)
    if read_json(path) is None:
        payload = build()
        write_json_atomic(path, {"payload": payload, "receipt": None})
        write_json_atomic(ev() / "latest_prediction.json", payload)
    return path


def submit_prediction(central, rec_path, deadline_utc, on_failure=None):
    """POST the persisted payload, retrying the identical bytes. Returns receipt or None."""
    rec = read_json(rec_path)
    if rec["receipt"]:
        return rec["receipt"]          # already accepted: no new decision, no POST
    payload, attempt = rec["payload"], 0
    while True:
        attempt += 1
        status, body, err, retry_after = central.post_once("/v1/predictions", payload)
        ok = status in (200, 201) and isinstance(body, dict) and body.get("receipt_id")
        append_jsonl("predictions.jsonl", {
            "timestamp_utc": now_utc(), "roll_no": payload["roll_no"],
            "session_id": payload["session_id"], "event_id": payload["event_id"],
            "attempt_no": attempt, "payload": payload, "http_status": status,
            "receipt": body if ok else None, "error": None if ok else err,
        })
        if ok:
            rec["receipt"] = body
            write_json_atomic(rec_path, rec)
            return body
        if on_failure:
            on_failure()
        if not _transient(status) or _seconds_left(deadline_utc) <= 0:
            return None
        time.sleep(_delay(retry_after, attempt))


def log_event(central, *, event_id, action, outcome, model_version=None, details=None):
    """Local trace always. Central evidence is queued, so it never delays a prediction.
    Returns the central evidence_id (None in offline mode)."""
    details = details or {}
    roll_no = os.getenv("ROLL_NO", "")
    session_id = central.session_id if central else (os.getenv("SESSION_ID") or None)
    append_jsonl("agent_events.jsonl", {
        "timestamp_utc": now_utc(), "roll_no": roll_no, "session_id": session_id,
        "event_id": event_id, "action": action, "outcome": outcome,
        "model_version": model_version, "details": details,
    })
    if central is None:                 # offline mode: never call central
        return None
    evidence_id = f"{event_id or 'session'}-{action.lower()}-{uuid.uuid4().hex[:10]}"
    env = {
        "schema_version": "1.0", "roll_no": roll_no, "session_id": session_id,
        "event_id": event_id, "evidence_id": evidence_id, "timestamp_utc": now_utc(),
        "action": action, "outcome": outcome, "model_version": model_version,
        "details": details,
    }
    write_json_atomic(ev() / "outbox" / f"{evidence_id}.json", env)
    _outbox.put(evidence_id)
    return evidence_id


def evidence_worker(central, stop, on_receipt=None):
    """Run in a daemon thread. Re-queues unsent envelopes after a restart."""
    for p in sorted((ev() / "outbox").glob("*.json")):
        _outbox.put(p.stem)
    while not stop.is_set():
        try:
            eid = _outbox.get(timeout=1)
        except queue.Empty:
            continue
        path = ev() / "outbox" / f"{eid}.json"
        env = read_json(path)
        attempt = 0
        while env is not None and not stop.is_set():
            attempt += 1
            status, body, err, retry_after = central.post_once("/v1/agent-events", env)
            ok = status in (200, 201) and isinstance(body, dict) and body.get("receipt_id")
            append_jsonl("agent_receipts.jsonl", {
                "payload": env, "http_status": status, "receipt": body if ok else None,
                "timestamp_utc": now_utc(), "error": None if ok else err,
            })
            if ok:
                path.unlink(missing_ok=True)
                if on_receipt:
                    on_receipt(body["receipt_id"])
                break
            if not _transient(status):
                path.rename(path.with_suffix(".rejected"))   # keep it, stop retrying
                break
            time.sleep(_delay(retry_after, attempt))