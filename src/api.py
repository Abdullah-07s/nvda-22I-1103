import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest,
)

# ---------------------------------------------------------------- config
ROLL_NO = os.getenv("ROLL_NO", "")
EVIDENCE_PATH = Path(os.getenv("EVIDENCE_PATH", "evidence"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
CURRENT_POINTER = MODEL_DIR / "current.json"  # {"version": "...", "path": "...", "sha256": "..."}

# ---------------------------------------------------------------- metrics
PREDICTIONS = Counter("nvda_predictions_total", "Accepted records", ["status"])
for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)

RETRAINS = Counter("nvda_model_retrains_total", "Retrains", ["outcome"])
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)

VALIDATION_FAILURES = Counter(
    "nvda_data_validation_failures_total", "Data validation failures"
)
SUBMISSION_FAILURES = Counter(
    "nvda_submission_failures_total", "Failed prediction submissions"
)
DRIFT_DETECTED = Gauge("nvda_drift_detected", "1 if drift is detected, else 0")
PREDICTION_LATENCY = Histogram(
    "nvda_prediction_latency_seconds",
    "Time to produce a prediction",
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 90),
)

# ---------------------------------------------------------------- state
_lock = threading.Lock()
_state: dict[str, Any] = {
    "model": None,
    "model_version": None,
    "agent": {
        "roll_no": ROLL_NO,
        "last_event_id": None,
        "state": None,
        "last_action": None,
        "model_version": None,
        "drift_detected": None,
        "last_receipt_id": None,
    },
}

AGENT_STATUS_KEYS = tuple(_state["agent"].keys())  # 7 keys


# ---------------------------------------------------------------- model loading
def _sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check_mode_config():
    if os.getenv("DATA_MODE", "offline") == "replay":
        missing = [k for k in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID")
                   if not os.getenv(k)]
        if missing:
            raise RuntimeError(f"DATA_MODE=replay requires: {', '.join(missing)}")

        
def load_current_model():
    """Read the current-model pointer, verify the artifact's sha256, then joblib.load."""
    pointer = json.loads(CURRENT_POINTER.read_text())
    model_path = Path(pointer["path"])
    if not model_path.is_absolute():
        model_path = MODEL_DIR / model_path

    expected = pointer["sha256"].lower()
    actual = _sha256_of(model_path)
    if actual != expected:
        raise RuntimeError(
            f"Model checksum mismatch for {model_path}: expected {expected}, got {actual}"
        )

    model = joblib.load(model_path)  # only reached after verification
    with _lock:
        _state["model"] = model
        _state["model_version"] = pointer["version"]
        _state["agent"]["model_version"] = pointer["version"]
    return model


# ---------------------------------------------------------------- app
app = FastAPI()


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.on_event("startup")
def _startup():
    try:
        load_current_model()
    except Exception:
        # Stay up but report not-ready via /ready
        logging.exception("model load failed")


@app.get("/health")
def health():
    return {"status": "ok", "roll_no": ROLL_NO}


@app.get("/ready")
def ready():
    with _lock:
        version = _state["model_version"]
        is_ready = _state["model"] is not None
    body = {"ready": is_ready, "model_version": version}
    return JSONResponse(body, status_code=200 if is_ready else 503)


@app.get("/prediction/latest")
def prediction_latest():
    path = EVIDENCE_PATH / "latest_prediction.json"
    envelope: Optional[dict] = None
    if path.exists():
        envelope = json.loads(path.read_text(encoding="utf-8"))
    if envelope is None:
        raise HTTPException(status_code=404, detail="No prediction available yet")
    return envelope


@app.get("/agent/status")
def agent_status():
    with _lock:
        return {k: _state["agent"].get(k) for k in AGENT_STATUS_KEYS}