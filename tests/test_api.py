import json
import os
import tempfile

import pytest

os.environ.setdefault("ROLL_NO", "22I-1103")
os.environ["EVIDENCE_PATH"] = tempfile.mkdtemp()

from fastapi.testclient import TestClient  # noqa: E402

from src import api  # noqa: E402

METRICS = (
    'nvda_predictions_total{status="PREDICTED"}',
    'nvda_predictions_total{status="ABSTAINED"}',
    "nvda_data_validation_failures_total ",
    "nvda_drift_detected ",
    'nvda_model_retrains_total{outcome="promoted"}',
    'nvda_model_retrains_total{outcome="rejected"}',
    'nvda_model_retrains_total{outcome="failed"}',
    "nvda_prediction_latency_seconds_count",
    "nvda_submission_failures_total ",
)

STATUS_KEYS = {
    "roll_no", "last_event_id", "state", "last_action",
    "model_version", "drift_detected", "last_receipt_id",
}


def test_health():
    r = TestClient(api.app).get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "roll_no": api.ROLL_NO}


def test_all_metrics_exist_before_first_event():
    r = TestClient(api.app).get("/metrics", follow_redirects=False)
    assert r.status_code == 200
    for name in METRICS:
        assert name in r.text, name


def test_agent_status_keys():
    assert set(TestClient(api.app).get("/agent/status").json()) == STATUS_KEYS


def test_latest_prediction_is_404_before_first_attempt():
    assert TestClient(api.app).get("/prediction/latest").status_code == 404


def test_corrupt_model_is_refused(tmp_path, monkeypatch):
    (tmp_path / "bad.joblib").write_bytes(b"not the recorded model")
    pointer = tmp_path / "current.json"
    pointer.write_text(json.dumps(
        {"version": "bad", "path": "bad.joblib", "sha256": "0" * 64}
    ))
    monkeypatch.setattr(api, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(api, "CURRENT_POINTER", pointer)
    with pytest.raises(RuntimeError, match="checksum"):
        api.load_current_model()