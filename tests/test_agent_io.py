import json

from src import agent_io as aio


class Fake:
    session_id = "s1"

    def __init__(self, replies):
        self.replies, self.payloads = list(replies), []

    def post_once(self, path, payload):
        self.payloads.append(payload)
        return self.replies.pop(0)


def test_retry_resends_identical_payload_and_never_duplicates(tmp_path, monkeypatch):
    monkeypatch.setenv("EVIDENCE_PATH", str(tmp_path))
    monkeypatch.setattr(aio.time, "sleep", lambda s: None)
    receipt = {"receipt_id": "r1", "accepted_at": "2026-01-01T00:00:00Z", "status": "ACCEPTED"}
    c = Fake([(503, None, "busy", None), (None, None, "timeout", None), (201, receipt, None, None)])
    path = aio.get_or_create_decision("s1", "evt-1", lambda: {"roll_no": "r", "session_id": "s1",
                                                              "event_id": "evt-1", "x": 1})
    assert aio.submit_prediction(c, path, None)["receipt_id"] == "r1"
    assert len(c.payloads) == 3 and all(p == c.payloads[0] for p in c.payloads)
    # repeat poll or restart: no new decision, no new POST
    path2 = aio.get_or_create_decision("s1", "evt-1", lambda: {"x": 2})
    assert aio.submit_prediction(c, path2, None)["receipt_id"] == "r1"
    assert len(c.payloads) == 3
    lines = (tmp_path / "predictions.jsonl").read_text().splitlines()
    assert [json.loads(l)["attempt_no"] for l in lines] == [1, 2, 3]