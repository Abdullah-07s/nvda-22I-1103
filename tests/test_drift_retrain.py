import os
import sys

import numpy as np
import pandas as pd
import pytest

try:  # inside the repo: tests/ next to src/ package
    from src import drift, retrain_policy as rp
    from src.retrain_policy import Candidate, RetrainController, quality_gate
except ImportError:  # standalone: flat src/ directory
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
    import drift
    import retrain_policy as rp
    from retrain_policy import Candidate, RetrainController, quality_gate


# ---------------------------------------------------------------- fixtures
DEV = 600


def make_bars(n_dev=DEV, n_replay=60, shift=False, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_dev + n_replay).strftime("%Y-%m-%d")
    vol_mult = np.ones(n_dev + n_replay)
    ret_scale = np.full(n_dev + n_replay, 0.015)
    vlm = np.ones(n_dev + n_replay)
    if shift:
        ret_scale[n_dev:] = 0.06
        vol_mult[n_dev:] = 3.0
        vlm[n_dev:] = 4.0
    r = rng.normal(0, ret_scale)
    close = 100 * np.exp(np.cumsum(r))
    op = close * np.exp(rng.normal(0, 0.002, close.size))
    span = np.abs(rng.normal(0.01, 0.002, close.size)) * vol_mult
    high = np.maximum(op, close) * (1 + span)
    low = np.minimum(op, close) * (1 - span)
    volume = (rng.lognormal(17, 0.2, close.size) * vlm).astype(int)
    return pd.DataFrame(dict(date=dates, open=op, high=high, low=low, close=close, volume=volume))


def make_labels(bars):
    c = bars["close"].to_numpy()
    y = (c[1:] > c[:-1]).astype(int)
    return pd.DataFrame({"date": bars["date"].iloc[:-1].to_numpy(), "y": y})


# ---------------------------------------------------------------- drift
def test_no_data_drift_on_stationary_series():
    bars = make_bars(shift=False)
    ref_end = bars["date"].iloc[DEV - 1]
    res = drift.detect_data_drift(bars, ref_end)
    assert res.status == "CLEAR", res.statistics


def test_data_drift_detected_on_volatility_and_volume_shift():
    bars = make_bars(shift=True)
    res = drift.detect_data_drift(bars, bars["date"].iloc[DEV - 1])
    assert res.detected
    assert set(res.triggered_features) & {"ret", "rng", "relvol"}


def test_insufficient_recent_rows_is_not_drift():
    bars = make_bars(n_replay=10, shift=True)
    res = drift.detect_data_drift(bars, bars["date"].iloc[DEV - 1])
    assert res.status == "INSUFFICIENT"


def test_drift_features_use_no_future_rows():
    bars = make_bars(shift=False)
    f_full = drift.drift_features(bars)
    f_cut = drift.drift_features(bars.iloc[:400])
    pd.testing.assert_frame_equal(f_full.iloc[:400].reset_index(drop=True),
                                  f_cut.reset_index(drop=True))


def test_performance_drift_and_insufficient():
    good = [(0.7, 1)] * 20 + [(0.3, 0)] * 10
    assert drift.detect_performance_drift(good, 0.5).status == "CLEAR"
    bad = [(0.9, 0)] * 30
    r = drift.detect_performance_drift(bad, 0.5)
    assert r.detected and "calibration_bias" in r.reasons
    assert drift.detect_performance_drift(bad[:10], 0.5).status == "INSUFFICIENT"


# ---------------------------------------------------------------- gate
def test_gate_passes_clearly_better_candidate():
    y = np.array([1, 0] * 20)
    p_cand = np.where(y == 1, 0.7, 0.3)
    p_inc = np.full(40, 0.5)
    assert quality_gate(y, p_cand, p_inc, 0.5).passed


def test_gate_rejects_equal_worse_nan_and_small():
    y = np.array([1, 0] * 20)
    same = np.full(40, 0.5)
    assert "not_better_than_incumbent" in quality_gate(y, same, same, 0.5).failures
    worse = np.where(y == 1, 0.3, 0.7)
    assert not quality_gate(y, worse, same, 0.5).passed
    nan = np.full(40, np.nan)
    assert "candidate_probabilities_invalid" in quality_gate(y, nan, same, 0.5).failures
    assert "holdout_too_small" in quality_gate(y[:10], same[:10], same[:10], 0.5).failures


# ---------------------------------------------------------------- controller
class Harness:
    """Fake serving stack + evidence sink."""

    def __init__(self, tmp_path, bars, cand_mode="good", activate_ok=True, train_ok=True):
        self.events = []
        self.outcomes = []
        self.serving = "nvda-v1"
        self.bars = bars
        self.labels = make_labels(bars)
        self.cand_mode = cand_mode
        self.activate_ok = activate_ok
        self.train_ok = train_ok
        self.train_calls = 0
        self.ctrl = RetrainController(
            str(tmp_path / "state.json"),
            emit=lambda **kw: self.events.append(kw),
            train_fn=self.train,
            incumbent_proba_fn=lambda dates: np.full(len(dates), 0.5),
            activate_fn=self.activate,
            serving_version_fn=lambda: self.serving,
            rollback_fn=self.rollback,
            on_outcome=self.outcomes.append,
            initial_reference_end=bars["date"].iloc[DEV - 1],
        )

    def train(self, through, dates):
        self.train_calls += 1
        if not self.train_ok:
            raise RuntimeError("boom")
        y = self.labels.set_index("date").loc[dates, "y"].to_numpy()
        p = np.where(y == 1, 0.65, 0.35) if self.cand_mode == "good" else np.full(len(y), 0.5)
        return Candidate(version="nvda-v2", model_path="m.joblib", model_sha256="a" * 64,
                         trained_through=through, data_sha256="b" * 64, holdout_proba=p)

    def activate(self, cand):
        if self.activate_ok:
            self.serving = cand.version

    def rollback(self, prev):
        self.serving = prev

    def step(self, upto, event_id):
        bars = self.bars.iloc[: upto + 1]
        labels = self.labels[self.labels["date"] < bars["date"].iloc[-1]]
        return self.ctrl.on_event(
            event_id=event_id, as_of=bars["date"].iloc[-1], bars=bars, labels=labels,
            matured=[], serving_version=self.serving,
            serving_trained_through=self.bars["date"].iloc[DEV - 1])

    def actions(self):
        return [(e["action"], e["outcome"]) for e in self.events]


def run_until_decision(h, start=DEV + 39, stop=DEV + 59):
    for i in range(start, stop):
        r = h.step(i, f"evt-{i}")
        if r["retrain_outcome"]:
            return r
    return r


def test_drift_triggers_retrain_and_promotes(tmp_path):
    h = Harness(tmp_path, make_bars(shift=True))
    r = run_until_decision(h)
    assert r["retrain_outcome"] == "PROMOTED"
    assert h.serving == "nvda-v2" and h.outcomes == ["promoted"]
    seq = [a for a, _ in h.actions()]
    for a in ("DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE"):
        assert a in seq
    promote = next(e for e in h.events if e["action"] == "PROMOTE")
    assert promote["details"]["old_version"] == "nvda-v1"
    assert promote["details"]["serving_verified"] is True
    assert promote["model_version"] == "nvda-v2"
    ids = [e["evidence_id"] for e in h.events]
    assert len(ids) == len(set(ids))
    assert max(len(i) for i in ids) <= 128


def test_failing_candidate_is_rejected_and_incumbent_kept(tmp_path):
    h = Harness(tmp_path, make_bars(shift=True), cand_mode="flat")
    r = run_until_decision(h)
    assert r["retrain_outcome"] == "REJECTED"
    assert h.serving == "nvda-v1" and h.outcomes == ["rejected"]
    assert ("REJECT", "REJECTED") in h.actions()
    assert "PROMOTE" not in [a for a, _ in h.actions()]


def test_no_retrain_without_drift(tmp_path):
    h = Harness(tmp_path, make_bars(shift=False))
    for i in range(DEV + 39, DEV + 59):
        assert h.step(i, f"evt-{i}")["retrain_outcome"] is None
    assert h.train_calls == 0 and h.outcomes == []


def test_insufficient_labels_blocks_then_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "MIN_TRAIN_LABELS", 10_000)  # force BLOCKED
    h = Harness(tmp_path, make_bars(shift=True))
    r = run_until_decision(h, stop=DEV + 50)
    assert r["retrain_outcome"] == "BLOCKED" and r["pending_retrain"]
    assert h.train_calls == 0 and h.serving == "nvda-v1"
    blocked = [e for e in h.events if e["outcome"] == "BLOCKED"]
    assert blocked and blocked[0]["details"]["resumes_automatically"] is True
    monkeypatch.setattr(rp, "MIN_TRAIN_LABELS", 500)  # data "becomes sufficient"
    r2 = h.step(DEV + 52, "evt-552")
    assert r2["retrain_outcome"] == "PROMOTED"
    # one request only, despite many blocked events
    assert sum(1 for a, _ in h.actions() if a == "RETRAIN_REQUESTED") == 1


def test_train_exception_keeps_incumbent(tmp_path):
    h = Harness(tmp_path, make_bars(shift=True), train_ok=False)
    r = run_until_decision(h)
    assert r["retrain_outcome"] == "FAILED"
    assert h.serving == "nvda-v1" and h.outcomes == ["failed"]
    assert ("ERROR", "TRAIN_EXCEPTION") in h.actions()


def test_ineffective_activation_rolls_back(tmp_path):
    h = Harness(tmp_path, make_bars(shift=True), activate_ok=False)
    r = run_until_decision(h)
    assert r["retrain_outcome"] == "FAILED"
    assert h.serving == "nvda-v1"
    err = next(e for e in h.events if e["outcome"] == "ACTIVATION_FAILED")
    assert err["details"]["serving_after_rollback"] == "nvda-v1"
    assert "PROMOTE" not in [a for a, _ in h.actions()]


def test_cooldown_prevents_repeat_requests_and_repeat_event_is_noop(tmp_path):
    h = Harness(tmp_path, make_bars(shift=True), cand_mode="flat")
    run_until_decision(h)
    n_events = len(h.events)
    again = h.step(DEV + 55, "evt-X")  # new event id, drift persists
    first = h.ctrl.state["last_result"]
    h.ctrl.on_event(event_id="evt-X", as_of="x", bars=h.bars, labels=h.labels, matured=[],
                    serving_version="nvda-v1", serving_trained_through="2000-01-01")
    assert len(h.events) == n_events + 1  # only evt-X's DRIFT_CHECK, nothing for the repeat
    assert h.ctrl.state["last_result"] == first
    assert sum(1 for a, _ in h.actions() if a == "RETRAIN_REQUESTED") == 1
    assert again["retrain_outcome"] is None  # inside cooldown


def test_state_survives_restart(tmp_path):
    bars = make_bars(shift=True)
    h = Harness(tmp_path, bars)
    r = run_until_decision(h)
    assert r["retrain_outcome"] == "PROMOTED"
    h2 = Harness(tmp_path, bars)  # new process, same state file
    assert h2.ctrl.state["ref_len"] == 40 and not h2.ctrl.state["pending"]
    last = h2.ctrl.state["last_event_id"]
    assert h2.ctrl.on_event(event_id=last, as_of="x", bars=bars, labels=h.labels, matured=[],
                            serving_version="nvda-v2",
                            serving_trained_through="x") == h2.ctrl.state["last_result"]
    assert h2.events == []  # duplicate event after restart did nothing