"""Tests for the agent's drift -> retrain -> gate -> promote / reject / rollback path.

They call the REAL functions in src/agent.py (retrain, promote, _maybe_retrain,
update_labels, check_drift) with paths redirected to a temp folder. Offline mode
(central=None) is used so nothing contacts any network.
"""
import json
import threading

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src import agent, api
from src import agent_io as aio
from src.features import build_dataset
from src.model_store import file_sha256


# ------------------------------------------------------------------ helpers
def make_clean(n=700, seed=3):
    """Synthetic bars with a learnable signal: next-day return mean-reverts hard
    against today's return, so the ret_1 feature predicts the label."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    for i in range(1, n):
        r[i] = -0.9 * r[i - 1] + rng.normal(0, 0.004)
    close = 100 * np.exp(np.cumsum(r))
    op = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(op, close) * 1.004
    low = np.minimum(op, close) * 0.996
    vol = rng.lognormal(17, 0.2, n).astype(int)
    dates = pd.bdate_range("2022-01-03", periods=n).strftime("%Y-%m-%d")
    return [dict(date=d, open=float(o), high=float(h), low=float(lo), close=float(c), volume=int(v))
            for d, o, h, lo, c, v in zip(dates, op, high, low, close, vol)]


@pytest.fixture
def env(tmp_path, monkeypatch):
    models, evidence = tmp_path / "models", tmp_path / "evidence"
    models.mkdir()
    evidence.mkdir()
    monkeypatch.setattr(api, "MODEL_DIR", models)
    monkeypatch.setattr(api, "CURRENT_POINTER", models / "current.json")
    monkeypatch.setattr(aio, "ev", lambda: evidence)
    monkeypatch.setattr(agent, "_ST", None)
    monkeypatch.setattr(agent, "_train_lock", threading.Lock())
    monkeypatch.setenv("ROLL_NO", "TEST")
    api._state.update(model=None, model_version=None)
    return tmp_path


def events(env):
    p = env / "evidence" / "agent_events.jsonl"
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []


def acts(env):
    return [(e["action"], e["outcome"]) for e in events(env)]


def counter(outcome):
    return api.RETRAINS.labels(outcome=outcome)._value.get()


def install_incumbent(model, version="nvda-v1"):
    agent.promote(model, version, "2023-01-02")


def pointer(env):
    return json.loads((env / "models" / "current.json").read_text())


def run_retrain(clean):
    agent.retrain(None, "evt-1", clean, clean[-1]["date"], "trig-1", "a" * 64)


def anti_model(clean):
    X, y = build_dataset(clean)
    return agent._factory().fit(X, 1 - y)          # systematically wrong incumbent


def good_model(clean):
    X, y = build_dataset(clean)
    return agent._factory().fit(X, y)


# ------------------------------------------------------------------ promotion
def test_passing_candidate_is_promoted_and_serving(env):
    clean = make_clean()
    install_incumbent(anti_model(clean))
    agent._st()["retrain_pending"] = True
    before = counter("promoted")
    run_retrain(clean)

    new = pointer(env)["version"]
    assert new.startswith("nvda-auto-") and agent.serving()["version"] == new
    assert ("QUALITY_CHECK", "PASS") in acts(env) and ("PROMOTE", "SERVING") in acts(env)
    promote = next(e for e in events(env) if e["action"] == "PROMOTE")
    assert promote["details"]["old_version"] == "nvda-v1"
    assert promote["details"]["serving_version"] == new
    assert promote["details"]["new_sha256"] == file_sha256(env / "models" / pointer(env)["path"])
    assert counter("promoted") == before + 1
    assert agent._st()["retrain_pending"] is False
    assert not agent._train_lock.locked()


def test_deployed_model_is_the_one_that_was_gated(env):
    """The gate scores a model fitted WITHOUT the newest HOLDOUT rows; that same model
    must be what is deployed, with a cutoff that excludes the holdout."""
    clean = make_clean()
    X, _ = build_dataset(clean)
    install_incumbent(anti_model(clean))
    run_retrain(clean)
    man = json.loads((env / "models" / f"{pointer(env)['version']}.manifest.json").read_text())
    assert man["n_train"] == len(X) - agent.HOLDOUT
    assert man["trained_through"] == str(X.index[-agent.HOLDOUT])
    assert man["trained_through"] <= clean[-1]["date"]


# ------------------------------------------------------------------ rejection
def test_failing_candidate_is_rejected_and_incumbent_kept(env, monkeypatch):
    clean = make_clean()
    install_incumbent(good_model(clean))
    ptr_before = pointer(env)
    monkeypatch.setattr(agent, "_factory", lambda: DummyClassifier(strategy="prior"))
    agent._st()["retrain_pending"] = True
    before = counter("rejected")
    run_retrain(clean)

    assert ("QUALITY_CHECK", "FAIL") in acts(env) and ("REJECT", "INCUMBENT_KEPT") in acts(env)
    assert "PROMOTE" not in [a for a, _ in acts(env)]
    assert pointer(env) == ptr_before and agent.serving()["version"] == "nvda-v1"
    assert counter("rejected") == before + 1
    assert agent._st()["retrain_pending"] is False


# ------------------------------------------------------------------ blocked then resumed
def test_insufficient_labels_blocks_then_resumes(env):
    clean = make_clean()
    install_incumbent(anti_model(clean))
    agent._st()["retrain_pending"] = True
    run_retrain(clean[:200])

    blocked = [e for e in events(env) if e["outcome"] == "BLOCKED"]
    assert blocked and blocked[0]["details"]["reason"] == "INSUFFICIENT_LABELED_DATA"
    assert agent._st()["retrain_pending"] is True          # still owed
    assert not agent._train_lock.locked()
    assert agent.serving()["version"] == "nvda-v1"

    run_retrain(clean)                                      # enough data now
    assert ("PROMOTE", "SERVING") in acts(env)
    assert agent._st()["retrain_pending"] is False


# ------------------------------------------------------------------ failed activation
def test_failed_reload_rolls_back_to_incumbent(env, monkeypatch):
    clean = make_clean()
    install_incumbent(anti_model(clean))
    ptr_before = pointer(env)
    real, calls = api.load_current_model, {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("corrupt artifact")
        return real()

    monkeypatch.setattr(api, "load_current_model", flaky)
    before = counter("failed")
    run_retrain(clean)

    assert calls["n"] == 2                                  # failed load, then restore
    assert pointer(env) == ptr_before and agent.serving()["version"] == "nvda-v1"
    assert ("ERROR", "RETRAIN_FAILED") in acts(env)
    assert "PROMOTE" not in [a for a, _ in acts(env)]
    assert counter("failed") == before + 1


def test_lock_is_released_even_if_serving_lookup_fails(env, monkeypatch):
    clean = make_clean()
    monkeypatch.setattr(agent, "serving", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    try:
        run_retrain(clean)
    except RuntimeError:
        pass
    assert not agent._train_lock.locked(), "a failed retrain must not block all future retrains"


# ------------------------------------------------------------------ trigger rules
@pytest.fixture
def trigger_env(env, monkeypatch):
    log, ran = [], []
    done = threading.Event()

    def fake_log(central, **kw):
        log.append(kw)
        return f"trig-{len(log)}"

    def fake_retrain(*args):
        ran.append(args)
        done.set()

    monkeypatch.setattr(aio, "log_event", fake_log)
    monkeypatch.setattr(agent, "retrain", fake_retrain)
    monkeypatch.setattr(agent, "serving", lambda: {"version": "nvda-v1"})
    return log, ran, done


D_DATA = dict(detected=True, data_drift=True, perf_drift=False,
              statistic=0.5, threshold=0.3, perf_brier=None)


def requests(log):
    return [e for e in log if e["action"] == "RETRAIN_REQUESTED"]


def test_alert_starts_retrain_and_request_survives_restart(env, trigger_env):
    log, ran, done = trigger_env
    agent._maybe_retrain(None, "evt-1", "2024-01-02", [], "s", D_DATA)
    assert done.wait(2) and len(requests(log)) == 1
    agent._ST = None                                        # simulate container restart
    st = agent._st()
    assert st["retrain_pending"] is True and st["trigger_id"] == "trig-1"


def test_continuing_alert_does_not_start_a_second_retrain(env, trigger_env):
    log, _, _ = trigger_env
    agent._maybe_retrain(None, "evt-1", "2024-01-02", [], "s", D_DATA)
    agent._st()["retrain_pending"] = False                  # that attempt finished
    agent._maybe_retrain(None, "evt-2", "2024-01-03", [], "s", D_DATA)
    assert len(requests(log)) == 1


def test_new_alert_kind_starts_retrain_even_if_another_kind_is_active(env, trigger_env):
    log, _, _ = trigger_env
    agent._maybe_retrain(None, "evt-1", "2024-01-02", [], "s", D_DATA)
    agent._st()["retrain_pending"] = False
    both = dict(D_DATA, perf_drift=True, perf_brier=0.4)
    agent._maybe_retrain(None, "evt-2", "2024-01-03", [], "s", both)
    assert len(requests(log)) == 2


# ------------------------------------------------------------------ matured errors per model
def test_performance_drift_only_counts_the_serving_models_errors(env, monkeypatch):
    st = agent._st()
    close = {"2024-01-02": 100.0, "2024-01-03": 101.0}
    clean = [dict(date=d, open=c, high=c, low=c, close=c, volume=1) for d, c in close.items()]
    # 30 matured predictions by "old" (always wrong) and 30 by "new" (always right)
    st["pending"] = ([dict(as_of="2024-01-02", target_date="2024-01-03", p=0.05,
                           model_version="old")] * 30 +
                     [dict(as_of="2024-01-02", target_date="2024-01-03", p=0.95,
                           model_version="new")] * 30)
    agent.update_labels(clean)
    monkeypatch.setattr(agent, "serving", lambda: {"version": "new"})
    assert agent.check_drift([])["perf_drift"] is False
    monkeypatch.setattr(agent, "serving", lambda: {"version": "old"})
    assert agent.check_drift([])["perf_drift"] is True