"""Operational agent: poll -> fetch -> validate -> drift -> decide -> submit,
with automatic retrain -> quality gate -> promote / reject.

FROZEN decision criteria: every threshold below is a constant on purpose.
Nothing here is read from the environment, so runtime config cannot change policy.
"""
import os
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import agent_io as aio
from src import api
from src.features import build_dataset, build_features
from src.model_store import save_model, write_manifest
from src.train import _proba_up, baseline_probability, predict_latest, train_final
from src.validation import validate_bars

# ---------------------------------------------------------------- frozen policy
MIN_ROWS = 126            # same floor as the CLI
DRIFT_WINDOW = 40         # newest feature rows ...
DRIFT_REF_MAX = 500       # ... compared with up to this many older rows
DRIFT_MIN_REF = 100       # no data-drift verdict without this much reference
DRIFT_COLS = ("ret_1", "range_pct", "vol_ratio_20")   # return, volatility, volume
KS_STAT_MIN = 0.30        # ~ the 1% KS critical value at the smallest window sizes
KS_P_MAX = 0.01
PERF_WINDOW = 30          # matured predictions needed for a performance verdict
PERF_BRIER_MAX = 0.30     # coin-flip Brier is 0.25; above 0.30 is systematically wrong
MIN_LABELED = 300         # labeled rows needed before a retrain is allowed
HOLDOUT = 60              # newest labeled rows used to compare candidate vs incumbent
MIN_IMPROVEMENT = 0.001   # candidate must beat the incumbent's Brier by this much
RETRAIN_C = 0.01          # same C as the submitted v1/v2 models

BARS_LIMIT = int(os.getenv("BARS_LIMIT", "750"))   # data window size, not policy

_state_lock = threading.Lock()
_train_lock = threading.Lock()
_stop = threading.Event()
_started = False
_ST = None


# ---------------------------------------------------------------- local state
def _st():
    global _ST
    if _ST is None:
        _ST = aio.read_json(aio.ev() / "agent_state.json") or {}
        _ST.setdefault("pending", [])          # predictions whose label has not matured
        _ST.setdefault("matured", [])          # Brier of matured predictions
        _ST.setdefault("drift_active", False)
        _ST.setdefault("retrain_pending", False)
        _ST.setdefault("trigger_id", None)
    return _ST


def _save():
    with _state_lock:
        aio.write_json_atomic(aio.ev() / "agent_state.json", _st())


def set_status(**kw):
    with api._lock:
        api._state["agent"].update(kw)


def serving():
    """The model actually serving, with the hash and cutoff recorded for it."""
    ptr = aio.read_json(api.CURRENT_POINTER)
    with api._lock:
        model, ver = api._state["model"], api._state["model_version"]
    if not ptr or model is None:
        return {"model": None, "version": ver, "sha256": None, "trained_through": None}
    man = aio.read_json(Path(api.MODEL_DIR) / f"{ver}.manifest.json") or {}
    return {"model": model, "version": ver, "sha256": ptr["sha256"],
            "trained_through": man.get("trained_through")}


# ---------------------------------------------------------------- labels and drift
def update_labels(clean):
    """Score pending predictions whose target bar is now visible (valid bars only)."""
    st = _st()
    close = {b["date"]: b["close"] for b in clean}
    still = []
    for p in st["pending"]:
        a, t = close.get(p["as_of"]), close.get(p["target_date"])
        if a is None or t is None:
            still.append(p)
            continue
        y = 1.0 if t > a else 0.0
        st["matured"].append((p["p"] - y) ** 2)
    st["pending"] = still
    st["matured"] = st["matured"][-200:]


def check_drift(clean):
    """Data drift: KS test of the newest rows vs older rows. Performance drift:
    mean Brier of recently matured predictions. Malformed data never reaches here."""
    st = _st()
    out = {"window": DRIFT_WINDOW, "threshold": KS_STAT_MIN, "p_threshold": KS_P_MAX,
           "perf_window": PERF_WINDOW, "perf_brier_max": PERF_BRIER_MAX,
           "features": {}, "statistic": None, "perf_brier": None,
           "data_drift": False, "perf_drift": False}
    X = build_features(clean) if clean else None
    if X is not None and len(X) >= DRIFT_WINDOW + DRIFT_MIN_REF:
        recent = X.iloc[-DRIFT_WINDOW:]
        ref = X.iloc[-(DRIFT_WINDOW + DRIFT_REF_MAX):-DRIFT_WINDOW]
        for col in DRIFT_COLS:
            r = ks_2samp(recent[col], ref[col])
            out["features"][col] = {"statistic": float(r.statistic), "p_value": float(r.pvalue)}
        out["statistic"] = max(v["statistic"] for v in out["features"].values())
        out["data_drift"] = any(v["statistic"] >= KS_STAT_MIN and v["p_value"] < KS_P_MAX
                                for v in out["features"].values())
    m = st["matured"][-PERF_WINDOW:]
    if len(m) >= PERF_WINDOW:
        out["perf_brier"] = float(np.mean(m))
        out["perf_drift"] = out["perf_brier"] > PERF_BRIER_MAX
    out["detected"] = out["data_drift"] or out["perf_drift"]
    out["evaluated"] = bool(out["features"]) or out["perf_brier"] is not None
    return out


# ---------------------------------------------------------------- retrain / gate / promote
def _factory():
    return make_pipeline(StandardScaler(), LogisticRegression(C=RETRAIN_C, max_iter=1000))


def _brier(p, y):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def quality_gate(cand_brier, inc_brier, base_brier):
    """Candidate must beat the incumbent AND not be worse than the historical-UP-rate
    baseline, both measured on the same newest labeled rows."""
    checks = {
        "beats_incumbent": cand_brier < inc_brier - MIN_IMPROVEMENT,
        "not_worse_than_baseline": cand_brier <= base_brier,
    }
    return all(checks.values()), {
        "candidate_brier": cand_brier, "incumbent_brier": inc_brier,
        "baseline_brier": base_brier, "min_improvement": MIN_IMPROVEMENT,
        "holdout_rows": HOLDOUT, "checks": checks,
    }


def promote(model, version, trained_through, extra=None):
    """Write artifact + manifest, switch the pointer, reload. If the reload fails,
    restore the previous pointer so the incumbent keeps serving."""
    model_dir = Path(api.MODEL_DIR)
    prev = aio.read_json(api.CURRENT_POINTER)
    path, sha = save_model(model, str(model_dir), version)
    manifest = {"version": version, "created_at": aio.now_utc(),
                "model_path": Path(path).name, "sha256": sha,
                "trained_through": trained_through, **(extra or {})}
    write_manifest(str(model_dir / f"{version}.manifest.json"), manifest)
    if prev:
        aio.write_json_atomic(model_dir / "previous.json", prev)
    aio.write_json_atomic(api.CURRENT_POINTER,
                          {"version": version, "path": Path(path).name, "sha256": sha})
    try:
        api.load_current_model()
    except Exception:
        if prev:
            aio.write_json_atomic(api.CURRENT_POINTER, prev)
            api.load_current_model()
        raise
    return sha, prev


def retrain(central, event_id, clean, as_of, trigger_id, data_sha):
    """Own thread. Outcomes: blocked (retried later), rejected, promoted, failed."""
    if not _train_lock.acquire(blocking=False):
        return
    st = _st()
    srv = serving()
    try:
        X, y = build_dataset(clean)
        common = {"trigger_evidence_id": trigger_id, "as_of": as_of,
                  "labeled_rows": len(X), "min_labeled": MIN_LABELED,
                  "label_cutoff": str(X.index[-1]) if len(X) else None}
        if len(X) < MIN_LABELED or srv["model"] is None:
            aio.log_event(central, event_id=event_id, action="TRAIN", outcome="BLOCKED",
                          model_version=srv["version"],
                          details={**common, "reason": "INSUFFICIENT_LABELED_DATA"
                                   if len(X) < MIN_LABELED else "NO_INCUMBENT"})
            return                       # retrain_pending stays True -> retried next event
        aio.log_event(central, event_id=event_id, action="TRAIN", outcome="STARTED",
                      model_version=srv["version"], details=common)
        h = HOLDOUT
        cand = _factory().fit(X.iloc[:-h], y.iloc[:-h])
        yte = y.iloc[-h:]
        cand_b = _brier(_proba_up(cand, X.iloc[-h:]), yte)
        inc_b = _brier(_proba_up(srv["model"], X.iloc[-h:]), yte)
        base_b = _brier(np.full(h, baseline_probability(y.iloc[:-h].to_numpy())), yte)
        passed, gate = quality_gate(cand_b, inc_b, base_b)
        aio.log_event(central, event_id=event_id, action="QUALITY_CHECK",
                      outcome="PASS" if passed else "FAIL", model_version=srv["version"],
                      details={**common, **gate})
        if not passed:
            api.RETRAINS.labels(outcome="rejected").inc()
            aio.log_event(central, event_id=event_id, action="REJECT",
                          outcome="INCUMBENT_KEPT", model_version=srv["version"],
                          details={**common, **gate, "incumbent": srv["version"]})
            st["retrain_pending"] = False
            return
        _, meta = train_final(clean)             # for the trained_through convention
        final = _factory().fit(X, y)
        version = f"nvda-auto-{as_of.replace('-', '')}-{uuid.uuid4().hex[:4]}"
        sha, prev = promote(final, version, meta["trained_through"], {
            "C": RETRAIN_C, "n_train": len(X), "features": list(X.columns),
            "data_sha256": data_sha, "trigger_evidence_id": trigger_id,
            "gate": gate, "source": "agent-retrain"})
        api.RETRAINS.labels(outcome="promoted").inc()
        aio.log_event(central, event_id=event_id, action="PROMOTE", outcome="SERVING",
                      model_version=version,
                      details={**common, "old_version": (prev or {}).get("version"),
                               "old_sha256": (prev or {}).get("sha256"),
                               "new_version": version, "new_sha256": sha,
                               "serving_version": api._state["model_version"], "gate": gate})
        st["retrain_pending"] = False
    except Exception as exc:
        api.RETRAINS.labels(outcome="failed").inc()
        aio.log_event(central, event_id=event_id, action="ERROR", outcome="RETRAIN_FAILED",
                      model_version=srv["version"], details={"error": repr(exc)[:300]})
        st["retrain_pending"] = False
    finally:
        _save()
        _train_lock.release()


def _maybe_retrain(central, event_id, as_of, clean, data_sha, d):
    st = _st()
    if d["detected"] and not st["drift_active"]:          # a NEW actionable alert
        st["trigger_id"] = aio.log_event(
            central, event_id=event_id, action="RETRAIN_REQUESTED", outcome="DRIFT_ALERT",
            model_version=serving()["version"],
            details={"statistic": d["statistic"], "threshold": d["threshold"],
                     "data_drift": d["data_drift"], "perf_drift": d["perf_drift"],
                     "perf_brier": d["perf_brier"]})
        st["retrain_pending"] = True
    st["drift_active"] = d["detected"]
    if st["retrain_pending"] and not _train_lock.locked():
        threading.Thread(target=retrain, daemon=True, name="retrain",
                         args=(central, event_id, list(clean), as_of,
                               st["trigger_id"], data_sha)).start()


# ---------------------------------------------------------------- one event
def build_payload(central, sess, snap):
    st = _st()
    roll = os.getenv("ROLL_NO", "")
    eid = sess["event_id"]
    bars = snap.get("bars") or []
    try:
        data_sha = aio.canonical_sha(bars)
    except (ValueError, TypeError):
        data_sha = None
    clean, report = validate_bars(bars, min_rows=MIN_ROWS)
    srv = serving()
    ver = srv["version"]
    ok_data = bool(report["decision"] == "OK" and report.get("latest_bar_valid")
                   and clean and clean[-1]["date"] == sess["as_of"])
    aio.log_event(central, event_id=eid, action="VALIDATE",
                  outcome="OK" if ok_data else "FAILED", model_version=ver,
                  details=dict(report))
    if not ok_data:
        api.VALIDATION_FAILURES.inc()
        d = {"detected": False}
        aio.log_event(central, event_id=eid, action="DRIFT_CHECK",
                      outcome="SKIPPED_INVALID_DATA", model_version=ver,
                      details={"reason": "malformed data is not evidence of drift"})
    else:
        update_labels(clean)
        d = check_drift(clean)
        aio.log_event(central, event_id=eid, action="DRIFT_CHECK",
                      outcome="DETECTED" if d["detected"] else
                      ("CLEAR" if d["evaluated"] else "NOT_EVALUATED"),
                      model_version=ver, details=d)
        _maybe_retrain(central, eid, sess["as_of"], clean, data_sha, d)
    api.DRIFT_DETECTED.set(1 if d["detected"] else 0)
    set_status(drift_detected=bool(d["detected"]), last_action="DRIFT_CHECK")

    common = dict(model_version=ver if srv["model"] else None,
                  model_sha256=srv["sha256"], trained_through=srv["trained_through"],
                  data_sha256=data_sha, drift_detected=d["detected"])

    def abstain(reason):
        aio.log_event(central, event_id=eid, action="ABSTAIN", outcome=reason,
                      model_version=ver, details={"reason_code": reason})
        return aio.make_envelope(roll, sess, status="ABSTAINED", reason_code=reason, **common)

    if not ok_data:
        return abstain("INSUFFICIENT_DATA" if "INSUFFICIENT" in str(report["decision"]).upper()
                       else "INVALID_DATA")
    if srv["model"] is None:
        return abstain("MODEL_UNAVAILABLE")
    try:
        p = predict_latest(srv["model"], clean)
        payload = aio.make_envelope(roll, sess, status="PREDICTED", probability_up=p, **common)
    except Exception as exc:
        aio.log_event(central, event_id=eid, action="ERROR", outcome="PREDICT_FAILED",
                      model_version=ver, details={"error": repr(exc)[:300]})
        return abstain("MODEL_UNAVAILABLE")
    st["pending"].append({"as_of": sess["as_of"], "target_date": sess["next_session"], "p": p})
    _save()
    aio.log_event(central, event_id=eid, action="PREDICT", outcome=payload["direction"],
                  model_version=ver, details={"probability_up": p})
    return payload


def handle_open(central, sess):
    eid, sid = sess["event_id"], sess["session_id"]
    path = aio.decision_path(sid, eid)
    rec = aio.read_json(path)
    if rec and rec["receipt"]:
        return                                   # already accepted: no second decision
    t0 = time.perf_counter()
    set_status(state="PROCESSING", last_event_id=eid)
    if rec is None:
        snap = central.get("/v1/bars", limit=BARS_LIMIT)
        if (snap.get("session_id"), snap.get("event_id"), snap.get("as_of")) != \
                (sid, eid, sess["as_of"]):
            return                               # event changed between requests: re-poll
        snap_path = aio.ev() / "snapshots" / path.name
        if not snap_path.exists():               # keep the ORIGINAL received snapshot
            aio.write_json_atomic(snap_path, snap)
        aio.log_event(central, event_id=eid, action="FETCH", outcome="OK",
                      model_version=serving()["version"],
                      details={"bars": len(snap.get("bars") or []), "as_of": sess["as_of"]})
        path = aio.get_or_create_decision(sid, eid, lambda: build_payload(central, sess, snap))
    receipt = aio.submit_prediction(central, path, sess.get("deadline_utc"),
                                    on_failure=api.SUBMISSION_FAILURES.inc)
    payload = aio.read_json(path)["payload"]
    if receipt:
        api.PREDICTIONS.labels(status=payload["status"]).inc()
        api.PREDICTION_LATENCY.observe(time.perf_counter() - t0)
        set_status(state="SUBMITTED", last_action="SUBMIT",
                   last_receipt_id=receipt["receipt_id"])
        aio.log_event(central, event_id=eid, action="SUBMIT", outcome="ACCEPTED",
                      model_version=payload["model_version"],
                      details={"receipt_id": receipt["receipt_id"], "status": payload["status"]})
    else:
        set_status(state="ERROR", last_action="SUBMIT")
        aio.log_event(central, event_id=eid, action="ERROR", outcome="SUBMIT_FAILED",
                      model_version=payload["model_version"], details={})


def handle_finished(central, sess):
    snap = central.get("/v1/bars", limit=BARS_LIMIT)
    clean, _ = validate_bars(snap.get("bars") or [], min_rows=MIN_ROWS)
    update_labels(clean)
    _save()
    aio.log_event(central, event_id=None, action="FETCH", outcome="FINISHED",
                  model_version=serving()["version"],
                  details={"as_of": sess.get("as_of"), "matured": len(_st()["matured"])})
    set_status(state="FINISHED", last_action="FETCH")


# ---------------------------------------------------------------- listener
def run_forever(central):
    threading.Thread(target=aio.evidence_worker, args=(central, _stop), daemon=True,
                     name="evidence").start()
    poll, finished = float(os.getenv("POLL_SECONDS", "5")), False
    while not _stop.is_set():
        if finished:
            _stop.wait(30)                       # prediction polling stopped; evidence continues
            continue
        try:
            sess = central.get("/v1/session")
            poll = float(sess.get("poll_seconds") or poll)
            if sess.get("session_id") != central.session_id:
                raise RuntimeError("session_id mismatch")
            phase = sess.get("phase")
            if phase == "OPEN":
                handle_open(central, sess)
            elif phase == "FINISHED":
                handle_finished(central, sess)
                finished = True
            else:
                set_status(state=phase)
        except Exception as exc:                 # keep listening whatever happens
            set_status(state="ERROR")
            aio.log_event(central, event_id=None, action="ERROR", outcome=type(exc).__name__,
                          details={"error": str(exc)[:300]})
        _stop.wait(poll)


def start():
    """Called from API startup in replay mode. Idempotent."""
    global _started
    if _started:
        return
    _started = True
    central = aio.Central(os.environ["MARKET_API_URL"], os.environ["MARKET_API_TOKEN"],
                          os.environ["SESSION_ID"], os.getenv("ROLL_NO", ""))
    threading.Thread(target=run_forever, args=(central,), daemon=True, name="agent").start()