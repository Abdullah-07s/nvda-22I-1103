"""Phase 11b: drift -> retrain -> quality gate -> promote / reject / fallback.

The controller owns POLICY and STATE only. Everything that touches your
existing code is injected as a callable, so it is testable with fakes and you
wire it to src/train.py and src/model_store.py in one place:

    train_fn(train_through_label_date, holdout_dates) -> Candidate
    incumbent_proba_fn(holdout_dates)                 -> np.ndarray | None
    activate_fn(candidate)                            -> None   (make it serve)
    serving_version_fn()                              -> str    (what serves NOW)
    rollback_fn(previous_version)                     -> None
    emit(**evidence)                                  -> None   (agent_events + central outbox)
    on_outcome(outcome)                               -> None   (bump nvda_model_retrains_total)

Guarantees:
  * every NEW actionable drift alert creates exactly one retrain request
  * insufficient labeled data -> TRAIN/BLOCKED recorded, request stays pending,
    retried automatically on every later event
  * only a candidate that passes the fixed gate becomes the serving model, and
    only after `serving_version_fn()` confirms it is actually serving
  * a failed/rejected candidate never replaces the incumbent; a failed
    activation is rolled back
  * state survives restarts (atomic JSON) and a repeated event_id is a no-op
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pandas as pd

try:  # inside the repo package (src/)
    from .drift import (
        BASELINE_CLIP, BASELINE_LOOKBACK, RECENT_WINDOW, REF_WINDOW,
        DriftReport, baseline_probability, check_drift,
    )
except ImportError:  # flat layout (standalone test run)
    from drift import (
        BASELINE_CLIP, BASELINE_LOOKBACK, RECENT_WINDOW, REF_WINDOW,
        DriftReport, baseline_probability, check_drift,
    )

# ----------------------------------------------------------------------------
# FROZEN POLICY (justify each value in DECISIONS.md)
# ----------------------------------------------------------------------------
HOLDOUT = 40                  # newest labeled rows reserved for the gate, never fitted
MIN_TRAIN_LABELS = 500        # fewest labeled rows a candidate may be fitted on
MIN_NEW_LABELS = 20           # fewest labels newer than the serving model's cutoff
COOLDOWN_EVENTS = 20          # no new retrain request sooner than this after an attempt
GATE_MIN_HOLDOUT = 40         # fewest holdout rows for a valid gate decision
GATE_MIN_IMPROVEMENT = 0.002  # candidate Brier must beat incumbent by this much
GATE_BASELINE_TOL = 0.005     # candidate Brier may not exceed baseline by more than this
LOGLOSS_EPS = 1e-6


# ----------------------------------------------------------------------------
# Quality gate (pure)
# ----------------------------------------------------------------------------
def brier(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def logloss(y, p) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), LOGLOSS_EPS, 1 - LOGLOSS_EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


@dataclass
class GateResult:
    passed: bool
    failures: list
    metrics: dict
    criteria: dict

    def to_details(self) -> dict:
        return {
            "passed": self.passed,
            "failures": self.failures,
            "metrics": self.metrics,
            "criteria": self.criteria,
        }


def quality_gate(y, p_cand, p_inc: Optional[Sequence[float]], p_base: float) -> GateResult:
    """Chronological holdout comparison. All inputs refer to the SAME rows."""
    y = np.asarray(y, dtype=float)
    p_cand = np.asarray(p_cand, dtype=float)
    criteria = {
        "min_holdout": GATE_MIN_HOLDOUT,
        "min_improvement_brier": GATE_MIN_IMPROVEMENT,
        "baseline_tolerance_brier": GATE_BASELINE_TOL,
        "logloss_not_worse_than_incumbent": True,
        "probabilities_finite_in_0_1": True,
    }
    failures: list[str] = []
    metrics: dict = {"n_holdout": int(y.size)}

    if y.size < GATE_MIN_HOLDOUT:
        failures.append("holdout_too_small")
    if p_cand.shape != y.shape or not np.all(np.isfinite(p_cand)) \
            or np.any(p_cand < 0) or np.any(p_cand > 1):
        failures.append("candidate_probabilities_invalid")
        return GateResult(False, failures, metrics, criteria)
    if y.size == 0:
        return GateResult(False, failures, metrics, criteria)

    cb = brier(y, p_cand)
    bb = brier(y, np.full_like(y, p_base))
    metrics.update({"candidate_brier": round(cb, 5), "baseline_brier": round(bb, 5),
                    "candidate_logloss": round(logloss(y, p_cand), 5),
                    "baseline_p": round(float(p_base), 4)})

    if cb > bb + GATE_BASELINE_TOL:
        failures.append("worse_than_baseline")

    if p_inc is None:
        metrics["incumbent_available"] = False
    else:
        p_inc = np.asarray(p_inc, dtype=float)
        if p_inc.shape != y.shape or not np.all(np.isfinite(p_inc)):
            metrics["incumbent_available"] = False
        else:
            ib = brier(y, p_inc)
            il = logloss(y, p_inc)
            metrics.update({"incumbent_available": True,
                            "incumbent_brier": round(ib, 5),
                            "incumbent_logloss": round(il, 5)})
            if cb > ib - GATE_MIN_IMPROVEMENT:
                failures.append("not_better_than_incumbent")
            if logloss(y, p_cand) > il:
                failures.append("logloss_worse_than_incumbent")

    return GateResult(not failures, failures, metrics, criteria)


# ----------------------------------------------------------------------------
# Candidate returned by train_fn
# ----------------------------------------------------------------------------
@dataclass
class Candidate:
    version: str                       # e.g. "nvda-v3"; must be unique per artifact
    model_path: str
    model_sha256: str
    trained_through: str               # latest date of ANY row/label used in fitting
    data_sha256: str | None
    holdout_proba: Sequence[float]     # P(UP) on `holdout_dates`, same order
    mlflow_run_id: str | None = None
    data_version: str | None = None    # DVC revision / md5
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------
# Controller
# ----------------------------------------------------------------------------
class RetrainController:
    def __init__(
        self,
        state_path: str,
        *,
        emit: Callable[..., None],
        train_fn: Callable[[str, list], Candidate],
        incumbent_proba_fn: Callable[[list], Optional[np.ndarray]],
        activate_fn: Callable[[Candidate], None],
        serving_version_fn: Callable[[], str],
        rollback_fn: Callable[[str], None],
        on_outcome: Callable[[str], None] = lambda outcome: None,
        initial_reference_end: str | None = None,
    ):
        self.state_path = state_path
        self.emit_cb = emit
        self.train_fn = train_fn
        self.incumbent_proba_fn = incumbent_proba_fn
        self.activate_fn = activate_fn
        self.serving_version_fn = serving_version_fn
        self.rollback_fn = rollback_fn
        self.on_outcome = on_outcome
        self.state = self._load(initial_reference_end)

    # ---- persistence -------------------------------------------------------
    def _load(self, initial_reference_end):
        if os.path.exists(self.state_path):
            with open(self.state_path, encoding="utf-8") as f:
                return json.load(f)
        return {
            "event_count": 0,
            "last_event_id": None,
            "last_result": None,
            "pending": False,
            "trigger_id": None,
            "drifting": False,
            "last_attempt_count": None,
            "ref_end_date": initial_reference_end,
            "ref_len": REF_WINDOW,
            "evidence_seq": 0,
        }

    def _save(self):
        d = os.path.dirname(self.state_path) or "."
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.state, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.state_path)

    def _emit(self, event_id, action, outcome, details, model_version):
        self.state["evidence_seq"] += 1
        self.emit_cb(
            event_id=event_id,
            evidence_id=f"{event_id}-{action.lower()}-{self.state['evidence_seq']}"[:128],
            action=action,
            outcome=outcome,
            model_version=model_version,
            details=details,
        )

    # ---- main entry --------------------------------------------------------
    def on_event(
        self,
        *,
        event_id: str,
        as_of: str,
        bars: pd.DataFrame,          # validated, canonical, ascending
        labels: pd.DataFrame,        # columns: date (str), y (0/1); only MATURED labels
        matured: Sequence[tuple[float, int]],   # (p, y) for the serving model only
        serving_version: str,
        serving_trained_through: str,
    ) -> dict:
        """Call once per new event AFTER validation and BEFORE predicting.
        Returns {"drift_detected": bool, ...}; the same event_id returns the
        cached result without any side effects."""
        st = self.state
        if event_id == st["last_event_id"] and st["last_result"] is not None:
            return st["last_result"]

        st["event_count"] += 1
        labels = labels.sort_values("date").reset_index(drop=True)
        base_p = baseline_probability(labels["y"].tolist())

        report: DriftReport = check_drift(
            bars, st["ref_end_date"], st["ref_len"], matured, base_p
        )
        self._emit(event_id, "DRIFT_CHECK", report.status, report.to_details(),
                   serving_version)

        if not report.detected:
            st["drifting"] = False
        else:
            cooled = (st["last_attempt_count"] is None or
                      st["event_count"] - st["last_attempt_count"] >= COOLDOWN_EVENTS)
            if not st["pending"] and cooled:
                st["pending"] = True
                st["trigger_id"] = f"{event_id}-drift-trigger"
                self._emit(event_id, "RETRAIN_REQUESTED", "REQUESTED", {
                    "trigger_evidence_id": st["trigger_id"],
                    "drift": report.to_details(),
                }, serving_version)
            st["drifting"] = True

        outcome = None
        if st["pending"]:
            outcome = self._attempt(event_id, as_of, bars, labels, serving_version,
                                    serving_trained_through, base_p)

        result = {
            "drift_detected": bool(report.detected),
            "drift_status": report.status,
            "retrain_outcome": outcome,        # None | BLOCKED | PROMOTED | REJECTED | FAILED
            "pending_retrain": bool(st["pending"]),
        }
        st["last_event_id"] = event_id
        st["last_result"] = result
        self._save()
        return result

    # ---- retrain attempt ---------------------------------------------------
    def _attempt(self, event_id, as_of, bars, labels, serving_version,
                 serving_trained_through, _base_p_all) -> str:
        st = self.state
        trigger = st["trigger_id"]
        n = len(labels)
        n_train = n - HOLDOUT
        new_labels = int((labels["date"] >= serving_trained_through).sum())

        reasons = []
        if n_train < MIN_TRAIN_LABELS:
            reasons.append("too_few_training_labels")
        if new_labels < MIN_NEW_LABELS:
            reasons.append("too_few_new_labels_since_serving_cutoff")
        if reasons:
            self._emit(event_id, "TRAIN", "BLOCKED", {
                "trigger_evidence_id": trigger, "reasons": reasons,
                "training_labels": max(n_train, 0), "required_training_labels": MIN_TRAIN_LABELS,
                "new_labels": new_labels, "required_new_labels": MIN_NEW_LABELS,
                "label_cutoff": None if n == 0 else labels["date"].iloc[-1],
                "resumes_automatically": True,
            }, serving_version)
            return "BLOCKED"

        hold = labels.iloc[-HOLDOUT:]
        holdout_dates = hold["date"].tolist()
        y_hold = hold["y"].to_numpy(dtype=float)
        # Fit uses labels strictly before the holdout; the last fitted label's
        # target is the close on holdout_dates[0], so that is the honest cutoff.
        train_through = holdout_dates[0]
        base_p = baseline_probability(labels["y"].iloc[:n_train].tolist())

        # ---- TRAIN ----
        try:
            cand = self.train_fn(train_through, holdout_dates)
            p_cand = np.asarray(cand.holdout_proba, dtype=float)
        except Exception as exc:  # noqa: BLE001 - any failure keeps the incumbent
            self._emit(event_id, "ERROR", "TRAIN_EXCEPTION",
                       {"trigger_evidence_id": trigger, "error": repr(exc)[:500]},
                       serving_version)
            return self._finish(event_id, "FAILED", serving_version)

        if cand.trained_through > as_of:
            self._emit(event_id, "ERROR", "CUTOFF_AFTER_AS_OF", {
                "trigger_evidence_id": trigger, "trained_through": cand.trained_through,
                "as_of": as_of}, serving_version)
            return self._finish(event_id, "FAILED", serving_version)

        self._emit(event_id, "TRAIN", "COMPLETED", {
            "trigger_evidence_id": trigger, "candidate_version": cand.version,
            "model_sha256": cand.model_sha256, "trained_through": cand.trained_through,
            "label_cutoff": train_through, "data_version": cand.data_version,
            "data_sha256": cand.data_sha256, "mlflow_run_id": cand.mlflow_run_id,
            "training_labels": n_train, "holdout_rows": len(holdout_dates),
        }, serving_version)

        # ---- QUALITY CHECK ----
        try:
            p_inc = self.incumbent_proba_fn(holdout_dates)
        except Exception:  # noqa: BLE001
            p_inc = None
        gate = quality_gate(y_hold, p_cand, p_inc, base_p)
        gd = gate.to_details()
        gd.update({"trigger_evidence_id": trigger, "candidate_version": cand.version,
                   "incumbent_version": serving_version})
        self._emit(event_id, "QUALITY_CHECK", "PASSED" if gate.passed else "FAILED",
                   gd, serving_version)

        if not gate.passed:
            self._emit(event_id, "REJECT", "REJECTED", {
                "trigger_evidence_id": trigger, "candidate_version": cand.version,
                "candidate_sha256": cand.model_sha256, "failures": gate.failures,
                "still_serving": serving_version}, serving_version)
            return self._finish(event_id, "REJECTED", serving_version)

        # ---- PROMOTE (with verification and fallback) ----
        try:
            self.activate_fn(cand)
            now_serving = self.serving_version_fn()
            if now_serving != cand.version:
                raise RuntimeError(
                    f"activation not effective: serving={now_serving} expected={cand.version}")
        except Exception as exc:  # noqa: BLE001
            try:
                self.rollback_fn(serving_version)
                restored = self.serving_version_fn()
            except Exception as rb_exc:  # noqa: BLE001
                restored = f"ROLLBACK_FAILED:{rb_exc!r}"[:200]
            self._emit(event_id, "ERROR", "ACTIVATION_FAILED", {
                "trigger_evidence_id": trigger, "candidate_version": cand.version,
                "error": repr(exc)[:500], "rolled_back_to": serving_version,
                "serving_after_rollback": restored}, serving_version)
            return self._finish(event_id, "FAILED", serving_version)

        self._emit(event_id, "PROMOTE", "PROMOTED", {
            "trigger_evidence_id": trigger, "old_version": serving_version,
            "new_version": cand.version, "new_model_sha256": cand.model_sha256,
            "trained_through": cand.trained_through, "data_version": cand.data_version,
            "mlflow_run_id": cand.mlflow_run_id, "serving_verified": True,
            "gate": gate.metrics}, cand.version)
        # New model is judged against the regime it was validated on, not the old one.
        st["ref_end_date"] = as_of
        st["ref_len"] = RECENT_WINDOW
        st["drifting"] = False
        return self._finish(event_id, "PROMOTED", cand.version)

    def _finish(self, event_id, outcome, model_version) -> str:
        st = self.state
        st["pending"] = False
        st["last_attempt_count"] = st["event_count"]
        self.on_outcome({"PROMOTED": "promoted", "REJECTED": "rejected",
                         "FAILED": "failed"}[outcome])
        return outcome