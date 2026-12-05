"""Phase 11a: drift / bias detection.

Two independent detectors, both pure functions (no I/O, no clock, no globals
that can be changed at runtime):

* data drift   : two-sample Kolmogorov-Smirnov distance between a REFERENCE
                 window and the RECENT window, on three stationary features
                 (log return, log intraday range, log volume relative to its
                 trailing median).
* performance  : on MATURED predictions of the currently serving model only
                 (labels that have actually become known), Brier score vs a
                 causal base-rate baseline, plus calibration bias.

Malformed data is NOT drift. Call these only on bars that already passed
src/validation.py; invalid snapshots are a data-quality event.

All thresholds are module constants. They are the frozen policy: do not read
them from the environment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# FROZEN POLICY (justify each value in DECISIONS.md)
# ----------------------------------------------------------------------------
REF_WINDOW = 250          # ~1 trading year of reference rows (initial deployment)
REF_MIN = 40              # fewest reference rows we will compare against
RECENT_WINDOW = 40        # most recent rows after the reference end
RECENT_MIN = 30           # fewest recent rows needed to call drift
REL_VOL_LOOKBACK = 60     # trailing-median window for relative volume
KS_ALPHA = 0.001          # per-feature significance (3 features -> ~0.3% family-wise)
KS_FLOOR = 0.30          # never flag below this distance (vol clustering inflates
                          # false positives of the iid KS test)
PERF_WINDOW = 30          # matured predictions looked at
PERF_MIN = 30             # fewest matured predictions needed
BRIER_MARGIN = 0.03       # model Brier may exceed baseline Brier by at most this
BIAS_LIMIT = 0.25         # |mean(p) - mean(y)| limit (~2.8 sigma at n=30)
BASELINE_CLIP = (0.05, 0.95)
BASELINE_LOOKBACK = 60    # same rule as the instructor's scoring baseline

FEATURES = ("ret", "rng", "relvol")


# ----------------------------------------------------------------------------
# Result containers
# ----------------------------------------------------------------------------
@dataclass
class DataDriftResult:
    status: str                       # DETECTED | CLEAR | INSUFFICIENT
    n_reference: int = 0
    n_recent: int = 0
    reference_end: str | None = None
    statistics: dict = field(default_factory=dict)   # feature -> KS distance
    threshold: float | None = None
    triggered_features: list = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return self.status == "DETECTED"


@dataclass
class PerfDriftResult:
    status: str                       # DETECTED | CLEAR | INSUFFICIENT
    n: int = 0
    model_brier: float | None = None
    baseline_brier: float | None = None
    bias: float | None = None
    reasons: list = field(default_factory=list)

    @property
    def detected(self) -> bool:
        return self.status == "DETECTED"


@dataclass
class DriftReport:
    data: DataDriftResult
    perf: PerfDriftResult

    @property
    def detected(self) -> bool:
        return self.data.detected or self.perf.detected

    @property
    def status(self) -> str:
        if self.detected:
            return "DETECTED"
        if self.data.status == "INSUFFICIENT" and self.perf.status == "INSUFFICIENT":
            return "INSUFFICIENT"
        return "CLEAR"

    def to_details(self) -> dict:
        """JSON-safe dict for agent_events / central evidence `details`."""
        d, p = self.data, self.perf
        return {
            "kinds": [k for k, r in (("data", d), ("performance", p)) if r.detected],
            "data": {
                "status": d.status,
                "statistics": {k: round(v, 4) for k, v in d.statistics.items()},
                "threshold": None if d.threshold is None else round(d.threshold, 4),
                "triggered_features": d.triggered_features,
                "n_reference": d.n_reference,
                "n_recent": d.n_recent,
                "reference_end": d.reference_end,
            },
            "performance": {
                "status": p.status,
                "n": p.n,
                "model_brier": _r(p.model_brier),
                "baseline_brier": _r(p.baseline_brier),
                "bias": _r(p.bias),
                "limits": {"brier_margin": BRIER_MARGIN, "bias_limit": BIAS_LIMIT},
                "reasons": p.reasons,
            },
        }


def _r(x):
    return None if x is None else round(float(x), 5)


# ----------------------------------------------------------------------------
# Data drift
# ----------------------------------------------------------------------------
def drift_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Stationary per-row features, using only information up to each row.

    `relvol` uses the PREVIOUS 60 rows' median (shifted), so a row never sees
    itself or the future.
    """
    df = bars.sort_values("date", kind="stable").reset_index(drop=True)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float).clip(lower=1.0)
    med = vol.shift(1).rolling(REL_VOL_LOOKBACK, min_periods=REL_VOL_LOOKBACK).median()
    out = pd.DataFrame({"date": df["date"].astype(str)})
    out["ret"] = np.log(close / close.shift(1))
    out["rng"] = np.log(df["high"].astype(float) / df["low"].astype(float))
    out["relvol"] = np.log(vol / med)
    return out.replace([np.inf, -np.inf], np.nan)


def ks_statistic(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sample KS distance (max |ECDF_a - ECDF_b|), numpy only."""
    a = np.sort(np.asarray(a, dtype=float))
    b = np.sort(np.asarray(b, dtype=float))
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / a.size
    cdf_b = np.searchsorted(b, allv, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_threshold(n: int, m: int, alpha: float = KS_ALPHA) -> float:
    """Asymptotic KS critical distance, floored at KS_FLOOR."""
    c = math.sqrt(-0.5 * math.log(alpha / 2.0))
    return max(KS_FLOOR, c * math.sqrt((n + m) / (n * m)))


def detect_data_drift(
    bars: pd.DataFrame, reference_end: str, reference_len: int = REF_WINDOW
) -> DataDriftResult:
    """Compare the `reference_len` rows ending at `reference_end` (inclusive)
    with the last RECENT_WINDOW rows strictly after it."""
    feats = drift_features(bars)
    ref = feats[feats["date"] <= reference_end].dropna().tail(reference_len)
    rec = feats[feats["date"] > reference_end].dropna().tail(RECENT_WINDOW)
    res = DataDriftResult(
        status="INSUFFICIENT",
        n_reference=len(ref),
        n_recent=len(rec),
        reference_end=reference_end,
    )
    if len(ref) < REF_MIN or len(rec) < RECENT_MIN:
        return res
    thr = ks_threshold(len(ref), len(rec))
    stats = {f: ks_statistic(ref[f].to_numpy(), rec[f].to_numpy()) for f in FEATURES}
    res.statistics = stats
    res.threshold = thr
    res.triggered_features = [f for f, v in stats.items() if v > thr]
    res.status = "DETECTED" if res.triggered_features else "CLEAR"
    return res


# ----------------------------------------------------------------------------
# Performance / bias drift
# ----------------------------------------------------------------------------
def baseline_probability(labels: Sequence[int]) -> float:
    """Historical UP fraction over the last BASELINE_LOOKBACK labels, clipped."""
    y = np.asarray(list(labels)[-BASELINE_LOOKBACK:], dtype=float)
    if y.size == 0:
        return 0.5
    return float(np.clip(y.mean(), *BASELINE_CLIP))


def detect_performance_drift(
    matured: Sequence[tuple[float, int]], baseline_p: float
) -> PerfDriftResult:
    """`matured` = chronological (probability_up, outcome 0/1) pairs for the
    CURRENTLY SERVING model only. Abstentions and unmatured events excluded."""
    pairs = list(matured)[-PERF_WINDOW:]
    res = PerfDriftResult(status="INSUFFICIENT", n=len(pairs))
    if len(pairs) < PERF_MIN:
        return res
    p = np.array([a for a, _ in pairs], dtype=float)
    y = np.array([b for _, b in pairs], dtype=float)
    res.model_brier = float(np.mean((p - y) ** 2))
    res.baseline_brier = float(np.mean((baseline_p - y) ** 2))
    res.bias = float(p.mean() - y.mean())
    if res.model_brier > res.baseline_brier + BRIER_MARGIN:
        res.reasons.append("brier_worse_than_baseline")
    if abs(res.bias) > BIAS_LIMIT:
        res.reasons.append("calibration_bias")
    res.status = "DETECTED" if res.reasons else "CLEAR"
    return res


def check_drift(
    bars: pd.DataFrame,
    reference_end: str,
    reference_len: int,
    matured: Sequence[tuple[float, int]],
    baseline_p: float,
) -> DriftReport:
    return DriftReport(
        data=detect_data_drift(bars, reference_end, reference_len),
        perf=detect_performance_drift(matured, baseline_p),
    )