import math

import pytest

from src.features import build_dataset, make_labels as series_labels
from src.labels import make_labels as list_labels
from src.train import default_model, evaluate, predict_latest, train_final
from tests.test_leakage import synthetic_bars


def test_label_implementations_agree():
    bars = synthetic_bars(120)
    closes = [b["close"] for b in bars]
    import pandas as pd
    from_series = series_labels(pd.Series(closes)).tolist()
    assert list_labels(closes)[:-1] == from_series
    assert list_labels(closes)[-1] is None


def test_trained_through_is_last_bar_date_and_not_after_as_of():
    bars = synthetic_bars(200)
    model, meta = train_final(bars)
    assert meta["trained_through"] == bars[-1]["date"]
    assert meta["trained_through"] <= bars[-1]["date"]
    assert meta["n_train"] > 0


def test_predict_latest_is_a_probability():
    bars = synthetic_bars(200)
    model, _ = train_final(bars)
    p = predict_latest(model, bars)
    assert math.isfinite(p) and 0.0 <= p <= 1.0


def test_predict_latest_refuses_when_features_missing():
    bars = synthetic_bars(200)
    model, _ = train_final(bars)
    with pytest.raises(ValueError):
        predict_latest(model, bars[:10])


def test_train_final_needs_both_classes():
    bars = synthetic_bars(200)
    for i, b in enumerate(bars):
        p = 100.0 + i
        b.update(open=p, high=p + 1, low=p - 1, close=p)
    with pytest.raises(ValueError):
        train_final(bars)


def test_evaluate_reports_finite_metrics():
    X, y = build_dataset(synthetic_bars(300))
    res = evaluate(default_model, X, y)
    for key in ("brier", "log_loss", "accuracy", "balanced_accuracy",
                "baseline_brier", "skill"):
        assert math.isfinite(res[key])
    assert 0.0 <= res["accuracy"] <= 1.0