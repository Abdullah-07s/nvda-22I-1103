import numpy as np
import pandas as pd
import pytest

from src.features import build_dataset, build_features
from src.train import baseline_probability, walk_forward_splits


def synthetic_bars(n=300, seed=0):
    rng = np.random.default_rng(seed)
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    dates = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    bars = []
    for d, p in zip(dates, price):
        bars.append({
            "date": d, "open": float(p), "high": float(p * 1.01),
            "low": float(p * 0.99), "close": float(p),
            "volume": int(rng.integers(1_000, 5_000)),
        })
    return bars


def test_features_do_not_depend_on_future_rows_truncation():
    bars = synthetic_bars()
    full = build_features(bars)
    prefix = build_features(bars[:200])
    pd.testing.assert_frame_equal(full.loc[prefix.index], prefix)


def test_changing_future_prices_does_not_change_past_features():
    bars = synthetic_bars()
    cut = 200
    altered = [dict(b) for b in bars]
    for b in altered[cut:]:
        for k in ("open", "high", "low", "close"):
            b[k] *= 5
        b["volume"] *= 10
    a = build_features(bars)
    b2 = build_features(altered)
    past = [d for d in a.index if d < bars[cut]["date"]]
    assert len(past) > 100
    pd.testing.assert_frame_equal(a.loc[past], b2.loc[past])


def test_dataset_drops_last_row_and_labels_match_next_close():
    bars = synthetic_bars(120)
    X, y = build_dataset(bars)
    dates = [b["date"] for b in bars]
    closes = {b["date"]: b["close"] for b in bars}
    assert X.index[-1] == dates[-2]
    assert len(X) == len(y)
    assert set(y.unique()) <= {0, 1}
    for d in list(X.index)[-20:]:
        i = dates.index(d)
        assert y.loc[d] == int(closes[dates[i + 1]] > closes[d])


def test_walk_forward_is_strictly_chronological():
    splits = walk_forward_splits(n_rows=400, n_splits=5, min_train=100)
    assert len(splits) == 5
    for tr, te in splits:
        assert len(tr) >= 100
        assert tr.max() < te.min()
        assert list(tr) == sorted(tr)
    for (_, a), (_, b) in zip(splits, splits[1:]):
        assert a.max() < b.min()


def test_baseline_is_clipped():
    assert baseline_probability([1] * 100) == 0.95
    assert baseline_probability([0] * 100) == 0.05


def test_baseline_uses_only_last_60_labels():
    assert baseline_probability([0] * 100 + [1] * 60) == 0.95


def test_baseline_ignores_none():
    assert baseline_probability([1, 0, 1, None]) == pytest.approx(2 / 3)