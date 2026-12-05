import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss,
)
from src.features import build_dataset, build_features
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def default_model():
    """Return a new, unfitted model. Scaling is fitted on training data only."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))


def _proba_up(model, X):
    """Return P(label == 1) for each row of X."""
    up_column = list(model.classes_).index(1)
    return model.predict_proba(X)[:, up_column]


def baseline_probability(labels):
    """Mean of the last 60 non-missing labels, clipped to [0.05, 0.95]."""
    known = [v for v in labels if v is not None and not pd.isna(v)]
    recent = known[-60:]
    if not recent:
        return 0.5  # no history: no preference either way
    return float(np.clip(np.mean(recent), 0.05, 0.95))


def walk_forward_splits(n_rows, n_splits=5, min_train=100):
    """Return a list of (train_idx, test_idx) arrays with an expanding window."""
    if n_splits < 1 or min_train < 1:
        raise ValueError("n_splits and min_train must be at least 1")
    block = (n_rows - min_train) // n_splits
    if block < 1:
        raise ValueError(
            f"need at least {min_train + n_splits} rows, got {n_rows}"
        )
    splits = []
    for k in range(n_splits):
        start = min_train + k * block
        splits.append((np.arange(0, start), np.arange(start, start + block)))
    return splits


def evaluate(model_factory, X, y):
    """Walk-forward evaluation on out-of-sample probabilities."""
    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("X and y must be aligned")

    y_true, probs, base_probs = [], [], []
    for train_idx, test_idx in walk_forward_splits(len(X)):
        y_train = y.iloc[train_idx]
        if y_train.nunique() < 2:
            # A classifier can't learn from one class; fall back to the baseline.
            p = np.full(len(test_idx), baseline_probability(y_train))
        else:
            model = model_factory()
            model.fit(X.iloc[train_idx], y_train)
            p = _proba_up(model, X.iloc[test_idx])

        probs.extend(p)
        y_true.extend(y.iloc[test_idx])
        # Rolling baseline: only labels strictly before row i.
        base_probs.extend(baseline_probability(y.iloc[:i]) for i in test_idx)

    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs > 0.5).astype(int)

    brier = float(brier_score_loss(y_true, probs))
    baseline_brier = float(brier_score_loss(y_true, base_probs))

    return {
        "brier": brier,
        "log_loss": float(log_loss(y_true, probs, labels=[0, 1])),
        "accuracy": float(accuracy_score(y_true, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "baseline_brier": baseline_brier,
        "skill": 1.0 - brier / baseline_brier,  # > 0 beats the baseline
    }


def train_final(clean_bars):
    """Fit the model on all labeled rows. Return (model, meta)."""
    X, y = build_dataset(clean_bars)
    if y.nunique() < 2:
        raise ValueError("training needs labeled rows from both classes")

    model = default_model()
    model.fit(X, y)

    meta = {
        # The last bar's close defined the previous row's label.
        "trained_through": max(bar["date"] for bar in clean_bars),
        "n_train": int(len(X)),
        "features": list(X.columns),
    }
    return model, meta


def predict_latest(model, clean_bars):
    """Return probability_up for the latest bar only."""
    features = build_features(clean_bars)
    latest_date = max((bar["date"] for bar in clean_bars), default=None)
    if features.empty or features.index[-1] != latest_date:
        # Never silently predict from an older row.
        raise ValueError("features are unavailable for the latest bar")
    return float(_proba_up(model, features.iloc[[-1]])[0])