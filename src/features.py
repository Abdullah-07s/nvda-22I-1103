import pandas as pd

FEATURE_COLS = [
    "ret_1", "ret_2", "ret_3", "ret_5",
    "ret_mean_5", "ret_mean_10",
    "ret_std_10", "ret_std_20",
    "vol_ratio_20", "range_pct", "close_vs_ma20",
]

PRICE_COLS = ["open", "high", "low", "close", "volume"]


def _to_frame(clean_bars):
    """Return the bars as a float DataFrame indexed by date string, ascending."""
    df = pd.DataFrame(clean_bars, columns=["date"] + PRICE_COLS)
    return df.set_index("date").sort_index().astype(float)


def build_features(clean_bars):
    """Return a DataFrame indexed by date string (ascending), columns FEATURE_COLS.
    Row t uses rows <= t only. Rows with any NaN feature (warm-up) are dropped.
    """
    df = _to_frame(clean_bars)
    close = df["close"]
    feats = pd.DataFrame(index=df.index)

    for k in (1, 2, 3, 5):
        feats[f"ret_{k}"] = close.pct_change(k)

    ret = feats["ret_1"]
    for w in (5, 10):
        feats[f"ret_mean_{w}"] = ret.rolling(w).mean()
    for w in (10, 20):
        feats[f"ret_std_{w}"] = ret.rolling(w).std()

    # Today's volume relative to the trailing 20-bar average (including today).
    feats["vol_ratio_20"] = df["volume"] / df["volume"].rolling(20).mean()
    feats["range_pct"] = (df["high"] - df["low"]) / close
    feats["close_vs_ma20"] = close / close.rolling(20).mean() - 1

    feats = feats.replace([float("inf"), float("-inf")], float("nan"))
    return feats[FEATURE_COLS].dropna()


def make_labels(close):
    """y[t] = 1 if close[t+1] > close[t], else 0. The last bar is excluded.
    Looking forward is correct for labels, never for features.
    """
    next_close = close.shift(-1)
    return (next_close > close).iloc[:-1].astype(int)


def build_dataset(clean_bars):
    """Return (X, y), aligned by date. The last bar has no label."""
    features = build_features(clean_bars)
    labels = make_labels(_to_frame(clean_bars)["close"])

    # Align by date, so the final bar is removed only if it is present.
    dates = features.index.intersection(labels.index)
    X = features.loc[dates]
    y = labels.loc[dates].astype(int)
    return X, y