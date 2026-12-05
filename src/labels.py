def make_labels(closes):
    """Label t as 1 if closes[t+1] > closes[t], else 0 (ties are DOWN).
    The last element has no known next close, so its label is None."""
    labels = []
    for t in range(len(closes)):
        if t == len(closes) - 1:
            labels.append(None)
        else:
            labels.append(1 if closes[t + 1] > closes[t] else 0)
    return labels