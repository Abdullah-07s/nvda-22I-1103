from src.labels import make_labels

def test_brief_example_and_tie_and_unlabeled_last():
    closes = [123, 125, 121, 121]
    assert make_labels(closes) == [1, 0, 0, None]