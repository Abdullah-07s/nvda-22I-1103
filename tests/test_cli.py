from src.cli import load_bars, make_factory


def test_factory_uses_requested_c():
    model = make_factory(0.01)()
    assert model.named_steps["logisticregression"].C == 0.01


def test_one_blank_volume_does_not_poison_other_rows(tmp_path):
    csv = tmp_path / "bars.csv"
    csv.write_text(
        "date,open,high,low,close,volume\n"
        "2025-03-06,120,124,119,123,1000\n"
        "2025-03-07,123,126,122,125,\n"
    )
    first, second = load_bars(csv)
    assert type(first["volume"]) is int
    assert second["volume"] is None