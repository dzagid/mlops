import numpy as np
import pandas as pd
import pytest

from train import CANDIDATES, FEATURES, build_model, evaluate, load_data


def test_metrics_in_rubles():
    scores = evaluate([10, 20], [13, 16])
    assert scores["mae"] == 3.5
    assert scores["rmse"] == pytest.approx(np.sqrt(12.5))
    assert scores["r2"] == 0.5


@pytest.mark.parametrize("name", CANDIDATES)
def test_candidate_returns_rubles(name):
    x = pd.DataFrame([
        [35, 10, 1, 0, 0, True, False],
        [55, 16, 0, 1, 0, False, False],
        [70, 5, 0, 0, 1, False, True],
    ], columns=FEATURES)
    y = np.array([12e6, 18e6, 24e6])
    values = build_model(name).fit(x, y).predict(x)
    assert values.shape == (3,)
    assert np.isfinite(values).all()
    assert (values > 1e6).all()


def test_duplicate_ids_rejected(tmp_path):
    df = pd.DataFrame(1, index=range(60), columns=["id", *FEATURES, "price"])
    path = tmp_path / "duplicate.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="ID"):
        load_data(path)
