import duckdb

from lakehouse.config import ROOT
from lakehouse.generator import generate
from lakehouse.model import FraudModel, expected_cost, train
from lakehouse.sql import MODEL_FEATURES
from lakehouse.training import training_frame


def test_committed_model_is_complete(model):
    assert model.features == MODEL_FEATURES
    assert len(model.coefficients) == len(model.means) == len(model.scales) == len(MODEL_FEATURES)
    assert 0 < model.threshold < 1


def test_sql_score_equals_python_score(model):
    row = dict(zip(MODEL_FEATURES, [3.2, 4.0, 2.0, 4.1, 3.0, 1.0, 1.0, 0.0, 1.0], strict=True))
    con = duckdb.connect()
    select = ", ".join(f"{v} AS {k}" for k, v in row.items())
    (sql_score,) = con.execute(f"SELECT {model.score_expression()} FROM (SELECT {select})").fetchall()[0]
    assert abs(sql_score - model.score_rows([row])[0]) < 1e-12


def test_expected_cost():
    # one missed fraud (cost 10) and one false alarm (cost 1) in 4 payments -> 11 / 4 * 1000
    assert expected_cost([1, 1, 0, 0], [True, False, True, False], 10) == 2750


def test_training_beats_doing_nothing(tmp_path):
    frame = training_frame(generate(n_payments=20_000, n_cards=1_500, days=10, seed=5))
    assert set(MODEL_FEATURES) <= set(frame.columns) and frame.label.sum() > 20
    model = train(frame, cost_ratio=10)
    assert model.metrics["test_expected_cost_per_1k"] < model.metrics["test_cost_per_1k_if_no_model"]
    model.save(tmp_path / "m.json")
    assert FraudModel.load(tmp_path / "m.json") == model
    assert (ROOT / "models" / "fraud_model.json").exists()
