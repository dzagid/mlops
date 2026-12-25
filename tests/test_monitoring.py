import sqlite3

import pytest

from service import app as api
from service import monitoring

HEADERS = {"Authorization": "Bearer local-test"}
VALID = {"area": 52, "rooms": 2, "floor": 5, "total_floors": 12}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setitem(api.tokens, "local-test", "tester")
    monkeypatch.setitem(api.app.config, "TESTING", True)
    monkeypatch.setitem(api.app.config, "model_name", "demo")
    monkeypatch.setitem(api.app.config, "predictor", lambda rows: [14_000_000])
    api.init_db()
    with api.app.test_client() as c:
        yield c


def test_empty_dashboard(client):
    assert "запросов нет" in client.get("/dashboard").text
    assert api.get_dashboard_data()[1]["p95"] is None


@pytest.mark.parametrize("data", [
    {}, [], {**VALID, "floor": 13}, {**VALID, "area": "nan"},
    {**VALID, "area": -1}, {**VALID, "rooms": 1.5}, {**VALID, "rooms": -1},
])
def test_bad_input(client, data):
    response = client.post("/api/numbers", headers=HEADERS, json=data)
    assert response.status_code == 400
    records, stats = api.get_dashboard_data()
    assert stats["errors"] == 1 and stats["avg_price"] is None
    assert records[0]["error"] == response.json["data"]
    assert records[0]["http_code"] == 400


def test_failure_and_filter(client, monkeypatch):
    def broken(rows):
        raise RuntimeError("internal detail")

    client.post("/api/numbers", headers=HEADERS, json={**VALID, "token": "hidden"})
    monkeypatch.setitem(api.app.config, "predictor", broken)
    response = client.post("/api/numbers", headers=HEADERS, json=VALID)
    assert response.status_code == 500
    records, stats = api.get_dashboard_data()
    assert stats["failures"] == 1 and stats["avg_price"] == 14_000_000
    assert stats["timed"] == 2 and stats["p95"] >= 0
    assert "token" not in records[1]["raw_input"]
    page = client.get("/dashboard?model=demo&status=error&period=24").text
    assert "500 Ошибка" in page and "200 Успешно" not in page
    assert "internal detail" not in page
    assert "запросов нет" in client.get("/dashboard?model=unknown").text


def test_history_and_p95(client):
    for i in range(1, 21):
        monitoring.record(api.DB_PATH, "demo", "3", VALID, {}, i, None, 200, i)
    monitoring.record(api.DB_PATH, "other", None, VALID, {}, 42, None, 200, 200)
    rows, stats = api.get_dashboard_data(limit=3, page=2, model="demo")
    assert stats["p95"] == 19 and stats["total"] == 20
    assert [r["prediction"] for r in rows] == [17, 16, 15]
    assert rows[0]["version"] == "3"
    assert "Далее" in client.get("/dashboard").text
    assert "Страница 2 из 2" in client.get("/dashboard?page=2").text


def test_migration_preserves_old_rows(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE prediction_logs (
            id INTEGER PRIMARY KEY, timestamp TEXT, model TEXT, status TEXT, raw_input TEXT,
            features TEXT, prediction INTEGER, error TEXT)""")
        db.execute("""INSERT INTO prediction_logs VALUES
            (1, '2020-01-01 10:00:00', 'old', 'success', '{}', NULL, 4000000, NULL)""")
    db.close()
    monitoring.init_db(path)
    monitoring.init_db(path)
    monitoring.record(path, "demo", "3", VALID, {}, 6000000, None, 200, 7)
    rows, stats = monitoring.dashboard_data(path)
    assert len(rows) == 2 and stats["avg_price"] == 5000000 and stats["p95"] == 7
    assert rows[1]["http_code"] is None
    assert monitoring.dashboard_data(path, period="168")[1]["total"] == 1
