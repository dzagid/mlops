import pytest

from service import app as api
from service import llm_chat, vector_store
from service.listing_filters import parse_filters
from extract_descriptions import save_listings


@pytest.mark.parametrize(("question", "expected"), [
    ("Студия до 15,5 млн", {"rooms": 0, "max_price": 15_500_000}),
    ("Двухкомнатная до 18 миллионов", {"rooms": 2, "max_price": 18_000_000}),
    ("3-комнатная не дороже 25 000 000 ₽", {"rooms": 3, "max_price": 25_000_000}),
    ("Трёхкомнатная с ремонтом", {"rooms": 3}),
    ("Квартира до 60 м²", {}),
    ("Студия или двушка", {}),
    ("Рядом с парком", {}),
])
def test_query_filters(question, expected):
    assert parse_filters(question) == expected


def test_filter_before_top_k(tmp_path, monkeypatch):
    path = str(tmp_path / "listings.db")
    items = [
        dict(id=str(i), url="", address="Москва", metro="", rooms=rooms, area=42, floor=2,
             total_floors=9, price=price, description="Рядом парк", source_file="test.xlsx")
        for i, (rooms, price) in enumerate([(2, 19_000_000), (0, 12_000_000), (2, 18_000_000)])
    ]
    save_listings(items, path)
    conn = vector_store.connect(path)
    try:
        monkeypatch.setattr(vector_store, "embed_texts", lambda *a, **kw: [[1, 0], [1, 1], [0, 1]])
        docs = [{"id": item["id"], "text": item["description"]} for item in items]
        vector_store.index_documents(conn, docs, model="test")
        assert vector_store.search(conn, [1, 0], 1)[0]["id"] == "0"
        nearest = vector_store.search(conn, [1, 0], 1, rooms=2, max_price=18_000_000)
        assert [row["id"] for row in nearest] == ["2"]
        assert vector_store.search(conn, [1, 0], 1, rooms=0)[0]["id"] == "1"
        assert not vector_store.search(conn, [1, 0], 1, max_price=5_000_000)
    finally:
        conn.close()


def test_no_listings_no_generation(monkeypatch):
    engine = llm_chat._RagEngine()
    monkeypatch.setattr(engine, "_ensure_ready", lambda: None)
    monkeypatch.setattr(vector_store, "embed_texts", lambda *a, **kw: [[1, 0]])
    monkeypatch.setattr(vector_store, "search", lambda *a, **kw: [])
    result = engine.ask("Студия до 5 млн")
    assert result["documents"] == []
    assert "нет квартир" in result["answer"]


@pytest.mark.parametrize("payload", [["текст"], {"question": 123}, {"question": "а" * 1001}])
def test_chat_invalid_input(monkeypatch, payload):
    monkeypatch.setitem(api.tokens, "test-llm", "tester")
    with api.app.test_client() as client:
        response = client.post("/api/chat", json=payload, headers={"Authorization": "Bearer test-llm"})
    assert response.status_code == 400
