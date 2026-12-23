"""Проверки автоматического решения, отказа, журнала и p95."""
from fastapi.testclient import TestClient
from api import main, store


def test_automatic_and_error(tmp_path, monkeypatch):
    class Stub:
        def classify(self, text, mode):
            if text == "сбой":
                raise RuntimeError("отказ")
            return dict(label="negative", check_label="negative", input_tokens=88,
                        output_tokens=2, reason="accepted", confidence=.93)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(main, "Classifier", Stub)
    with TestClient(main.app) as c:
        assert c.get("/api/metrics").json()["p95"] == 0
        result = c.post("/api/reviews",json={"text":"не понравилось", "mode":"plain"}).json()
        assert result["final"] == "negative"
        assert c.post("/api/reviews",json={"text":"сбой"}).status_code == 503
        assert c.get("/api/reviews?pending=true").json() == []
        assert c.get("/api/metrics").json()["refusal_rate"] == .5
        assert c.post("/api/reviews",json={"text":"слова","label":"positive"}).status_code == 422


def test_p95(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    store.init()
    with store.db() as conn:
        conn.executemany("""INSERT INTO reviews (scope, seconds, input_tokens, output_tokens)
                          VALUES ('live', ?, 10, 2)""", [(i,) for i in range(1,21)])
    assert store.metrics("live")["p95"] == 19
