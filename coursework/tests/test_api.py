from fastapi.testclient import TestClient
from api import main


def test_workflow(tmp_path, monkeypatch):
    class Stub:
        def classify(self, text, mode):
            return dict(label="positive", check_label="mixed", input_tokens=60,
                        output_tokens=2, reason="disagree", confidence=.8)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(main, "Classifier", Stub)
    with TestClient(main.app) as c:
        assert c.post("/api/reviews", json={"text":"   "}).status_code == 422
        assert c.post("/api/reviews", json={"text":"нормально","scope":"eval"}).is_success
        c.post("/api/reviews", json={"text":"хорошо"})
        row, = c.get("/api/reviews?pending=true").json()
        path = f"/api/reviews/{row['id']}"
        assert c.patch(path,json={"label":"mixed"}).is_success
        assert c.patch(path,json={"label":"negative"}).status_code == 409
        stats = c.get("/api/metrics").json()
        assert stats["pending"] == 0 and stats["manual"] == 1
        assert stats["count"] == 1 and stats["output_tokens"] == 2
        assert c.get("/api/reviews").json()[0]["label"] == "positive"
