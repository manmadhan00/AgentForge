import json

from fastapi.testclient import TestClient

from app.main import app

c = TestClient(app)


def test_health_and_tools():
    h = c.get("/api/health").json()
    assert h["ok"] and "sql_query" in h["tools"]


def test_run_streams_events_and_saves_history():
    r = c.post("/api/run", json={"task": "Top 5 customers by revenue", "provider": "mock"})
    evs = [json.loads(l[6:]) for l in r.text.split("\n\n") if l.startswith("data: ")]
    assert evs[0]["type"] == "start" and evs[-1]["type"] == "final"
    run = c.get(f"/api/runs/{evs[0]['run_id']}").json()
    assert run["status"] == "done" and len(run["events"]) == len(evs)


def test_upload_rejects_bad_type():
    assert c.post("/api/docs", files={"file": ("x.exe", b"MZ")}).status_code == 400
