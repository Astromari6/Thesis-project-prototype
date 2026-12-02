import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app

CH = ["Fz", "Cz", "Pz"]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    with TestClient(app) as c:      # `with` runs the lifespan -> init_db
        yield c


def make_session(c):
    r = c.post("/sessions", json={"subject_id": "S1", "sample_rate": 100, "channel_names": CH})
    assert r.status_code == 201
    return r.json()["id"]


def rows(start, n):
    return [[float(start + i)] * 3 for i in range(n)]


def test_roundtrip(client):
    sid = make_session(client)
    r = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": rows(0, 100)})
    assert r.status_code == 201 and r.json()["gap_samples"] == 0
    client.post(f"/sessions/{sid}/chunks", json={"start_sample": 100, "samples": rows(100, 100)})

    d = client.get(f"/sessions/{sid}/data", params={"start_sample": 90, "n_samples": 20}).json()
    assert d["n_samples"] == 20 and d["samples"][0][0] == 90.0 and d["samples"][-1][0] == 109.0
    assert client.get(f"/sessions/{sid}").json()["duration_s"] == 2.0


def test_gap_is_flagged_and_read_as_null(client):
    sid = make_session(client)
    client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": rows(0, 10)})
    r = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 15, "samples": rows(15, 5)})
    assert r.json()["gap_samples"] == 5
    d = client.get(f"/sessions/{sid}/data", params={"start_sample": 8, "n_samples": 10}).json()
    assert d["samples"][2] == [None] * 3 and d["samples"][7][0] == 15.0


def test_overlap_rejected(client):
    sid = make_session(client)
    client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": rows(0, 10)})
    r = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 5, "samples": rows(5, 10)})
    assert r.status_code == 409


def test_validation(client):
    sid = make_session(client)
    bad_ch = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": [[1.0, 2.0]]})
    ragged = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": [[1, 2, 3], [1]]})
    assert bad_ch.status_code == 422 and ragged.status_code == 422
    assert client.get("/sessions/999").status_code == 404


def test_events_and_end(client):
    sid = make_session(client)
    client.post(f"/sessions/{sid}/events", json={"sample_index": 50, "label": "T1"})
    client.post(f"/sessions/{sid}/events", json={"sample_index": 10, "label": "T0"})
    assert [e["label"] for e in client.get(f"/sessions/{sid}/events").json()] == ["T0", "T1"]
    client.post(f"/sessions/{sid}/end")
    r = client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": rows(0, 5)})
    assert r.status_code == 409


def test_websocket_stream(client):
    sid = make_session(client)
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        client.post(f"/sessions/{sid}/chunks", json={"start_sample": 0, "samples": rows(0, 4)})
        msg = ws.receive_json()
    assert msg["start_sample"] == 0 and len(msg["samples"]) == 4


# ---------- auth + viewer ----------
def test_viewer_is_served_and_public(client, monkeypatch):
    monkeypatch.setenv("EEG_API_KEY", "secret")
    r = client.get("/viewer")
    assert r.status_code == 200 and "EEG Viewer" in r.text


def test_api_key_required_when_configured(client, monkeypatch):
    monkeypatch.setenv("EEG_API_KEY", "secret")
    assert client.get("/sessions").status_code == 401
    assert client.get("/sessions", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/sessions", headers={"X-API-Key": "secret"}).status_code == 200
    body = {"subject_id": "S1", "sample_rate": 100, "channel_names": CH}
    assert client.post("/sessions", json=body).status_code == 401


def test_websocket_requires_key(client, monkeypatch):
    from starlette.websockets import WebSocketDisconnect
    sid = make_session(client)            # created while auth is still off
    monkeypatch.setenv("EEG_API_KEY", "secret")
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(f"/ws/sessions/{sid}"):
            pass
    with client.websocket_connect(f"/ws/sessions/{sid}?api_key=secret"):
        pass   # accepted
