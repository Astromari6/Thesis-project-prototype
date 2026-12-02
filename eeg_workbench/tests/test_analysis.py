import time

import numpy as np
import pytest


def demo(client, seed=1, minutes=2.0):
    r = client.post("/demo/generate", json={"minutes": minutes, "block_s": 10, "seed": seed})
    assert r.status_code == 201
    return r.json()["id"]


def test_demo_session_has_events(client):
    sid = demo(client)
    s = client.get(f"/sessions/{sid}").json()
    assert s["duration_s"] == 120 and s["n_channels"] == 8
    ev = client.get(f"/sessions/{sid}/events").json()
    assert [e["label"] for e in ev[:3]] == ["rest", "load", "rest"]


def test_workload_is_higher_during_load(client):
    sid = demo(client)
    w = client.get(f"/sessions/{sid}/workload", params={"window_s": 4, "step_s": 1}).json()
    assert w["frontal_channels"] == ["Fp1", "Fp2", "Fz"] and w["parietal_channels"] == ["Pz", "P3", "P4"]
    bl = w["by_label"]
    assert bl["load"]["mean_score"] > 70 > 30 > bl["rest"]["mean_score"]
    assert bl["load"]["mean_index"] > bl["rest"]["mean_index"]
    assert all(0 <= p["score"] <= 100 for p in w["points"] if p["score"] is not None)


def test_workload_compare_and_short_session(client):
    a, b = demo(client, 1), demo(client, 2)
    out = client.get("/workload/compare", params={"session_ids": f"{a},{b}"}).json()
    assert [o["session_id"] for o in out] == [a, b] and "load" in out[0]["by_label"]
    tiny = client.post("/sessions", json={"subject_id": "x", "sample_rate": 100, "channel_names": ["Fz"]}).json()["id"]
    assert client.get(f"/sessions/{tiny}/workload").status_code == 422


def test_classifier_compare(client):
    sid = demo(client)
    info = client.get("/ml/classifiers").json()
    assert {c["key"] for c in info["classifiers"]} == {"lda", "logreg", "svm", "rf", "knn"}
    assert client.get("/ml/labels", params={"session_ids": sid}).json() == {"rest": 6, "load": 6}

    r = client.post("/ml/compare", json={"session_ids": [sid], "epoch_s": 2, "folds": 3})
    assert r.status_code == 200
    d = r.json()
    assert d["classes"] == ["load", "rest"] and d["chance_level"] == 0.5
    assert len(d["results"]) == 5
    for res in d["results"]:
        assert res["accuracy"] > 0.9, res            # synthetic states are clearly separable
        assert np.array(res["confusion"]).sum() == d["n_epochs"]


def test_feature_sets_and_leave_session_out(client):
    a, b = demo(client, 1), demo(client, 2)
    for fs in ("log_power", "relative", "ratios"):
        r = client.post("/ml/compare", json={"session_ids": [a], "classifiers": ["lda"],
                                             "feature_set": fs, "folds": 3})
        assert r.status_code == 200 and r.json()["results"][0]["accuracy"] > 0.8, fs
    r = client.post("/ml/compare", json={"session_ids": [a, b], "classifiers": ["lda", "svm"], "cv_mode": "sessions"})
    assert r.status_code == 200 and r.json()["results"][0]["folds"] == 2
    # one session cannot do leave-session-out
    assert client.post("/ml/compare", json={"session_ids": [a], "cv_mode": "sessions"}).status_code == 422


def test_compare_validation(client):
    sid = demo(client)
    assert client.post("/ml/compare", json={"session_ids": [sid], "classifiers": ["nope"]}).status_code == 422
    assert client.post("/ml/compare", json={"session_ids": [sid], "labels": ["rest"]}).status_code == 422  # 1 class
    assert client.post("/ml/compare", json={"session_ids": [sid], "labels": ["zzz"]}).status_code == 422
    assert client.post("/ml/compare", json={"session_ids": [999]}).status_code == 404


def test_ml_timeline_on_unseen_session(client):
    train, target = demo(client, 1), demo(client, 5)
    r = client.post("/ml/timeline", json={"train_session_ids": [train], "target_session_id": target,
                                          "classifier": "logreg", "positive_label": "load"})
    assert r.status_code == 200
    d = r.json()
    assert d["in_training"] is False
    assert d["by_label"]["load"]["mean_score"] > 80 and d["by_label"]["rest"]["mean_score"] < 20
    bad = client.post("/ml/timeline", json={"train_session_ids": [train], "target_session_id": target,
                                            "classifier": "logreg", "positive_label": "nope"})
    assert bad.status_code == 422


def test_delete_session(client):
    sid = demo(client)
    assert client.delete(f"/sessions/{sid}").status_code == 204
    assert client.get(f"/sessions/{sid}").status_code == 404


def test_import_edf_upload(client, tmp_path):
    mne = pytest.importorskip("mne")
    pytest.importorskip("edfio")
    info = mne.create_info(["Fz", "Cz", "Pz"], 160, "eeg")
    raw = mne.io.RawArray(np.random.randn(3, 160 * 6) * 1e-5, info, verbose="ERROR")
    raw.set_annotations(mne.Annotations([1.0], [2.0], ["T1"]))
    path = tmp_path / "t.edf"
    mne.export.export_raw(path, raw, fmt="edf", overwrite=True, verbose="ERROR")

    with open(path, "rb") as f:
        r = client.post("/import/edf", files={"file": ("t.edf", f)}, data={"subject_id": "S9", "label": "rest"})
    assert r.status_code == 201, r.text
    s = r.json()
    assert s["subject_id"] == "S9" and s["n_channels"] == 3 and s["duration_s"] == 6.0
    labels = [e["label"] for e in client.get(f"/sessions/{s['id']}/events").json()]
    assert sorted(labels) == ["T1", "rest"]
    assert client.post("/import/edf", files={"file": ("x.txt", b"hi")}).status_code == 422


def test_in_server_simulator(client):
    assert client.get("/devices/simulator").json()["running"] is False
    r = client.post("/devices/simulator/start", json={"seconds": 30, "block_s": 2})
    assert r.status_code == 201 and r.json()["running"] is True
    sid = r.json()["session_id"]
    assert client.post("/devices/simulator/start", json={"seconds": 30}).status_code == 409
    with client.websocket_connect(f"/ws/sessions/{sid}") as ws:
        msg = ws.receive_json()
    assert len(msg["samples"]) > 0
    time.sleep(0.5)
    assert client.post("/devices/simulator/stop").json()["running"] is False
    s = client.get(f"/sessions/{sid}").json()
    assert s["n_samples"] > 0 and s["ended_at"]
    assert client.get(f"/sessions/{sid}/events").json()[0]["label"] == "rest"
