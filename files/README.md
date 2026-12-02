# EEG Backend (FastAPI + SQLite)

## Run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements-dev.txt
    uvicorn app.main:app --reload          # docs at http://127.0.0.1:8000/docs
    pytest

## Load public data
    python -m scripts.import_edf --eegbci 1 4        # PhysioNet motor imagery, subject 1 run 4
    python -m scripts.import_edf --path file.edf --subject S001

## Fake a live device
    python -m scripts.simulate_device --seconds 20

## API
| Method | Path | Purpose |
|---|---|---|
| POST | /sessions | create a session (subject, sample_rate, channel_names, ...) |
| GET | /sessions, /sessions/{id} | list / inspect |
| POST | /sessions/{id}/chunks | `{start_sample, samples[[ch1..chN], ...]}` |
| GET | /sessions/{id}/data?start_sample=&n_samples= | read a window (null = gap) |
| POST/GET | /sessions/{id}/events | markers/annotations |
| POST | /sessions/{id}/end | close the session |
| WS | /ws/sessions/{id} | live chunks as they arrive |

## Layout
    app/db.py         schema + connections (WAL mode)
    app/service.py    all DB logic (shared by API and importers)
    app/storage.py    float32 BLOB packing
    app/streaming.py  per-viewer queues, drop-oldest backpressure
    app/main.py       routes
    scripts/          importer + device simulator
    tests/            pytest suite
