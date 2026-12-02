import asyncio
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import numpy as np
from fastapi import (APIRouter, Depends, FastAPI, File, Form, Query, Request, UploadFile,
                     WebSocket, WebSocketDisconnect)
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import auth, config, db, features, importers, ml, service, workload
from .schemas import (ChunkIn, CompareIn, DemoIn, EventIn, PhysionetIn, SessionCreate,
                      SimulatorIn, TimelineIn)
from .simulator import simulator
from .streaming import hub

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "dist"
MAX_UPLOAD_MB = 300


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield
    await simulator.stop()


app = FastAPI(title="EEG Workbench", lifespan=lifespan)

# The bundled React app is served from this same origin (no CORS needed). The Vite dev
# server (npm run dev) runs on :5173 and proxies here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# map service errors to HTTP codes
@app.exception_handler(service.NotFound)
async def _nf(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=404)

@app.exception_handler(service.Conflict)
async def _cf(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=409)

@app.exception_handler(service.Invalid)
async def _iv(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=422)


def _ids(csv: str) -> list:
    try:
        ids = [int(x) for x in csv.split(",") if x.strip()]
    except ValueError:
        raise service.Invalid("session_ids must be comma-separated integers")
    if not ids:
        raise service.Invalid("session_ids is empty")
    return ids


# data API (only when added)
api = APIRouter(dependencies=[Depends(auth.require_key)])

# Plain `def` routes run in FastAPI's threadpool
# Each route opens its own connection inside the thread that uses it.

# sessions -------------------------------------------------------------------
@api.post("/sessions", status_code=201)
def create_session(body: SessionCreate):
    with db.connection() as conn:
        sid = service.create_session(conn, **body.model_dump())
        return service.get_session(conn, sid)


@api.get("/sessions")
def list_sessions():
    with db.connection() as conn:
        return service.list_sessions(conn)


@api.get("/sessions/{sid}")
def get_session(sid: int):
    with db.connection() as conn:
        return service.get_session(conn, sid)


@api.delete("/sessions/{sid}", status_code=204)
def delete_session(sid: int):
    with db.connection() as conn:
        service.delete_session(conn, sid)


@api.post("/sessions/{sid}/end")
def end_session(sid: int):
    with db.connection() as conn:
        return service.end_session(conn, sid)


def _insert_chunk(sid: int, start_sample: int, arr: np.ndarray) -> dict:
    with db.connection() as conn:
        return service.insert_chunk(conn, sid, start_sample, arr)


@api.post("/sessions/{sid}/chunks", status_code=201)
async def post_chunk(sid: int, body: ChunkIn):
    if len(body.samples) > config.MAX_SAMPLES_PER_CHUNK:
        raise service.Invalid(f"max {config.MAX_SAMPLES_PER_CHUNK} samples per chunk")
    try:
        arr = np.asarray(body.samples, dtype=np.float32)
    except ValueError:
        raise service.Invalid("rows have different lengths")
    result = await run_in_threadpool(_insert_chunk, sid, body.start_sample, arr)
    hub.publish(sid, {"session_id": sid, "start_sample": body.start_sample, "samples": body.samples})
    return result


@api.get("/sessions/{sid}/data")
def get_data(sid: int, start_sample: int = Query(0, ge=0), n_samples: int = Query(1000, ge=1)):
    with db.connection() as conn:
        return service.read_data(conn, sid, start_sample, n_samples)


@api.post("/sessions/{sid}/events", status_code=201)
def post_event(sid: int, body: EventIn):
    with db.connection() as conn:
        return {"id": service.add_event(conn, sid, body.sample_index, body.label, body.duration_samples)}


@api.get("/sessions/{sid}/events")
def get_events(sid: int):
    with db.connection() as conn:
        return service.list_events(conn, sid)


# workload -------------------------------------------------------------------
@api.get("/sessions/{sid}/workload")
def get_workload(sid: int, window_s: float = Query(4.0, ge=1, le=30),
                 step_s: float = Query(1.0, ge=0.1, le=30),
                 baseline_s: Optional[float] = Query(None, ge=1)):
    with db.connection() as conn:
        return workload.compute(conn, sid, window_s, step_s, baseline_s)


@api.get("/workload/compare")
def compare_workload(session_ids: str, window_s: float = Query(4.0, ge=1, le=30)):
    """Summary of workload per session, for comparing datasets side by side."""
    out = []
    with db.connection() as conn:
        for sid in _ids(session_ids):
            sess = service.get_session(conn, sid)
            try:
                w = workload.compute(conn, sid, window_s, 2.0)
                out.append({"session_id": sid, "subject_id": sess["subject_id"], "source": sess["source"],
                            "duration_s": sess["duration_s"], "summary": w["summary"], "by_label": w["by_label"]})
            except service.Invalid as e:
                out.append({"session_id": sid, "subject_id": sess["subject_id"], "error": str(e)})
    return out


# machine learning -------------------------------------------------------------
@api.get("/ml/classifiers")
def list_classifiers():
    return {"classifiers": [{"key": k, "name": v[0]} for k, v in ml.CLASSIFIERS.items()],
            "feature_sets": [{"key": k, "name": v} for k, v in features.FEATURE_SETS.items()]}


@api.get("/ml/labels")
def ml_labels(session_ids: str):
    with db.connection() as conn:
        return service.label_counts(conn, _ids(session_ids))


@api.post("/ml/compare")
def ml_compare(body: CompareIn):
    with db.connection() as conn:
        return ml.compare(conn, body.session_ids, body.classifiers or list(ml.CLASSIFIERS),
                          body.epoch_s, body.labels, body.feature_set, body.cv_mode, body.folds)


@api.post("/ml/timeline")
def ml_timeline(body: TimelineIn):
    with db.connection() as conn:
        return ml.timeline(conn, body.train_session_ids, body.target_session_id, body.classifier,
                           body.positive_label, body.epoch_s, body.step_s, body.labels, body.feature_set)


# data in: demo / public / upload / device ----------------------------------------
@api.post("/demo/generate", status_code=201)
def demo_generate(body: DemoIn):
    with db.connection() as conn:
        sid = importers.generate_demo(conn, body.minutes, body.block_s, body.seed)
        return service.get_session(conn, sid)


@api.post("/import/physionet", status_code=201)
def import_physionet(body: PhysionetIn):
    try:
        with db.connection() as conn:
            sid = importers.import_physionet_eegmmidb(conn, body.subject, body.run)
            return service.get_session(conn, sid)
    except (OSError, ConnectionError) as e:
        raise service.Invalid(f"could not download or read the dataset: {e}")


def _import_file(path: str, subject_id: str, label: Optional[str], filename: str) -> dict:
    try:
        raw = importers.read_edf(path)
    except Exception as e:
        raise service.Invalid(f"could not read EDF/BDF file: {e}")
    with db.connection() as conn:
        sid = importers.import_raw(conn, raw, subject_id=subject_id, source="upload",
                                   notes=f"Uploaded {filename}", label=label or None)
        return service.get_session(conn, sid)


@api.post("/import/edf", status_code=201)
async def import_edf(file: UploadFile = File(...), subject_id: str = Form("unknown"),
                     label: Optional[str] = Form(None)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".edf", ".bdf"):
        raise service.Invalid("upload an .edf or .bdf file")
    fd, tmp = tempfile.mkstemp(suffix=suffix)
    try:
        size = 0
        with os.fdopen(fd, "wb") as f:
            while chunk := await file.read(1 << 20):
                size += len(chunk)
                if size > MAX_UPLOAD_MB << 20:
                    raise service.Invalid(f"file is larger than {MAX_UPLOAD_MB} MB")
                f.write(chunk)
        return await run_in_threadpool(_import_file, tmp, subject_id, label, file.filename or "")
    finally:
        os.unlink(tmp)


def _sim_status() -> dict:
    return {"running": simulator.running, "session_id": simulator.session_id}


@api.get("/devices/simulator")
def simulator_status():
    return _sim_status()


@api.post("/devices/simulator/start", status_code=201)
async def simulator_start(body: SimulatorIn):
    simulator.start(body.seconds, block_s=body.block_s)
    return _sim_status()


@api.post("/devices/simulator/stop")
async def simulator_stop():
    await simulator.stop()
    return _sim_status()


app.include_router(api)


# ive stream 
@app.websocket("/ws/sessions/{sid}")
async def stream(ws: WebSocket, sid: int):
    if not auth.key_ok(ws.query_params.get("api_key")):
        await ws.close(code=4401)
        return

    def _exists():
        with db.connection() as conn:
            service.get_session(conn, sid)
    try:
        await run_in_threadpool(_exists)
    except service.NotFound:
        await ws.close(code=4404)
        return

    await ws.accept()
    q = hub.subscribe(sid)

    async def sender():
        while True:
            await ws.send_json(await q.get())

    send_task = asyncio.create_task(sender())
    recv_task = asyncio.create_task(ws.receive_text())   # completes on disconnect
    try:
        await asyncio.wait({send_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
    except WebSocketDisconnect:
        pass
    finally:
        hub.unsubscribe(sid, q)
        for t in (send_task, recv_task):
            t.cancel()


# React app 
if (FRONTEND / "assets").is_dir():
    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets"), name="assets")


@app.get("/", include_in_schema=False)
def index():
    page = FRONTEND / "index.html"
    if page.exists():
        return FileResponse(page)
    return HTMLResponse(
        "<h3>EEG Workbench API is running</h3><p>The React app has not been built yet. "
        "Run <code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, "
        "or use <code>npm run dev</code> for development. API docs: <a href='/docs'>/docs</a></p>")


@app.get("/viewer", include_in_schema=False)
def old_viewer():
    return RedirectResponse("/")
