import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, FastAPI, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse

from . import auth, config, db, service
from .schemas import ChunkIn, EventIn, SessionCreate
from .streaming import hub

STATIC = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="EEG Backend", lifespan=lifespan)

# The bundled viewer is same-origin, so it needs no CORS. List external frontends here.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- map service errors to HTTP status codes ----
@app.exception_handler(service.NotFound)
async def _nf(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=404)

@app.exception_handler(service.Conflict)
async def _cf(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=409)

@app.exception_handler(service.Invalid)
async def _iv(_: Request, e):  return JSONResponse({"detail": str(e)}, status_code=422)


# ---- viewer page (public; it asks for the API key itself) ----
@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/viewer")


@app.get("/viewer", include_in_schema=False)
def viewer():
    return FileResponse(STATIC / "viewer.html")


# ---- data API (every route here requires the API key when one is configured) ----
api = APIRouter(dependencies=[Depends(auth.require_key)])

# Plain `def` routes run in FastAPI's threadpool, so blocking SQLite is fine there.
# Each route opens its own connection inside the thread that uses it.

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
    # Back on the event loop: hand the live data to any WebSocket viewers.
    hub.publish(sid, {"session_id": sid, "start_sample": body.start_sample,
                      "samples": body.samples})
    return result


@api.get("/sessions/{sid}/data")
def get_data(sid: int,
             start_sample: int = Query(0, ge=0),
             n_samples: int = Query(1000, ge=1)):
    with db.connection() as conn:
        return service.read_data(conn, sid, start_sample, n_samples)


@api.post("/sessions/{sid}/events", status_code=201)
def post_event(sid: int, body: EventIn):
    with db.connection() as conn:
        eid = service.add_event(conn, sid, body.sample_index, body.label, body.duration_samples)
        return {"id": eid}


@api.get("/sessions/{sid}/events")
def get_events(sid: int):
    with db.connection() as conn:
        return service.list_events(conn, sid)


app.include_router(api)


# ---- live stream (auth checked by hand: router dependencies don't cover WebSockets) ----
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
