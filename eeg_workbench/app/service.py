"""All database logic lives here so the API and the importers share it."""
import json
from datetime import datetime, timezone

import numpy as np

from . import config, storage


class NotFound(Exception): ...
class Conflict(Exception): ...
class Invalid(Exception): ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------- sessions ----------
def create_session(conn, *, subject_id, sample_rate, channel_names, source="unknown",
                   device=None, units="uV", notes=None, start_time_utc=None) -> int:
    cur = conn.execute(
        """INSERT INTO sessions (subject_id, source, device, sample_rate, channel_names,
                                 units, notes, start_time_utc, created_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (subject_id, source, device, sample_rate, json.dumps(list(channel_names)),
         units, notes, start_time_utc or _now(), _now()),
    )
    conn.commit()
    return cur.lastrowid


def _session_row(conn, sid: int):
    row = conn.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if row is None:
        raise NotFound(f"session {sid} not found")
    return row


def _session_dict(conn, row) -> dict:
    d = dict(row)
    d["channel_names"] = json.loads(d["channel_names"])
    d["n_channels"] = len(d["channel_names"])
    d["n_samples"] = next_sample(conn, d["id"])
    d["duration_s"] = d["n_samples"] / d["sample_rate"]
    return d


def get_session(conn, sid: int) -> dict:
    return _session_dict(conn, _session_row(conn, sid))


def list_sessions(conn) -> list:
    rows = conn.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
    return [_session_dict(conn, r) for r in rows]


def end_session(conn, sid: int) -> dict:
    _session_row(conn, sid)
    conn.execute("UPDATE sessions SET ended_at=? WHERE id=? AND ended_at IS NULL", (_now(), sid))
    conn.commit()
    return get_session(conn, sid)


# ---------- chunks ----------
def next_sample(conn, sid: int) -> int:
    """Index one past the last stored sample (0 if the session is empty)."""
    row = conn.execute(
        "SELECT start_sample + n_samples AS n FROM chunks WHERE session_id=? "
        "ORDER BY start_sample DESC LIMIT 1", (sid,)).fetchone()
    return row["n"] if row else 0


def insert_chunk(conn, sid: int, start_sample: int, samples: np.ndarray) -> dict:
    sess = _session_row(conn, sid)
    n_channels = len(json.loads(sess["channel_names"]))
    if sess["ended_at"]:
        raise Conflict("session has ended")
    if samples.ndim != 2 or samples.shape[1] != n_channels:
        raise Invalid(f"expected shape (n_samples, {n_channels}), got {samples.shape}")
    if not np.isfinite(samples).all():
        raise Invalid("samples contain NaN or inf")

    expected = next_sample(conn, sid)
    if start_sample < expected:
        raise Conflict(f"overlaps stored data: start_sample={start_sample}, expected >= {expected}")

    conn.execute("INSERT INTO chunks (session_id, start_sample, n_samples, data) VALUES (?,?,?,?)",
                 (sid, start_sample, samples.shape[0], storage.pack(samples)))
    conn.commit()
    return {
        "session_id": sid,
        "start_sample": start_sample,
        "n_samples": int(samples.shape[0]),
        "next_sample": start_sample + int(samples.shape[0]),
        "gap_samples": start_sample - expected,   # > 0 means samples were dropped
    }


def read_array(conn, sid: int, start: int = 0, n: int | None = None) -> np.ndarray:
    """Samples [start, start+n) as float32 (n_samples, n_channels); NaN marks gaps."""
    sess = get_session(conn, sid)
    end = sess["n_samples"] if n is None else min(start + n, sess["n_samples"])
    if end <= start:
        return np.empty((0, sess["n_channels"]), dtype=np.float32)
    out = np.full((end - start, sess["n_channels"]), np.nan, dtype=np.float32)
    rows = conn.execute(
        "SELECT start_sample, n_samples, data FROM chunks WHERE session_id=? "
        "AND start_sample < ? AND start_sample + n_samples > ? ORDER BY start_sample",
        (sid, end, start)).fetchall()
    for r in rows:
        block = storage.unpack(r["data"], r["n_samples"], sess["n_channels"])
        lo, hi = max(start, r["start_sample"]), min(end, r["start_sample"] + r["n_samples"])
        out[lo - start:hi - start] = block[lo - r["start_sample"]:hi - r["start_sample"]]
    return out


def read_data(conn, sid: int, start: int, n: int) -> dict:
    n = min(n, config.MAX_SAMPLES_PER_READ)
    out = read_array(conn, sid, start, n)
    if out.shape[0] == 0:
        return {"start_sample": start, "n_samples": 0, "samples": []}
    as_obj = out.astype(object)
    as_obj[np.isnan(out)] = None   # JSON has no NaN
    return {"start_sample": start, "n_samples": int(out.shape[0]), "samples": as_obj.tolist()}


def delete_session(conn, sid: int) -> None:
    _session_row(conn, sid)
    conn.execute("DELETE FROM sessions WHERE id=?", (sid,))   # chunks/events cascade
    conn.commit()


# ---------- events ----------
def add_event(conn, sid: int, sample_index: int, label: str, duration_samples: int = 0) -> int:
    _session_row(conn, sid)
    cur = conn.execute(
        "INSERT INTO events (session_id, sample_index, duration_samples, label) VALUES (?,?,?,?)",
        (sid, sample_index, duration_samples, label))
    conn.commit()
    return cur.lastrowid


def list_events(conn, sid: int) -> list:
    _session_row(conn, sid)
    rows = conn.execute(
        "SELECT id, sample_index, duration_samples, label FROM events "
        "WHERE session_id=? ORDER BY sample_index", (sid,)).fetchall()
    return [dict(r) for r in rows]


def label_counts(conn, session_ids) -> dict:
    """{label: number of events} across the given sessions."""
    counts: dict = {}
    for sid in session_ids:
        for e in list_events(conn, sid):
            counts[e["label"]] = counts.get(e["label"], 0) + 1
    return counts
