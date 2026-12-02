import sqlite3
from contextlib import contextmanager

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    subject_id    TEXT NOT NULL,          -- pseudonymous ID, never a real name
    source        TEXT NOT NULL,          -- 'physionet-eegmmidb', 'simulator', 'openbci', ...
    device        TEXT,
    sample_rate   REAL NOT NULL,          -- Hz
    channel_names TEXT NOT NULL,          -- JSON list, e.g. ["Fp1","Fz",...]
    units         TEXT NOT NULL DEFAULT 'uV',
    notes         TEXT,
    start_time_utc TEXT NOT NULL,         -- when sample 0 was recorded (ISO 8601)
    created_at    TEXT NOT NULL,
    ended_at      TEXT
);

-- One row = a block of samples x channels, packed as little-endian float32.
CREATE TABLE IF NOT EXISTS chunks (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_sample INTEGER NOT NULL,        -- index of the first sample in this chunk
    n_samples    INTEGER NOT NULL,
    data         BLOB NOT NULL,
    UNIQUE (session_id, start_sample)
);

CREATE TABLE IF NOT EXISTS events (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    sample_index   INTEGER NOT NULL,
    duration_samples INTEGER NOT NULL DEFAULT 0,
    label          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_events_session ON events (session_id, sample_index);
"""


def connect() -> sqlite3.Connection:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")    # readers don't block the writer
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def connection():
    """Open a short-lived connection. Open and use it in the same thread."""
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()


def init_db() -> None:
    with connection() as conn:
        conn.executescript(SCHEMA)
        conn.commit()
