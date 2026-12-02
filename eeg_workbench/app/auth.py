"""Optional shared-secret auth.

Set EEG_API_KEY to turn it on. Clients send it as the `X-API-Key` header
(HTTP) or the `?api_key=` query parameter (WebSocket, since browsers can't set
headers on a WebSocket). If the variable is unset, auth is off (handy in dev).

This is a stopgap for a single-user/lab setup. Put the server behind HTTPS
before using it with real subjects, otherwise the key travels in clear text.
"""
import os
import secrets
from typing import Optional

from fastapi import HTTPException
from starlette.requests import HTTPConnection


def key_ok(supplied: Optional[str]) -> bool:
    expected = os.environ.get("EEG_API_KEY")   # read per call so tests can change it
    if not expected:
        return True
    return supplied is not None and secrets.compare_digest(supplied.encode(), expected.encode())


def require_key(conn: HTTPConnection) -> None:
    if not key_ok(conn.headers.get("x-api-key")):
        raise HTTPException(status_code=401, detail="invalid or missing API key")
