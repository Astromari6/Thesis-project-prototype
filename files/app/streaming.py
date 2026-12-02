"""Fan-out of live chunks to WebSocket viewers, with backpressure.

Each viewer gets its own bounded queue. If a viewer is too slow, its oldest
messages are dropped, so one slow client can never stall ingest or other viewers.
"""
import asyncio
from collections import defaultdict


class Hub:
    def __init__(self, queue_size: int = 64):
        self._subs: dict[int, set[asyncio.Queue]] = defaultdict(set)
        self._queue_size = queue_size

    def subscribe(self, session_id: int) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        self._subs[session_id].add(q)
        return q

    def unsubscribe(self, session_id: int, q: asyncio.Queue) -> None:
        self._subs[session_id].discard(q)

    def publish(self, session_id: int, message: dict) -> None:
        for q in list(self._subs.get(session_id, ())):
            if q.full():
                q.get_nowait()          # drop the oldest
            q.put_nowait(message)


hub = Hub()
