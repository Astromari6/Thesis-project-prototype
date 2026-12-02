"""A simulated headset that runs inside the server: it creates a session and streams
0.25 s chunks in real time, alternating rest/load every block_s seconds."""
import asyncio

import numpy as np
from fastapi.concurrency import run_in_threadpool

from . import db, service, synth
from .streaming import hub


class Simulator:
    def __init__(self):
        self.task: asyncio.Task | None = None
        self.session_id: int | None = None

    @property
    def running(self) -> bool:
        return self.task is not None and not self.task.done()

    def start(self, seconds: float, rate: float = 250.0, block_s: float = 20.0) -> int:
        if self.running:
            raise service.Conflict("simulator is already running")
        with db.connection() as conn:
            self.session_id = service.create_session(
                conn, subject_id="SIM", sample_rate=rate, channel_names=synth.DEMO_CHANNELS,
                source="simulator", device="in-server simulator",
                notes=f"alternating rest/load every {block_s:g}s")
        self.task = asyncio.create_task(self._run(self.session_id, seconds, rate, block_s))
        return self.session_id

    async def stop(self):
        if self.task and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass

    async def _run(self, sid, seconds, rate, block_s):
        rng = np.random.default_rng()
        chunk_n = int(rate / 4)
        block_len = int(block_s * rate)
        start, t0 = 0, asyncio.get_running_loop().time()
        try:
            while start < seconds * rate:
                arr = synth.synth_block(rng, start, chunk_n, rate, synth.DEMO_CHANNELS, block_s)

                def write(start=start, arr=arr):
                    with db.connection() as conn:
                        if start % block_len < chunk_n:        # a new block begins in this chunk
                            b = start // block_len
                            service.add_event(conn, sid, b * block_len, synth.STATES[b % 2], block_len)
                        service.insert_chunk(conn, sid, start, arr)
                await run_in_threadpool(write)
                hub.publish(sid, {"session_id": sid, "start_sample": start, "samples": arr.tolist()})
                start += chunk_n
                await asyncio.sleep(max(0.0, t0 + start / rate - asyncio.get_running_loop().time()))
        finally:
            def finish():
                with db.connection() as conn:
                    try:
                        service.end_session(conn, sid)
                    except service.NotFound:
                        pass
            await run_in_threadpool(finish)


simulator = Simulator()
