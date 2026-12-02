"""The shared, non-queuing inference slot and worker."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial

from .errors import APIError


class InferenceAdmission:
    def __init__(self):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ict-visual")
        self.reserved = False
        self.running = None
        self.closing = False

    @contextmanager
    def reserve(self):
        if self.closing:
            raise APIError("bundle_not_ready")
        if self.reserved or self.running is not None:
            raise APIError("busy")
        self.reserved = True
        try:
            yield
        finally:
            self.reserved = False

    def start(self, function, *args, **kwargs):
        if not self.reserved or self.running is not None:
            raise RuntimeError("Inference requires a free reservation.")
        self.running = asyncio.get_running_loop().run_in_executor(self.executor, partial(function, *args, **kwargs))
        self.running.add_done_callback(self._complete)
        return self.running

    def _complete(self, future):
        self.running = None
        if not future.cancelled():
            future.exception()

    async def close(self):
        self.closing = True
        if self.running is not None:
            await asyncio.gather(asyncio.shield(self.running), return_exceptions=True)
        await asyncio.to_thread(self.executor.shutdown)
