"""Application state and local startup checks."""

import asyncio
import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass

from .access import AuthLimits
from .accounts import HASHER, reap_sessions, token
from .db.session import Database, root_lock
from sqlalchemy.exc import OperationalError

from .imports import reap_imports, recover_staging
from .schemas import now
from .settings import AppSettings
from .storage import Storage


@dataclass(frozen=True)
class Application:
    settings: AppSettings
    db: Database
    storage: Storage
    revision: str
    auth_limits: AuthLimits
    dummy_hash: str


async def maintain_staging(state, stop):
    while not stop.is_set():
        try:
            await asyncio.wait_for(stop.wait(), timeout=3600)
        except TimeoutError:
            try:
                await asyncio.to_thread(reap_sessions, state.db)
                await asyncio.to_thread(reap_imports, state)
            except (OSError, OperationalError):
                logging.getLogger("uvicorn.error.ict_application").warning("Application maintenance deferred.")


@asynccontextmanager
async def application_lifespan(app, settings, model_workspace):
    settings.ensure_layout(model_workspace.root)
    with root_lock(settings):
        db = Database(settings)
        try:
            state = Application(settings, db, Storage(settings.root), db.ready(), AuthLimits(),
                                await asyncio.to_thread(HASHER.hash, token()))
            reap_sessions(db)
            db.recover(now())
            reap_imports(state)
            recover_staging(state)
            app.state.application = state
            stop = asyncio.Event()
            maintenance = asyncio.create_task(maintain_staging(state, stop))
            try:
                yield
            finally:
                stop.set()
                await maintenance
        finally:
            app.state.application = None
            db.engine.dispose()
