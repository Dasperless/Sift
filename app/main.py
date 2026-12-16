"""FastAPI application factory and lifespan management for Sift."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.config import DEFAULT_CONFIG_PATH, RoutingConfig, load_config
from app.db import DEFAULT_DB_PATH, Database
from app.kev_client import KevClient
from app.routes import config as config_routes
from app.routes import ingest as ingest_routes
from app.routes import reviews as reviews_routes
from app.worker import SiftWorker


def create_app(
    config_path: Path | str = DEFAULT_CONFIG_PATH,
    db_path: Path | str = DEFAULT_DB_PATH,
    kev_client_factory: Callable[[RoutingConfig], KevClient] | None = None,
    start_worker: bool = True,
) -> FastAPI:
    """Create and configure the Sift FastAPI application."""
    resolved_config_path = Path(config_path)
    resolved_db_path = Path(db_path)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.config_path = resolved_config_path
        app.state.db_path = resolved_db_path
        app.state.kev_client_factory = kev_client_factory
        app.state.config = load_config(resolved_config_path)

        db = Database(resolved_db_path)
        await db.init()
        app.state.db = db

        worker = SiftWorker(
            db=db,
            get_config=lambda: app.state.config,
            kev_client_factory=kev_client_factory,
        )
        app.state.worker = worker

        if start_worker:
            await worker.start()

        try:
            yield
        finally:
            if start_worker:
                await worker.stop()
            await db.close()

    app = FastAPI(
        title="Sift",
        description="Confidence-gated message router powered by Kev",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(ingest_routes.router)
    app.include_router(config_routes.router)
    app.include_router(reviews_routes.router)

    static_dir = Path(__file__).resolve().parent.parent / "static"
    app.mount(
        "/",
        StaticFiles(directory=str(static_dir), html=True, check_dir=False),
        name="static",
    )

    return app


app = create_app()
