"""FastAPI application entry point."""

from fastapi import FastAPI

from app.api.routes.health import router as health_router


def create_app() -> FastAPI:
    application = FastAPI(
        title="DeepResearch AI API",
        description="API for an autonomous, evidence-driven research assistant.",
        version="0.1.0",
    )
    application.include_router(health_router, tags=["health"])
    return application


app = create_app()
