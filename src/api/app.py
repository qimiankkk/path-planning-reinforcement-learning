from __future__ import annotations

try:
    from fastapi import FastAPI, HTTPException
except ImportError:  # pragma: no cover - optional dependency
    FastAPI = None
    HTTPException = None

from src.api.routes import (
    list_cities,
    list_landmarks,
    optimize_request_nearest_neighbor,
    optimize_from_precomputed,
    straight_line_demo_instance,
)
from src.api.schemas import OptimizeRouteRequest


def create_app():
    if FastAPI is None:
        raise RuntimeError("FastAPI is not installed. Install with `pip install -e .[api]`.")

    app = FastAPI(title="Walking Tour RL API")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/cities")
    def cities():
        return {"cities": list_cities()}

    @app.get("/landmarks")
    def landmarks(city: str):
        try:
            return {"landmarks": list_landmarks(city)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/route/optimize")
    def optimize_route(request: OptimizeRouteRequest):
        try:
            return optimize_request_nearest_neighbor(request)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/route/demo")
    def demo_route(request: OptimizeRouteRequest):
        try:
            instance = straight_line_demo_instance(request)
            return optimize_from_precomputed(request, instance)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app() if FastAPI is not None else None
