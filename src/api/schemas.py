from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.routing.schemas import CityName


EncoderType = Literal["transformer", "gru"]
DecodeMode = Literal["greedy", "sample"]


class LandmarkOut(BaseModel):
    landmark_id: str
    city: str
    name: str
    lat: float
    lon: float
    category: str | None = None
    description: str | None = None


class OptimizeRouteRequest(BaseModel):
    city: CityName
    landmark_ids: list[str] = Field(min_length=2, max_length=20)
    start_landmark_id: str
    encoder_type: EncoderType = "transformer"
    decode_mode: DecodeMode = "greedy"
    samples: int = Field(default=16, ge=1, le=256)


class RouteStop(BaseModel):
    order: int
    landmark: LandmarkOut


class RouteMetrics(BaseModel):
    total_distance_m: float
    estimated_walking_time_min: float
    nearest_neighbor_distance_m: float
    difference_vs_nearest_neighbor_m: float


class OptimizeRouteResponse(BaseModel):
    city: CityName
    route: list[RouteStop]
    polyline: list[tuple[float, float]]
    metrics: RouteMetrics

