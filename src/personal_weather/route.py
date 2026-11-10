"""Route data structures and deterministic synthetic route generation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta


@dataclass(frozen=True, slots=True)
class RoutePoint:
    latitude: float
    longitude: float
    altitude: float | None
    timestamp: datetime

    def __post_init__(self) -> None:
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError("latitude must be within [-90, 90]")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError("longitude must be within [-180, 180]")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")


def generate_synthetic_route(
    *,
    start_time: datetime,
    latitude_bounds: tuple[float, float],
    longitude_bounds: tuple[float, float],
    duration_minutes: int = 30,
    interval_minutes: int = 5,
    seed: int = 0,
    altitude: float | None = None,
) -> tuple[RoutePoint, ...]:
    """Generate a reproducible, continuous trajectory contained in a region.

    The trajectory is a bounded random walk.  The final timestamp is included
    when ``duration_minutes`` is divisible by ``interval_minutes``.
    """

    if start_time.tzinfo is None or start_time.utcoffset() is None:
        raise ValueError("start_time must be timezone-aware")
    if duration_minutes < 0:
        raise ValueError("duration_minutes must be non-negative")
    if interval_minutes <= 0:
        raise ValueError("interval_minutes must be positive")
    lat_min, lat_max = _validate_bounds(latitude_bounds, -90.0, 90.0, "latitude")
    lon_min, lon_max = _validate_bounds(longitude_bounds, -180.0, 180.0, "longitude")

    rng = random.Random(seed)
    latitude = rng.uniform(lat_min, lat_max)
    longitude = rng.uniform(lon_min, lon_max)
    count = duration_minutes // interval_minutes + 1
    # At most 5% of the region per sample keeps neighbouring points local.
    lat_step = (lat_max - lat_min) * 0.05
    lon_step = (lon_max - lon_min) * 0.05
    route: list[RoutePoint] = []
    for index in range(count):
        route.append(
            RoutePoint(
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
                timestamp=start_time + timedelta(minutes=index * interval_minutes),
            )
        )
        latitude = _reflect(latitude + rng.uniform(-lat_step, lat_step), lat_min, lat_max)
        longitude = _reflect(longitude + rng.uniform(-lon_step, lon_step), lon_min, lon_max)
    return tuple(route)


def _validate_bounds(
    bounds: tuple[float, float], valid_min: float, valid_max: float, name: str
) -> tuple[float, float]:
    lower, upper = bounds
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ValueError(f"{name} bounds must be finite")
    if lower > upper or lower < valid_min or upper > valid_max:
        raise ValueError(f"invalid {name} bounds")
    return lower, upper


def _reflect(value: float, lower: float, upper: float) -> float:
    if lower == upper:
        return lower
    while value < lower or value > upper:
        value = 2 * lower - value if value < lower else 2 * upper - value
    return value
