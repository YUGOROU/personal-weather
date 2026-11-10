"""Personal observation types and synthetic pressure sampling."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from .data import WeatherGrid, extract_weather_features
from .route import RoutePoint


@dataclass(frozen=True, slots=True)
class PersonalObservation:
    latitude: float
    longitude: float
    altitude: float | None
    timestamp: datetime
    pressure_hpa: float
    horizontal_accuracy_m: float | None
    vertical_accuracy_m: float | None

    def __post_init__(self) -> None:
        if not -90.0 <= self.latitude <= 90.0:
            raise ValueError("latitude must be within [-90, 90]")
        if not -180.0 <= self.longitude <= 180.0:
            raise ValueError("longitude must be within [-180, 180]")
        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")
        if not math.isfinite(self.pressure_hpa) or self.pressure_hpa <= 0:
            raise ValueError("pressure_hpa must be finite and positive")
        for name in ("horizontal_accuracy_m", "vertical_accuracy_m"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")


def generate_synthetic_pressure_observations(
    grid: WeatherGrid,
    route: Sequence[RoutePoint],
    *,
    pressure_variable: str = "pressure_hpa",
    every_n_points: int = 3,
    noise_std_hpa: float = 0.0,
    seed: int = 0,
    horizontal_accuracy_m: float | None = None,
    vertical_accuracy_m: float | None = None,
) -> tuple[PersonalObservation, ...]:
    """Sample sparse, reproducible pressure observations from a truth grid."""

    if pressure_variable not in grid.variables:
        raise KeyError(f"weather grid has no {pressure_variable!r} variable")
    if every_n_points <= 0:
        raise ValueError("every_n_points must be positive")
    if not math.isfinite(noise_std_hpa) or noise_std_hpa < 0:
        raise ValueError("noise_std_hpa must be finite and non-negative")
    selected = tuple(route[::every_n_points])
    sampled = extract_weather_features(grid, selected)
    rng = random.Random(seed)
    return tuple(
        PersonalObservation(
            latitude=point.latitude,
            longitude=point.longitude,
            altitude=point.altitude,
            timestamp=point.timestamp,
            pressure_hpa=feature.values[pressure_variable] + rng.gauss(0.0, noise_std_hpa),
            horizontal_accuracy_m=horizontal_accuracy_m,
            vertical_accuracy_m=vertical_accuracy_m,
        )
        for point, feature in zip(selected, sampled)
    )
