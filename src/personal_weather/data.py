"""Pure functions for sampling spatiotemporal weather grids along a route."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from types import MappingProxyType

from .route import RoutePoint

GridValues = Sequence[Sequence[Sequence[float]]]


@dataclass(frozen=True, slots=True)
class WeatherGrid:
    """A rectilinear time × latitude × longitude weather feature grid."""

    timestamps: Sequence[datetime]
    latitudes: Sequence[float]
    longitudes: Sequence[float]
    variables: Mapping[str, GridValues]

    def __post_init__(self) -> None:
        _validate_axis(self.timestamps, "timestamps")
        _validate_axis(self.latitudes, "latitudes")
        _validate_axis(self.longitudes, "longitudes")
        if any(t.tzinfo is None or t.utcoffset() is None for t in self.timestamps):
            raise ValueError("grid timestamps must be timezone-aware")
        expected = (len(self.timestamps), len(self.latitudes), len(self.longitudes))
        copied: dict[str, tuple[tuple[tuple[float, ...], ...], ...]] = {}
        for name, values in self.variables.items():
            if not name:
                raise ValueError("variable names must be non-empty")
            if len(values) != expected[0]:
                raise ValueError(f"variable {name!r} has an invalid time dimension")
            planes = tuple(tuple(tuple(float(x) for x in row) for row in plane) for plane in values)
            if any(len(plane) != expected[1] for plane in planes) or any(
                len(row) != expected[2] for plane in planes for row in plane
            ):
                raise ValueError(f"variable {name!r} does not match the grid shape")
            if any(not math.isfinite(x) for plane in planes for row in plane for x in row):
                raise ValueError(f"variable {name!r} contains a non-finite value")
            copied[name] = planes
        if not copied:
            raise ValueError("variables must not be empty")
        object.__setattr__(self, "timestamps", tuple(self.timestamps))
        object.__setattr__(self, "latitudes", tuple(float(x) for x in self.latitudes))
        object.__setattr__(self, "longitudes", tuple(float(x) for x in self.longitudes))
        object.__setattr__(self, "variables", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class RouteWeatherFeature:
    timestamp: datetime
    latitude: float
    longitude: float
    values: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


def extract_weather_features(
    grid: WeatherGrid, route: Sequence[RoutePoint]
) -> tuple[RouteWeatherFeature, ...]:
    """Interpolate each weather variable at every route point.

    Values outside the grid are rejected rather than silently clamped.  Grid
    timestamps may use different timezone offsets because aware datetimes are
    compared as absolute instants.
    """

    features: list[RouteWeatherFeature] = []
    for point in route:
        ti0, ti1, tw = _bracket(grid.timestamps, point.timestamp, "timestamp")
        yi0, yi1, yw = _bracket(grid.latitudes, point.latitude, "latitude")
        xi0, xi1, xw = _bracket(grid.longitudes, point.longitude, "longitude")
        values = {
            name: _interpolate(values, ti0, ti1, tw, yi0, yi1, yw, xi0, xi1, xw)
            for name, values in grid.variables.items()
        }
        features.append(
            RouteWeatherFeature(point.timestamp, point.latitude, point.longitude, values)
        )
    return tuple(features)


def extract_weather_features_at_time(
    grid: WeatherGrid,
    route: Sequence[RoutePoint],
    *,
    sample_time: datetime,
) -> tuple[RouteWeatherFeature, ...]:
    """Sample one coarse forecast valid time along a minute-scale route.

    Aurora 0.25-degree outputs are six-hourly. The sampled values therefore
    provide synoptic context for every route point while each returned feature
    retains the route passage timestamp used by the Adapter query.
    """

    queries = tuple(
        RoutePoint(point.latitude, point.longitude, point.altitude, sample_time)
        for point in route
    )
    sampled = extract_weather_features(grid, queries)
    return tuple(
        RouteWeatherFeature(point.timestamp, point.latitude, point.longitude, feature.values)
        for point, feature in zip(route, sampled, strict=True)
    )


def _interpolate(
    values: GridValues,
    t0: int,
    t1: int,
    tw: float,
    y0: int,
    y1: int,
    yw: float,
    x0: int,
    x1: int,
    xw: float,
) -> float:
    def bilinear(t: int) -> float:
        low = values[t][y0][x0] * (1 - xw) + values[t][y0][x1] * xw
        high = values[t][y1][x0] * (1 - xw) + values[t][y1][x1] * xw
        return low * (1 - yw) + high * yw

    return bilinear(t0) * (1 - tw) + bilinear(t1) * tw


def _bracket(axis: Sequence, value, name: str) -> tuple[int, int, float]:
    if value < axis[0] or value > axis[-1]:
        raise ValueError(f"route {name} is outside the weather grid")
    upper = bisect.bisect_left(axis, value)
    if upper == 0:
        return 0, 0, 0.0
    if upper == len(axis):
        last = len(axis) - 1
        return last, last, 0.0
    if axis[upper] == value:
        return upper, upper, 0.0
    lower = upper - 1
    span = axis[upper] - axis[lower]
    fraction = (value - axis[lower]) / span
    if hasattr(fraction, "total_seconds"):
        fraction = fraction.total_seconds() / span.total_seconds()
    return lower, upper, float(fraction)


def _validate_axis(axis: Sequence, name: str) -> None:
    if not axis:
        raise ValueError(f"{name} must not be empty")
    if any(left >= right for left, right in pairwise(axis)):
        raise ValueError(f"{name} must be strictly increasing")
