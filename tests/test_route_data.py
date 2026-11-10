import unittest
from datetime import UTC, datetime, timedelta, timezone

from personal_weather.data import (
    WeatherGrid,
    extract_weather_features,
    extract_weather_features_at_time,
)
from personal_weather.observations import generate_synthetic_pressure_observations
from personal_weather.route import RoutePoint, generate_synthetic_route


class RouteDataTests(unittest.TestCase):
    def setUp(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        self.grid = WeatherGrid(
            timestamps=[start, start + timedelta(hours=1)],
            latitudes=[35.0, 36.0],
            longitudes=[139.0, 140.0],
            variables={
                "temperature_c": [
                    [[0.0, 2.0], [4.0, 6.0]],
                    [[10.0, 12.0], [14.0, 16.0]],
                ],
                "pressure_hpa": [
                    [[1000.0, 1000.0], [1000.0, 1000.0]],
                    [[1010.0, 1010.0], [1010.0, 1010.0]],
                ],
            },
        )

    def test_route_is_deterministic_bounded_and_timezone_aware(self) -> None:
        kwargs = {
            "start_time": datetime(2026, 1, 1, 9, tzinfo=timezone(timedelta(hours=9))),
            "latitude_bounds": (35.0, 35.1),
            "longitude_bounds": (139.0, 139.1),
            "duration_minutes": 10,
            "interval_minutes": 5,
            "seed": 7,
        }
        first = generate_synthetic_route(**kwargs)
        self.assertEqual(first, generate_synthetic_route(**kwargs))
        self.assertEqual(len(first), 3)
        self.assertTrue(all(35 <= p.latitude <= 35.1 for p in first))
        self.assertTrue(all(p.timestamp.tzinfo is not None for p in first))

    def test_extracts_trilinearly_interpolated_features(self) -> None:
        point = RoutePoint(35.5, 139.5, None, datetime(2026, 1, 1, 0, 30, tzinfo=UTC))
        feature = extract_weather_features(self.grid, [point])[0]
        self.assertAlmostEqual(feature.values["temperature_c"], 8.0)
        self.assertAlmostEqual(feature.values["pressure_hpa"], 1005.0)

    def test_rejects_route_point_outside_grid(self) -> None:
        point = RoutePoint(34.0, 139.5, None, datetime(2026, 1, 1, tzinfo=UTC))
        with self.assertRaisesRegex(ValueError, "latitude"):
            extract_weather_features(self.grid, [point])

    def test_fixed_coarse_time_retains_route_timestamps(self) -> None:
        route = (
            RoutePoint(35.5, 139.5, None, datetime(2026, 1, 1, 0, 10, tzinfo=UTC)),
            RoutePoint(35.75, 139.75, None, datetime(2026, 1, 1, 0, 20, tzinfo=UTC)),
        )

        features = extract_weather_features_at_time(
            self.grid, route, sample_time=datetime(2026, 1, 1, tzinfo=UTC)
        )

        self.assertEqual([item.timestamp for item in features], [point.timestamp for point in route])

    def test_synthetic_observations_are_sparse_and_deterministic(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        route = tuple(
            RoutePoint(35.5, 139.5, None, start + timedelta(minutes=10 * i)) for i in range(4)
        )
        kwargs = {"every_n_points": 2, "noise_std_hpa": 0.2, "seed": 42}
        first = generate_synthetic_pressure_observations(self.grid, route, **kwargs)
        self.assertEqual(
            first, generate_synthetic_pressure_observations(self.grid, route, **kwargs)
        )
        self.assertEqual(len(first), 2)
        self.assertEqual([o.timestamp for o in first], [route[0].timestamp, route[2].timestamp])

    def test_naive_datetimes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "timezone-aware"):
            RoutePoint(35.0, 139.0, None, datetime(2026, 1, 1))  # noqa: DTZ001


if __name__ == "__main__":
    unittest.main()
