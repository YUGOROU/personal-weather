"""Render a route forecast demo with and without personal pressure observations.

Trains the adapter briefly on synthetic routes, then draws both variants for one
held-out route and reports the paired metrics. Everything is seeded and offline:
the weather grid is synthetic, so the numbers show that the code path works,
not that the model forecasts well.

    python demo/render.py     # writes docs/demo.html
"""

from __future__ import annotations

import html
import json
import math
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from personal_weather.adapter import PersonalWeatherAdapter  # noqa: E402
from personal_weather.data import WeatherGrid, extract_weather_features  # noqa: E402
from personal_weather.metrics import personal_observation_gain, route_weather_metrics  # noqa: E402
from personal_weather.model import PersonalWeatherModel  # noqa: E402
from personal_weather.observations import (  # noqa: E402
    generate_synthetic_pressure_observations,
)
from personal_weather.route import RoutePoint, generate_synthetic_route  # noqa: E402

OUTPUT = ROOT / "docs" / "demo.html"
START = datetime(2026, 9, 22, 9, tzinfo=UTC)
LAT_BOUNDS = (35.5, 35.9)
LON_BOUNDS = (139.5, 139.9)
ROUTE_POINTS = 12
OBSERVATION_EVERY = 3


def build_grid() -> WeatherGrid:
    """A coarse 6-hourly forecast with a smooth temperature and pressure field."""
    times = [START + timedelta(hours=6 * index) for index in range(8)]
    latitudes = [35.4 + 0.1 * index for index in range(6)]
    longitudes = [139.4 + 0.1 * index for index in range(6)]
    temperature, pressure, rain = [], [], []
    for t_index, _ in enumerate(times):
        temp_plane, press_plane, rain_plane = [], [], []
        for y, latitude in enumerate(latitudes):
            temp_row, press_row, rain_row = [], [], []
            for x, longitude in enumerate(longitudes):
                temp_row.append(18.0 + 2.0 * math.sin(latitude * 3 + t_index) + 0.5 * x)
                press_row.append(1012.0 + 3.0 * math.cos(longitude * 4 - t_index) - 0.4 * y)
                rain_row.append(0.35 + 0.3 * math.sin((x + y + t_index) * 0.9))
            temp_plane.append(temp_row)
            press_plane.append(press_row)
            rain_plane.append(rain_row)
        temperature.append(temp_plane)
        pressure.append(press_plane)
        rain.append(rain_plane)
    return WeatherGrid(
        timestamps=times,
        latitudes=latitudes,
        longitudes=longitudes,
        variables={
            "temperature_c": temperature,
            "pressure_hpa": pressure,
            "rain": rain,
            "wind_u": [[[2.0 + 0.3 * x for x in range(6)] for _ in range(6)] for _ in times],
            "wind_v": [[[1.0 - 0.2 * y for y in range(6)] for _ in range(6)] for _ in times],
        },
    )


def route_features(route: tuple[RoutePoint, ...], grid: WeatherGrid) -> torch.Tensor:
    features = extract_weather_features(grid, route)
    rows = []
    for index, feature in enumerate(features):
        rows.append(
            [
                feature.values["temperature_c"] / 20.0,
                (feature.values["pressure_hpa"] - 1012.0) / 10.0,
                feature.values["rain"],
                index / max(1, len(features) - 1),
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def weather_features(route: tuple[RoutePoint, ...], grid: WeatherGrid) -> torch.Tensor:
    features = extract_weather_features(grid, route)
    return torch.tensor(
        [
            [
                feature.values["temperature_c"] / 20.0,
                (feature.values["pressure_hpa"] - 1012.0) / 10.0,
                feature.values["rain"],
                feature.values["wind_u"] / 5.0,
                feature.values["wind_v"] / 5.0,
            ]
            for feature in features
        ],
        dtype=torch.float32,
    )


def observation_features(observations, route: tuple[RoutePoint, ...]) -> torch.Tensor:
    rows = []
    for observation in observations:
        nearest = min(
            range(len(route)),
            key=lambda index: (route[index].latitude - observation.latitude) ** 2
            + (route[index].longitude - observation.longitude) ** 2,
        )
        rows.append(
            [
                (observation.pressure_hpa - 1012.0) / 10.0,
                nearest / max(1, len(route) - 1),
                observation.latitude - route[0].latitude,
                observation.longitude - route[0].longitude,
                (observation.horizontal_accuracy_m or 0.0) / 100.0,
                0.0,
                1.0,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def sample(seed: int, grid: WeatherGrid, *, noise: float):
    route = generate_synthetic_route(
        start_time=START + timedelta(minutes=7 * seed),
        latitude_bounds=LAT_BOUNDS,
        longitude_bounds=LON_BOUNDS,
        duration_minutes=55,
        interval_minutes=5,
        seed=seed,
    )
    observations = generate_synthetic_pressure_observations(
        grid, route, every_n_points=OBSERVATION_EVERY, noise_std_hpa=noise, seed=seed
    )
    weather = weather_features(route, grid)
    target = {
        "rain": (weather[:, 2] > 0.5).float(),
        "rain_probability": weather[:, 2],
        "precipitation": weather[:, 2] * 2.0,
        "temperature_c": weather[:, 0] * 20.0,
        "wind_u": weather[:, 3] * 5.0,
        "wind_v": weather[:, 4] * 5.0,
    }
    return {
        "route": route,
        "weather": weather,
        "route_features": route_features(route, grid),
        "observations": observation_features(observations, route),
        "observation_count": len(observations),
        "target": target,
    }


def train(model: PersonalWeatherModel, batches: list[dict]) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(60):
        for batch in batches:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                batch["weather"].unsqueeze(0),
                batch["route_features"].unsqueeze(0),
                batch["observations"].unsqueeze(0),
            )
            target = {key: value.unsqueeze(0) for key, value in batch["target"].items()}
            loss = (
                torch.nn.functional.binary_cross_entropy(
                    prediction["rain_probability"], target["rain"]
                )
                + (prediction["temperature_c"] - target["temperature_c"]).abs().mean() / 20.0
                + (prediction["precipitation"] - target["precipitation"]).abs().mean()
            )
            loss.backward()
            optimizer.step()


def _polyline(points: list[tuple[float, float]], width: int, height: int) -> str:
    return " ".join(f"{x * width:.1f},{height - y * height:.1f}" for x, y in points)


def _chart(series: dict[str, tuple[list[float], str]], height: int = 120) -> str:
    width = 520
    values = [value for values, _ in series.values() for value in values]
    low, high = min(values), max(values)
    span = high - low or 1.0
    lines = []
    for name, (values, colour) in series.items():
        points = [
            (index / max(1, len(values) - 1), (value - low) / span) for index, value in enumerate(values)
        ]
        lines.append(
            f'<polyline points="{_polyline(points, width, height)}" fill="none" stroke="{colour}" stroke-width="2"/>'
        )
    legend = "".join(
        f'<span><i class="swatch" style="background:{colour}"></i>{html.escape(name)}</span>'
        for name, (_, colour) in series.items()
    )
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}">{"".join(lines)}</svg>'
        f'<div class="legend">{legend}</div>'
        f'<div class="range">{low:.2f} … {high:.2f}</div>'
    )


def main() -> None:
    torch.manual_seed(7)
    random.seed(7)
    grid = build_grid()
    train_batches = [sample(seed, grid, noise=0.2) for seed in range(24)]
    holdout = sample(101, grid, noise=0.2)

    adapter = PersonalWeatherAdapter(
        weather_feature_dim=5,
        route_feature_dim=4,
        observation_feature_dim=7,
        model_dim=32,
        num_heads=4,
        num_layers=2,
        feedforward_dim=64,
        dropout=0.0,
    )
    model = PersonalWeatherModel(adapter)
    train(model, train_batches)

    model.eval()
    with torch.inference_mode():
        weather = holdout["weather"].unsqueeze(0)
        route = holdout["route_features"].unsqueeze(0)
        observations = holdout["observations"].unsqueeze(0)
        without = model(weather, route)
        with_obs = model(weather, route, observations)

    target = {key: value.unsqueeze(0) for key, value in holdout["target"].items()}
    without_metrics = route_weather_metrics(without, target)
    with_metrics = route_weather_metrics(with_obs, target)
    gain = personal_observation_gain(without_metrics, with_metrics)

    temp_without = without["temperature_c"][0].tolist()
    temp_with = with_obs["temperature_c"][0].tolist()
    target_temp = holdout["target"]["temperature_c"].tolist()
    rain_without = without["rain_probability"][0].tolist()
    rain_with = with_obs["rain_probability"][0].tolist()

    def gain_cell(key: str) -> str:
        value = gain.get(key + "_gain")
        if value is None:
            return '<td class="flat">—</td>'
        return f'<td class="{"good" if value > 0 else "flat"}">{value:+.4f}</td>'

    metric_rows = "".join(
        f"<tr><td>{html.escape(key)}</td><td>{without_metrics[key]:.4f}</td>"
        f"<td>{with_metrics[key]:.4f}</td>{gain_cell(key)}</tr>"
        for key in without_metrics
    )

    cards = [
        (
            "Temperature along the route",
            _chart(
                {
                    "target": (target_temp, "#9fb2a5"),
                    "without observations": (temp_without, "#58c4dd"),
                    "with observations": (temp_with, "#74d89b"),
                }
            ),
        ),
        (
            "Rain probability along the route",
            _chart(
                {
                    "without observations": (rain_without, "#58c4dd"),
                    "with observations": (rain_with, "#74d89b"),
                }
            ),
        ),
    ]
    chart_html = "".join(
        f'<section class="card"><h2>{title}</h2>{svg}</section>' for title, svg in cards
    )

    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Personal Weather — route forecast</title>
<style>
:root{{color-scheme:dark}}*{{box-sizing:border-box}}
body{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;margin:0 auto;padding:28px;max-width:1100px;background:#0d1210;color:#e7efe9}}
h1{{margin:0 0 4px;font-size:22px}}h2{{margin:0 0 10px;font-size:14px;color:#9fb2a5}}
.sub{{color:#9fb2a5;margin:0 0 20px;font-size:13px;line-height:1.6;max-width:780px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(460px,1fr));gap:14px}}
.card{{background:#151c18;padding:16px;border:1px solid #2b3930;border-radius:14px}}
.range{{color:#6f8477;font-size:11px;margin-top:4px}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;font-size:11px;color:#9fb2a5;margin-top:6px}}
.swatch{{display:inline-block;width:12px;height:3px;margin-right:5px;vertical-align:middle}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{text-align:right;padding:6px 8px;border-bottom:1px solid #202923}}
th:first-child,td:first-child{{text-align:left}}
th{{color:#9fb2a5;font-weight:400}}
.good{{color:#74d89b}}.flat{{color:#9fb2a5}}
</style>
<h1>Personal Weather <small>route forecast</small></h1>
<p class="sub">{ROUTE_POINTS} route points, 5-minute spacing, one held-out route. Sparse pressure observations
every {OBSERVATION_EVERY} points ({holdout["observation_count"]} of {ROUTE_POINTS}) are fused with the coarse
forecast. Both variants are the same trained model; only the observation tokens differ.</p>
<div class="grid">{chart_html}</div>
<section class="card" style="margin-top:14px"><h2>Paired metrics on the held-out route</h2>
<table><thead><tr><th>metric</th><th>without</th><th>with</th><th>gain</th></tr></thead>
<tbody>{metric_rows}</tbody></table>
<p class="sub" style="margin:12px 0 0">Gain is <code>without − with</code> for losses, so positive is better.
The weather grid here is synthetic, so these numbers show the pipeline runs end to end, not forecast skill.</p>
</section>
</html>
"""
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(page)
    print(OUTPUT)
    print(json.dumps({"without": without_metrics, "with": with_metrics, "gain": gain}, indent=2))


if __name__ == "__main__":
    main()
