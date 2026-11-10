# Personal Weather

A small transformer adapter that fuses a coarse weather forecast with a route and sparse personal pressure readings to predict rain, temperature, and wind along the way.

![Route forecast with and without personal observations, plus paired metrics](docs/demo.png)

## Idea

Weather apps answer for a point. A commute is a sequence: twelve stops, five minutes apart, each with its own chance of rain. Coarse forecasts (Aurora at 0.25°, six-hourly) are far too smooth for that, but a phone's barometer is a real, if noisy, local measurement.

This project tests whether a tiny adapter can learn to use those few readings to sharpen a route-level forecast, without retraining the large model. The backbone stays frozen and exposes only feature tensors, so the adapter is cheap to train and easy to evaluate in pairs.

## Current status

- The adapter, route sampling, observation types, and metrics are implemented and covered by 23 tests.
- The full Aurora checkpoint runs one forward pass on GPU and produces route features for Tokyo points.
- Adapter training runs end to end on synthetic routes; the paired evaluation reports gain per metric.
- Real-data training with WeatherBench2/ERA5 has not shown forecast skill; the integration run is too small to claim anything.
- Minute-scale rain and the value of personal observations remain open questions.

## How it works

1. A route is a time-ordered list of lat/lon points; a coarse forecast grid is bilinearly interpolated at each point.
2. Weather features and route features are projected, fused, and passed through a two-layer transformer encoder.
3. Optional personal observations (barometer readings with time and position) are added as extra tokens; samples without them get a learned "no observation" embedding.
4. One head predicts rain probability, precipitation, temperature, and wind u/v per route point.
5. Evaluation runs the same samples twice — with and without observations — and reports `without − with` for each loss.

## Try it

```bash
uv sync --extra dev
uv run pytest
uv run python demo/render.py     # writes docs/demo.html
```

## Notes

Research prototype. The demo uses a synthetic weather grid, so its numbers show the pipeline runs, not forecast quality. Aurora weights are not included.
