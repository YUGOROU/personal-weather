import pytest
import torch

from personal_weather.metrics import personal_observation_gain, rain_metrics, route_weather_metrics


def test_rain_metrics() -> None:
    result = rain_metrics(torch.tensor([0.1, 0.8, 0.6]), torch.tensor([0.0, 1.0, 0.0]))

    assert result["rain_accuracy"] == pytest.approx(2 / 3)
    assert result["rain_brier"] == pytest.approx((0.01 + 0.04 + 0.36) / 3)
    assert result["rain_bce"] > 0


def test_rain_metrics_rejects_logits() -> None:
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        rain_metrics(torch.tensor([-1.0, 2.0]), torch.tensor([0.0, 1.0]))


def test_route_weather_metrics() -> None:
    prediction = {
        "rain_probability": torch.tensor([0.2, 0.9]),
        "precipitation": torch.tensor([1.0, 5.0]),
        "temperature_c": torch.tensor([20.0, 22.0]),
        "wind_u": torch.tensor([1.0, 3.0]),
        "wind_v": torch.tensor([2.0, 6.0]),
    }
    target = {
        "rain": torch.tensor([0.0, 1.0]),
        "precipitation": torch.tensor([0.0, 3.0]),
        "temperature_c": torch.tensor([19.0, 25.0]),
        "wind_u": torch.tensor([0.0, 1.0]),
        "wind_v": torch.tensor([4.0, 5.0]),
    }

    result = route_weather_metrics(prediction, target)

    assert result["rain_accuracy"] == 1.0
    assert result["precipitation_mae"] == 1.5
    assert result["temperature_mae"] == 2.0
    assert result["wind_mae"] == 1.5


def test_personal_observation_gain_uses_loss_direction() -> None:
    without = {
        "rain_accuracy": 0.5,
        "rain_bce": 0.7,
        "rain_brier": 0.3,
        "precipitation_mae": 2.0,
        "temperature_mae": 1.0,
        "wind_mae": 0.8,
    }
    with_observation = {
        "rain_accuracy": 0.8,
        "rain_bce": 0.5,
        "rain_brier": 0.2,
        "precipitation_mae": 1.5,
        "temperature_mae": 1.1,
        "wind_mae": 0.4,
    }

    result = personal_observation_gain(without, with_observation)

    assert result == pytest.approx(
        {
            "rain_bce_gain": 0.2,
            "rain_brier_gain": 0.1,
            "precipitation_mae_gain": 0.5,
            "temperature_mae_gain": -0.1,
            "wind_mae_gain": 0.4,
        }
    )
