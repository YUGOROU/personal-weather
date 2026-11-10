"""Metrics for route-level personal weather predictions.

The helpers in this module deliberately operate on plain tensors and mappings so
they can be reused by both the command-line scripts and downstream inference.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor


def _flat_float(value: Tensor) -> Tensor:
    return torch.as_tensor(value).detach().float().reshape(-1)


def rain_metrics(rain_probability: Tensor, rain_target: Tensor) -> dict[str, float]:
    """Return accuracy, Brier score, and BCE for rain probabilities.

    Inputs may have any matching shape. Probabilities must already be in
    ``[0, 1]``; keeping sigmoid outside this function avoids silently treating
    probabilities as logits (or vice versa).
    """

    probability = _flat_float(rain_probability)
    target = _flat_float(rain_target)
    if probability.shape != target.shape:
        raise ValueError(
            f"rain probability and target shapes differ: {probability.shape} != {target.shape}"
        )
    if probability.numel() == 0:
        raise ValueError("rain metrics require at least one value")
    if not bool(torch.isfinite(probability).all() and torch.isfinite(target).all()):
        raise ValueError("rain probability and target must be finite")
    if not bool(((probability >= 0) & (probability <= 1)).all()):
        raise ValueError("rain probability must be in [0, 1]")
    if not bool(((target == 0) | (target == 1)).all()):
        raise ValueError("rain target must contain only 0 and 1")

    accuracy = ((probability >= 0.5) == target.bool()).float().mean()
    brier = (probability - target).square().mean()
    bce = torch.nn.functional.binary_cross_entropy(probability, target)
    return {
        "rain_accuracy": accuracy.item(),
        "rain_brier": brier.item(),
        "rain_bce": bce.item(),
    }


def mean_absolute_error(prediction: Tensor, target: Tensor, *, name: str) -> float:
    """Compute element-wise MAE after validating shape and finite values."""

    prediction = torch.as_tensor(prediction).detach().float()
    target = torch.as_tensor(target).detach().float()
    if prediction.shape != target.shape:
        raise ValueError(
            f"{name} prediction and target shapes differ: {prediction.shape} != {target.shape}"
        )
    if prediction.numel() == 0:
        raise ValueError(f"{name} MAE requires at least one value")
    if not bool(torch.isfinite(prediction).all() and torch.isfinite(target).all()):
        raise ValueError(f"{name} prediction and target must be finite")
    return (prediction - target).abs().mean().item()


def route_weather_metrics(
    prediction: Mapping[str, Tensor], target: Mapping[str, Tensor]
) -> dict[str, float]:
    """Compute the initial route metrics specified by the design document.

    Required keys are ``rain_probability``, ``rain``, ``precipitation``,
    ``temperature_c``, ``wind_u``, and ``wind_v``. Wind MAE is the mean
    component-wise absolute error over both u and v.
    """

    metrics = rain_metrics(prediction["rain_probability"], target["rain"])
    metrics["precipitation_mae"] = mean_absolute_error(
        prediction["precipitation"], target["precipitation"], name="precipitation"
    )
    metrics["temperature_mae"] = mean_absolute_error(
        prediction["temperature_c"], target["temperature_c"], name="temperature"
    )
    predicted_wind = torch.stack(
        (torch.as_tensor(prediction["wind_u"]), torch.as_tensor(prediction["wind_v"])), dim=-1
    )
    target_wind = torch.stack(
        (torch.as_tensor(target["wind_u"]), torch.as_tensor(target["wind_v"])), dim=-1
    )
    metrics["wind_mae"] = mean_absolute_error(predicted_wind, target_wind, name="wind")
    return metrics


def personal_observation_gain(
    without_observation: Mapping[str, float], with_observation: Mapping[str, float]
) -> dict[str, float]:
    """Return ``without - with`` for loss/error metrics shared by two runs.

    Accuracy is intentionally excluded: the documented gain convention is for
    losses, where a positive value means that personal observations helped.
    """

    loss_keys = ("rain_bce", "rain_brier", "precipitation_mae", "temperature_mae", "wind_mae")
    return {
        f"{key}_gain": float(without_observation[key]) - float(with_observation[key])
        for key in loss_keys
        if key in without_observation and key in with_observation
    }
