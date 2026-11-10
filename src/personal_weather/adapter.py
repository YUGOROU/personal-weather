"""Small, Aurora-independent adapter for route-level weather prediction."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

PREDICTION_NAMES = (
    "rain_probability",
    "precipitation",
    "temperature_c",
    "wind_u",
    "wind_v",
)


class PersonalWeatherAdapter(nn.Module):
    """Fuse weather, route, and optional personal-observation tokens.

    All inputs are batch-first.  ``weather_features`` and ``route_features``
    have shape ``[batch, route_points, feature_dim]``.  Observations, when
    supplied, have shape ``[batch, observations, observation_feature_dim]``.
    Masks use ``True`` for a real token and ``False`` for padding.

    This module deliberately consumes generic weather features rather than an
    Aurora object.  A backend can therefore stay frozen and pass its sampled
    route features through this narrow tensor interface.
    """

    def __init__(
        self,
        weather_feature_dim: int,
        route_feature_dim: int,
        observation_feature_dim: int = 7,
        sky_feature_dim: int | None = None,
        *,
        model_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        dimensions = {
            "weather_feature_dim": weather_feature_dim,
            "route_feature_dim": route_feature_dim,
            "observation_feature_dim": observation_feature_dim,
            "model_dim": model_dim,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "feedforward_dim": feedforward_dim,
        }
        if sky_feature_dim is not None:
            dimensions["sky_feature_dim"] = sky_feature_dim
        for name, value in dimensions.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if model_dim % num_heads:
            raise ValueError("model_dim must be divisible by num_heads")

        self.weather_feature_dim = weather_feature_dim
        self.route_feature_dim = route_feature_dim
        self.observation_feature_dim = observation_feature_dim
        self.sky_feature_dim = sky_feature_dim

        self.weather_encoder = nn.Sequential(
            nn.Linear(weather_feature_dim, model_dim), nn.LayerNorm(model_dim)
        )
        self.route_encoder = nn.Sequential(
            nn.Linear(route_feature_dim, model_dim), nn.LayerNorm(model_dim)
        )
        self.observation_encoder = nn.Sequential(
            nn.Linear(observation_feature_dim, model_dim), nn.LayerNorm(model_dim)
        )
        self.sky_encoder = (
            nn.Sequential(nn.Linear(sky_feature_dim, model_dim), nn.LayerNorm(model_dim))
            if sky_feature_dim is not None
            else None
        )
        self.route_fusion = nn.Linear(model_dim * 2, model_dim)
        self.no_observation_embedding = nn.Parameter(torch.zeros(model_dim))
        self.no_sky_embedding = (
            nn.Parameter(torch.zeros(model_dim)) if sky_feature_dim is not None else None
        )

        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(model_dim),
            enable_nested_tensor=False,
        )
        self.route_head = nn.Linear(model_dim, len(PREDICTION_NAMES))

    def forward(
        self,
        weather_features: Tensor,
        route_features: Tensor,
        personal_observations: Tensor | None = None,
        *,
        route_mask: Tensor | None = None,
        observation_mask: Tensor | None = None,
        sky_observations: Tensor | None = None,
        sky_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Return named ``[batch, route_points]`` prediction tensors."""
        batch_size, route_points = self._validate_route_inputs(weather_features, route_features)
        route_mask = self._normalise_mask(
            route_mask,
            batch_size=batch_size,
            token_count=route_points,
            device=route_features.device,
            name="route_mask",
            default=True,
        )
        if not route_mask.any(dim=1).all():
            raise ValueError("each sample must contain at least one unmasked route point")

        weather_token = self.weather_encoder(weather_features)
        route_token = self.route_encoder(route_features)
        tokens = self.route_fusion(torch.cat((weather_token, route_token), dim=-1))
        padding_mask = ~route_mask

        if personal_observations is None:
            if observation_mask is not None:
                raise ValueError(
                    "observation_mask cannot be supplied without personal_observations"
                )
            tokens = tokens + self.no_observation_embedding.view(1, 1, -1)
        else:
            self._validate_observations(personal_observations, batch_size, route_features)
            observation_count = personal_observations.shape[1]
            observation_mask = self._normalise_mask(
                observation_mask,
                batch_size=batch_size,
                token_count=observation_count,
                device=route_features.device,
                name="observation_mask",
                default=True,
            )
            # A padded batch may contain samples with no observation tokens at
            # all.  Give those samples exactly the same route-token treatment
            # as the ``personal_observations=None`` path.
            no_observation = ~observation_mask.any(dim=1)
            tokens = tokens + (
                no_observation[:, None, None] * self.no_observation_embedding.view(1, 1, -1)
            )
            observation_tokens = self.observation_encoder(personal_observations)
            tokens = torch.cat((tokens, observation_tokens), dim=1)
            padding_mask = torch.cat((padding_mask, ~observation_mask), dim=1)

        if sky_observations is None:
            if sky_mask is not None:
                raise ValueError("sky_mask cannot be supplied without sky_observations")
            if self.no_sky_embedding is not None:
                tokens = torch.cat(
                    (
                        tokens[:, :route_points] + self.no_sky_embedding.view(1, 1, -1),
                        tokens[:, route_points:],
                    ),
                    dim=1,
                )
        else:
            if self.sky_encoder is None or self.sky_feature_dim is None:
                raise ValueError("sky_observations require sky_feature_dim in the adapter config")
            self._validate_context_features(
                sky_observations,
                self.sky_feature_dim,
                "sky_observations",
                batch_size,
                route_features,
            )
            sky_count = sky_observations.shape[1]
            sky_mask = self._normalise_mask(
                sky_mask,
                batch_size=batch_size,
                token_count=sky_count,
                device=route_features.device,
                name="sky_mask",
                default=True,
            )
            no_sky = ~sky_mask.any(dim=1)
            if self.no_sky_embedding is not None:
                tokens = torch.cat(
                    (
                        tokens[:, :route_points]
                        + no_sky[:, None, None] * self.no_sky_embedding.view(1, 1, -1),
                        tokens[:, route_points:],
                    ),
                    dim=1,
                )
            sky_tokens = self.sky_encoder(sky_observations)
            tokens = torch.cat((tokens, sky_tokens), dim=1)
            padding_mask = torch.cat((padding_mask, ~sky_mask), dim=1)

        encoded = self.transformer(tokens, src_key_padding_mask=padding_mask)
        raw = self.route_head(encoded[:, :route_points])
        values = torch.stack(
            (
                torch.sigmoid(raw[..., 0]),
                F.softplus(raw[..., 1]),
                raw[..., 2],
                raw[..., 3],
                raw[..., 4],
            ),
            dim=-1,
        )
        values = values.masked_fill(~route_mask.unsqueeze(-1), 0.0)
        return {name: values[..., index] for index, name in enumerate(PREDICTION_NAMES)}

    def _validate_route_inputs(
        self, weather_features: Tensor, route_features: Tensor
    ) -> tuple[int, int]:
        self._validate_feature_tensor(
            weather_features, self.weather_feature_dim, "weather_features"
        )
        self._validate_feature_tensor(route_features, self.route_feature_dim, "route_features")
        if weather_features.shape[:2] != route_features.shape[:2]:
            raise ValueError(
                "weather_features and route_features must share batch and route dimensions"
            )
        if weather_features.device != route_features.device:
            raise ValueError("weather_features and route_features must be on the same device")
        if weather_features.dtype != route_features.dtype:
            raise ValueError("weather_features and route_features must have the same dtype")
        if not weather_features.is_floating_point() or not route_features.is_floating_point():
            raise TypeError("weather_features and route_features must be floating point")
        return route_features.shape[0], route_features.shape[1]

    @staticmethod
    def _validate_feature_tensor(tensor: Tensor, feature_dim: int, name: str) -> None:
        if tensor.ndim != 3:
            raise ValueError(f"{name} must have shape [batch, tokens, features]")
        if tensor.shape[-1] != feature_dim:
            raise ValueError(f"{name} last dimension must be {feature_dim}, got {tensor.shape[-1]}")
        if tensor.shape[0] == 0 or tensor.shape[1] == 0:
            raise ValueError(f"{name} cannot have an empty batch or token dimension")

    def _validate_observations(
        self, observations: Tensor, batch_size: int, reference: Tensor
    ) -> None:
        self._validate_feature_tensor(
            observations, self.observation_feature_dim, "personal_observations"
        )
        if observations.shape[0] != batch_size:
            raise ValueError("personal_observations batch dimension must match route_features")
        if observations.device != reference.device or observations.dtype != reference.dtype:
            raise ValueError(
                "personal_observations must have the same device and dtype as route_features"
            )
        if not observations.is_floating_point():
            raise TypeError("personal_observations must be floating point")

    def _validate_context_features(
        self,
        features: Tensor,
        feature_dim: int,
        name: str,
        batch_size: int,
        reference: Tensor,
    ) -> None:
        self._validate_feature_tensor(features, feature_dim, name)
        if features.shape[0] != batch_size:
            raise ValueError(f"{name} batch dimension must match route_features")
        if features.device != reference.device or features.dtype != reference.dtype:
            raise ValueError(f"{name} must have the same device and dtype as route_features")
        if not features.is_floating_point():
            raise TypeError(f"{name} must be floating point")

    @staticmethod
    def _normalise_mask(
        mask: Tensor | None,
        *,
        batch_size: int,
        token_count: int,
        device: torch.device,
        name: str,
        default: bool,
    ) -> Tensor:
        if mask is None:
            return torch.full((batch_size, token_count), default, dtype=torch.bool, device=device)
        if mask.shape != (batch_size, token_count):
            raise ValueError(
                f"{name} must have shape {(batch_size, token_count)}, got {tuple(mask.shape)}"
            )
        if mask.dtype != torch.bool:
            raise TypeError(f"{name} must have dtype torch.bool")
        if mask.device != device:
            raise ValueError(f"{name} must be on the same device as the inputs")
        return mask


def stack_predictions(predictions: Mapping[str, Tensor]) -> Tensor:
    """Stack named predictions as ``[..., 5]`` in the documented order."""
    missing = [name for name in PREDICTION_NAMES if name not in predictions]
    if missing:
        raise KeyError(f"missing prediction fields: {missing}")
    tensors = [predictions[name] for name in PREDICTION_NAMES]
    if any(tensor.shape != tensors[0].shape for tensor in tensors[1:]):
        raise ValueError("all prediction fields must have the same shape")
    return torch.stack(tensors, dim=-1)
