"""Public model wrapper for the personal route weather adapter."""

from __future__ import annotations

from torch import Tensor, nn

from .adapter import PersonalWeatherAdapter


class PersonalWeatherModel(nn.Module):
    """Stable training/inference API with optional pressure observations."""

    def __init__(self, adapter: PersonalWeatherAdapter) -> None:
        super().__init__()
        self.adapter = adapter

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
        return self.adapter(
            weather_features,
            route_features,
            personal_observations,
            route_mask=route_mask,
            observation_mask=observation_mask,
            sky_observations=sky_observations,
            sky_mask=sky_mask,
        )

    def compare_observations(
        self,
        weather_features: Tensor,
        route_features: Tensor,
        personal_observations: Tensor,
        *,
        route_mask: Tensor | None = None,
        observation_mask: Tensor | None = None,
    ) -> dict[str, dict[str, Tensor]]:
        """Run the same sample with and without its personal observations."""
        without = self(weather_features, route_features, route_mask=route_mask)
        with_observations = self(
            weather_features,
            route_features,
            personal_observations,
            route_mask=route_mask,
            observation_mask=observation_mask,
        )
        return {
            "without_personal_observation": without,
            "with_personal_observation": with_observations,
        }
