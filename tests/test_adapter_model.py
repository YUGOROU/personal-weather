import pytest

torch = pytest.importorskip("torch")

from personal_weather.adapter import PREDICTION_NAMES, PersonalWeatherAdapter, stack_predictions
from personal_weather.model import PersonalWeatherModel


def make_model(dropout=0.0):
    adapter = PersonalWeatherAdapter(
        weather_feature_dim=6,
        route_feature_dim=4,
        observation_feature_dim=7,
        model_dim=16,
        num_heads=4,
        num_layers=1,
        feedforward_dim=32,
        dropout=dropout,
    )
    return PersonalWeatherModel(adapter)


def make_sky_model(dropout=0.0):
    adapter = PersonalWeatherAdapter(
        weather_feature_dim=6,
        route_feature_dim=4,
        observation_feature_dim=7,
        sky_feature_dim=12,
        model_dim=16,
        num_heads=4,
        num_layers=1,
        feedforward_dim=32,
        dropout=dropout,
    )
    return PersonalWeatherModel(adapter)


def inputs():
    torch.manual_seed(7)
    return torch.randn(2, 5, 6), torch.randn(2, 5, 4), torch.randn(2, 3, 7)


def test_forward_with_and_without_observations_has_documented_outputs():
    model = make_model().eval()
    weather, route, observations = inputs()

    without = model(weather, route)
    with_observations = model(weather, route, observations)

    assert tuple(without) == PREDICTION_NAMES
    assert all(value.shape == (2, 5) for value in without.values())
    assert torch.all((without["rain_probability"] >= 0) & (without["rain_probability"] <= 1))
    assert torch.all(without["precipitation"] >= 0)
    assert not torch.allclose(stack_predictions(without), stack_predictions(with_observations))


def test_masks_hide_padding_and_masked_observation_values_do_not_matter():
    model = make_model().eval()
    weather, route, observations = inputs()
    route_mask = torch.tensor([[True, True, True, False, False], [True] * 5])
    observation_mask = torch.tensor([[True, False, False], [True, True, False]])
    changed = observations.clone()
    changed[~observation_mask] = 1_000_000

    first = model(
        weather,
        route,
        observations,
        route_mask=route_mask,
        observation_mask=observation_mask,
    )
    second = model(
        weather,
        route,
        changed,
        route_mask=route_mask,
        observation_mask=observation_mask,
    )

    assert torch.equal(stack_predictions(first)[0, 3:], torch.zeros(2, 5))
    assert torch.allclose(stack_predictions(first), stack_predictions(second), atol=1e-6)


def test_compare_observations_uses_the_same_output_api():
    model = make_model().eval()
    weather, route, observations = inputs()
    compared = model.compare_observations(weather, route, observations)
    assert set(compared) == {
        "without_personal_observation",
        "with_personal_observation",
    }
    assert tuple(compared["without_personal_observation"]) == PREDICTION_NAMES


def test_all_masked_observations_equal_the_no_observation_path():
    model = make_model().eval()
    weather, route, observations = inputs()
    without = model(weather, route)
    masked = model(
        weather,
        route,
        observations,
        observation_mask=torch.zeros(2, 3, dtype=torch.bool),
    )
    assert torch.allclose(stack_predictions(without), stack_predictions(masked), atol=1e-6)


def test_sky_tokens_are_optional_and_masked_values_do_not_matter():
    model = make_sky_model().eval()
    weather, route, observations = inputs()
    sky = torch.randn(2, 2, 12)
    sky_mask = torch.tensor([[True, False], [False, False]])
    changed = sky.clone()
    changed[~sky_mask] = 1_000_000

    first = model(
        weather,
        route,
        observations,
        sky_observations=sky,
        sky_mask=sky_mask,
    )
    second = model(
        weather,
        route,
        observations,
        sky_observations=changed,
        sky_mask=sky_mask,
    )
    assert torch.allclose(stack_predictions(first), stack_predictions(second), atol=1e-6)
    stack_predictions(first).sum().backward()
    assert model.adapter.sky_encoder[0].weight.grad is not None


def test_sky_input_requires_an_adapter_configured_for_sky_features():
    model = make_model().eval()
    weather, route, _ = inputs()
    with pytest.raises(ValueError, match="sky_feature_dim"):
        model(weather, route, sky_observations=torch.randn(2, 1, 12))


@pytest.mark.parametrize(
    "call, error",
    [
        (lambda m, w, r, o: m(w[:, :, :-1], r), ValueError),
        (lambda m, w, r, o: m(w, r[:, :-1]), ValueError),
        (lambda m, w, r, o: m(w, r, o[:, :, :-1]), ValueError),
        (
            lambda m, w, r, o: m(w, r, observation_mask=torch.ones(2, 3, dtype=torch.bool)),
            ValueError,
        ),
        (
            lambda m, w, r, o: m(w, r, o, observation_mask=torch.ones(2, 2, dtype=torch.bool)),
            ValueError,
        ),
        (lambda m, w, r, o: m(w, r, route_mask=torch.ones(2, 5)), TypeError),
    ],
)
def test_invalid_shapes_and_masks_fail_early(call, error):
    model = make_model()
    weather, route, observations = inputs()
    with pytest.raises(error):
        call(model, weather, route, observations)


def test_each_sample_requires_a_route_token():
    model = make_model()
    weather, route, _ = inputs()
    mask = torch.tensor([[False] * 5, [True] * 5])
    with pytest.raises(ValueError, match="at least one"):
        model(weather, route, route_mask=mask)
