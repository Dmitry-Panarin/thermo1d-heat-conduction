from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from thermo1d.solutions import SteadyStateSolution


@pytest.fixture
def solution() -> SteadyStateSolution:
    return SteadyStateSolution(0.2, 1.5, 373.15, 300)


@pytest.mark.parametrize(
    ("x", "expected"),
    [(0, 373.15), (0.1, 353.15), (0.2, 333.15), (0.137, 345.75)],
    ids=["A01", "A02", "A03", "A04"],
)
def test_temperature_at_scalar(solution: SteadyStateSolution, x: float, expected: float) -> None:
    temperature = solution.temperature_at(x)

    assert isinstance(temperature, float)
    assert temperature == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "x",
    [
        pytest.param(-0.01, id="A05"),
        pytest.param(0.21, id="A06"),
        pytest.param(np.nan, id="A07"),
        pytest.param(np.inf, id="A08"),
        pytest.param(np.array([0.0, 0.21]), id="A10"),
        -np.inf,
        np.array([0.0, np.nan]),
        np.array([0.0, np.inf]),
        np.array([0.0, -np.inf]),
        np.array([-0.01, 0.0]),
    ],
)
def test_temperature_at_rejects_invalid_values(
    solution: SteadyStateSolution, x: float | np.ndarray,
) -> None:
    with pytest.raises(ValueError):
        solution.temperature_at(x)


@pytest.mark.parametrize(
    "x",
    [True, "0.1", None, 1j, [0.0, 0.1], np.array([True]), np.array([1j]),
     np.array(["0.1"]), np.array([0.1], dtype=object)],
)
def test_temperature_at_rejects_invalid_types(solution: SteadyStateSolution, x: object) -> None:
    with pytest.raises(TypeError, match="x"):
        solution.temperature_at(x)


@pytest.mark.parametrize(
    ("x", "expected"),
    [
        pytest.param(np.array([0, 0.1, 0.2]), [373.15, 353.15, 333.15], id="A09"),
        (np.array([[0, 0.05], [0.1, 0.2]]), [[373.15, 363.15], [353.15, 333.15]]),
        (np.array(0.1), 353.15),
    ],
)
def test_temperature_at_preserves_array_shape_and_input(
    solution: SteadyStateSolution, x: np.ndarray, expected: np.typing.ArrayLike,
) -> None:
    before = x.copy()
    x.setflags(write=False)

    temperature = solution.temperature_at(x)

    assert isinstance(temperature, np.ndarray)
    assert temperature.shape == x.shape
    np.testing.assert_allclose(temperature, expected, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize(
    ("heat_flux", "t_right", "gradient", "drop", "profile"),
    [
        (300, 333.15, -200, 40, [373.15, 353.15, 333.15]),
        (0, 373.15, 0, 0, [373.15, 373.15, 373.15]),
        (-300, 413.15, 200, -40, [373.15, 393.15, 413.15]),
    ],
)
def test_temperature_properties_and_flux_direction(
    heat_flux: float, t_right: float, gradient: float, drop: float, profile: list[float],
) -> None:
    solution = SteadyStateSolution(0.2, 1.5, 373.15, heat_flux)

    assert solution.t_right == pytest.approx(t_right, rel=1e-9, abs=1e-9)
    assert solution.temperature_gradient == pytest.approx(gradient, rel=1e-9, abs=1e-9)
    assert solution.temperature_drop == pytest.approx(drop, rel=1e-9, abs=1e-9)
    np.testing.assert_allclose(
        solution.temperature_at(np.array([0, 0.1, 0.2])), profile, rtol=1e-9, atol=1e-9,
    )


def test_profile_is_linear(solution: SteadyStateSolution) -> None:
    left, midpoint, right = solution.temperature_at(np.array([0.021, 0.1, 0.179]))

    assert midpoint == pytest.approx((left + right) / 2, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("n_points", [2, 100, 1000, np.int64(3)])
def test_sample_is_uniform_and_includes_both_surfaces(
    solution: SteadyStateSolution, n_points: int,
) -> None:
    x, temperature = solution.sample(n_points)

    assert isinstance(x, np.ndarray) and isinstance(temperature, np.ndarray)
    assert x.shape == temperature.shape == (n_points,)
    assert x[0] == 0.0
    assert x[-1] == 0.2
    np.testing.assert_allclose(np.diff(x), 0.2 / (n_points - 1), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(temperature[[0, -1]], [373.15, 333.15], rtol=1e-9, atol=1e-9)


def test_sample_defaults_to_100_points(solution: SteadyStateSolution) -> None:
    x, temperature = solution.sample()

    assert x.shape == temperature.shape == (100,)


@pytest.mark.parametrize("n_points", [1, 0, -10])
def test_sample_requires_at_least_two_points(solution: SteadyStateSolution, n_points: int) -> None:
    with pytest.raises(ValueError, match="n_points"):
        solution.sample(n_points)


@pytest.mark.parametrize("n_points", [10.5, 2.0, True, "100"])
def test_sample_rejects_non_integer_types(solution: SteadyStateSolution, n_points: object) -> None:
    with pytest.raises(TypeError, match="n_points"):
        solution.sample(n_points)


def test_solution_is_independent_of_sampling_grid(solution: SteadyStateSolution) -> None:
    assert solution.temperature_at(0.137) == pytest.approx(345.75, abs=1e-9)

    for n_points in (3, 101, 1001):
        x, temperature = solution.sample(n_points)
        shared_indices = [0, n_points // 2, -1]
        np.testing.assert_allclose(x[shared_indices], [0, 0.1, 0.2], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(
            temperature[shared_indices], [373.15, 353.15, 333.15], rtol=1e-9, atol=1e-9,
        )
        assert solution.heat_flux == 300
        assert solution.temperature_at(0.137) == pytest.approx(345.75, abs=1e-9)


@pytest.mark.parametrize("field", ["length", "conductivity", "t_left", "heat_flux"])
@pytest.mark.parametrize(
    ("value", "error"),
    [(np.nan, ValueError), (np.inf, ValueError), (-np.inf, ValueError),
     (True, TypeError), ("1", TypeError), (None, TypeError), (1j, TypeError)],
)
def test_constructor_rejects_invalid_parameters(
    field: str, value: object, error: type[Exception],
) -> None:
    parameters: dict[str, object] = dict(length=0.2, conductivity=1.5, t_left=373.15, heat_flux=300)
    parameters[field] = value

    with pytest.raises(error, match=field):
        SteadyStateSolution(**parameters)


@pytest.mark.parametrize("field", ["length", "conductivity"])
@pytest.mark.parametrize("value", [0, -1])
def test_constructor_requires_positive_length_and_conductivity(field: str, value: float) -> None:
    parameters = dict(length=0.2, conductivity=1.5, t_left=373.15, heat_flux=300)
    parameters[field] = value

    with pytest.raises(ValueError, match=field):
        SteadyStateSolution(**parameters)


@pytest.mark.parametrize("field", ["length", "conductivity", "t_left", "heat_flux"])
def test_solution_is_immutable(solution: SteadyStateSolution, field: str) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(solution, field, 1)


def test_solution_rejects_negative_absolute_temperature():
    with pytest.raises(ValueError, match="t_left"):
        SteadyStateSolution(0.2, 1.5, -0.001, 0)


def test_solution_accepts_absolute_zero():
    solution = SteadyStateSolution(0.2, 1.5, 0, 0)

    assert solution.t_right == 0.0


def test_solution_rejects_a_sample_below_absolute_zero():
    solution = SteadyStateSolution(0.2, 1.5, 39, 300)

    assert solution.temperature_at(0) == 39.0
    with pytest.raises(ValueError, match="ниже 0 K"):
        solution.sample()


def test_solution_rejects_overflowing_gradient_before_evaluating_at_zero():
    solution = SteadyStateSolution(1.0, 1e-308, 300.0, 1e308)

    with pytest.raises(ValueError, match="градиента"):
        _ = solution.temperature_gradient
    with pytest.raises(ValueError, match="градиента"):
        solution.temperature_at(0.0)
    with pytest.raises(ValueError, match="градиента"):
        solution.temperature_at(np.array([0.0, 0.5]))


@pytest.mark.parametrize("heat_flux", [1e308, -1e308])
def test_solution_rejects_overflow_in_temperature_product(heat_flux):
    solution = SteadyStateSolution(2.0, 1.0, 300.0, heat_flux)

    assert solution.temperature_at(0.0) == 300.0
    with pytest.raises(ValueError, match="температура.*конечной"):
        solution.temperature_at(np.array([0.0, 2.0]))


def test_solution_rejects_overflow_in_temperature_sum():
    solution = SteadyStateSolution(1.0, 1.0, 1e308, -1e308)

    assert solution.temperature_at(0.0) == 1e308
    with pytest.raises(ValueError, match="температура.*конечной"):
        _ = solution.t_right
    with pytest.raises(ValueError, match="температура.*конечной"):
        _ = solution.temperature_drop
    with pytest.raises(ValueError, match="температура.*конечной"):
        solution.sample(2)


@pytest.mark.parametrize("heat_flux", [1e-15, -1e-15])
def test_small_drop_retains_sign_and_magnitude_even_when_surface_temperatures_round_equal(heat_flux):
    solution = SteadyStateSolution(1.0, 1.0, 300.0, heat_flux)

    assert solution.t_right == solution.t_left
    assert solution.temperature_drop == pytest.approx(heat_flux, rel=1e-12, abs=0)
