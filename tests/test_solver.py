import numpy as np
import pytest

from thermo1d.solver import solve_steady_wall
from thermo1d.units import celsius_to_kelvin, kelvin_to_celsius


def test_default_grid_and_surface_temperatures():
    x, temperature = solve_steady_wall(0.2, 1.5, 373.15, 300)

    assert x.shape == temperature.shape == (100,)
    np.testing.assert_allclose(x[[0, -1]], [0.0, 0.2])
    np.testing.assert_allclose(temperature[[0, -1]], [373.15, 333.15])


@pytest.mark.parametrize(
    ("heat_flux", "expected"),
    [(300, [373.15, 353.15, 333.15]), (0, [373.15, 373.15, 373.15]), (-300, [373.15, 393.15, 413.15])],
)
def test_linear_profile_for_both_flux_directions_and_zero(heat_flux, expected):
    x, temperature = solve_steady_wall(0.2, 1.5, 373.15, heat_flux, n_points=3)

    np.testing.assert_allclose(x, [0.0, 0.1, 0.2])
    np.testing.assert_allclose(temperature, expected)


def test_accepts_two_nodes_and_numpy_integer():
    x, temperature = solve_steady_wall(0.2, 1.5, 373.15, 300, n_points=np.int64(2))

    np.testing.assert_allclose(x, [0.0, 0.2])
    np.testing.assert_allclose(temperature, [373.15, 333.15])


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("length", 0),
        ("length", -1),
        ("length", np.inf),
        ("conductivity", 0),
        ("conductivity", -1),
        ("conductivity", np.nan),
        ("t_left", np.nan),
        ("t_left", -0.001),
        ("t_left", "100"),
        ("heat_flux", -np.inf),
        ("heat_flux", 1j),
        ("n_points", 1),
        ("n_points", 2.0),
        ("n_points", True),
    ],
)
def test_rejects_invalid_input(parameter, value):
    arguments = dict(length=0.2, conductivity=1.5, t_left=373.15, heat_flux=300)
    arguments[parameter] = value

    with pytest.raises(ValueError, match=parameter):
        solve_steady_wall(**arguments)


@pytest.mark.parametrize(("t_left", "heat_flux"), [(0, 0), (40, 300)])
def test_accepts_absolute_zero_at_a_surface(t_left, heat_flux):
    _, temperature = solve_steady_wall(0.2, 1.5, t_left, heat_flux)

    assert temperature[-1] == 0.0


def test_rejects_profile_below_absolute_zero():
    with pytest.raises(ValueError, match="ниже 0 K"):
        solve_steady_wall(0.2, 1.5, 39, 300)


def test_temperature_scale_preserves_gradient_drop_and_heat_flux():
    x, kelvin = solve_steady_wall(0.2, 1.5, celsius_to_kelvin(100), 300, n_points=3)
    celsius = kelvin_to_celsius(kelvin)

    np.testing.assert_allclose(celsius, [100, 80, 60])
    for profile in (kelvin, celsius):
        gradient = np.diff(profile) / np.diff(x)
        np.testing.assert_allclose(gradient, -200)
        np.testing.assert_allclose(-1.5 * gradient, 300)
        assert profile[0] - profile[-1] == pytest.approx(40)
