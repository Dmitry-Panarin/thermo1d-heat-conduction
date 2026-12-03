import numpy as np
import pytest

from thermo1d.solver import solve_steady_wall


def test_default_grid_and_surface_temperatures():
    x, temperature = solve_steady_wall(0.2, 1.5, 100, 300)

    assert x.shape == temperature.shape == (100,)
    np.testing.assert_allclose(x[[0, -1]], [0.0, 0.2])
    np.testing.assert_allclose(temperature[[0, -1]], [100, 60])


@pytest.mark.parametrize(
    ("heat_flux", "expected"),
    [(300, [100, 80, 60]), (0, [100, 100, 100]), (-300, [100, 120, 140])],
)
def test_linear_profile_for_both_flux_directions_and_zero(heat_flux, expected):
    x, temperature = solve_steady_wall(0.2, 1.5, 100, heat_flux, n_points=3)

    np.testing.assert_allclose(x, [0.0, 0.1, 0.2])
    np.testing.assert_allclose(temperature, expected)


def test_accepts_two_nodes_and_numpy_integer():
    x, temperature = solve_steady_wall(0.2, 1.5, 100, 300, n_points=np.int64(2))

    np.testing.assert_allclose(x, [0.0, 0.2])
    np.testing.assert_allclose(temperature, [100, 60])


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
        ("t_left", "100"),
        ("heat_flux", -np.inf),
        ("heat_flux", 1j),
        ("n_points", 1),
        ("n_points", 2.0),
        ("n_points", True),
    ],
)
def test_rejects_invalid_input(parameter, value):
    arguments = dict(length=0.2, conductivity=1.5, t_left=100, heat_flux=300)
    arguments[parameter] = value

    with pytest.raises(ValueError, match=parameter):
        solve_steady_wall(**arguments)
