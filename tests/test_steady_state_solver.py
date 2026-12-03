import numpy as np
import pytest

from thermo1d.boundary_conditions import Dirichlet, Neumann, Robin
from thermo1d.models import Layer, Material, Wall
from thermo1d.problems import SteadyStateProblem
from thermo1d.solutions import SteadyStateSolution
from thermo1d.solver import SteadyStateSolver
from thermo1d.units import celsius_to_kelvin, kelvin_to_celsius


@pytest.fixture
def wall():
    return Wall((Layer(Material("Concrete", 1.5), 0.2),))


@pytest.mark.parametrize(
    ("right", "expected"),
    [
        pytest.param(Dirichlet(293.15), (600, 293.15, 333.15, -400, 80), id="DD"),
        pytest.param(Neumann(300), (300, 333.15, 353.15, -200, 40), id="DN"),
        pytest.param(
            Robin(293.15, 10),
            (342.857142857, 327.435714286, 350.292857143, -228.571428571, 45.714285714),
            id="DR",
        ),
    ],
)
def test_reference_problems(wall, right, expected):
    solution = SteadyStateSolver().solve(SteadyStateProblem(wall, Dirichlet(373.15), right))

    assert isinstance(solution, SteadyStateSolution)
    assert solution.temperature_at(0) == 373.15
    actual = (
        solution.heat_flux, solution.t_right, solution.temperature_at(0.1),
        solution.temperature_gradient, solution.temperature_drop,
    )
    assert actual == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    ("right", "expected_flux", "expected_right"),
    [
        (Dirichlet(373.15), 0, 373.15),
        (Dirichlet(413.15), -300, 413.15),
        (Neumann(0), 0, 373.15),
        (Neumann(-300), -300, 413.15),
        (Robin(373.15, 10), 0, 373.15),
        (Robin(453.15, 10), -342.857142857, 418.864285714),
    ],
)
def test_zero_flux_and_reverse_transfer(wall, right, expected_flux, expected_right):
    solution = SteadyStateSolver().solve(SteadyStateProblem(wall, Dirichlet(373.15), right))

    assert solution.heat_flux == pytest.approx(expected_flux, rel=1e-9, abs=1e-9)
    assert solution.t_right == pytest.approx(expected_right, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("ambient", [293.15, 373.15, 453.15])
def test_robin_satisfies_fourier_and_newton_laws(wall, ambient):
    solution = SteadyStateSolver().solve(
        SteadyStateProblem(wall, Dirichlet(373.15), Robin(ambient, 10))
    )

    conduction = 1.5 * (373.15 - solution.t_right) / 0.2
    convection = 10 * (solution.t_right - ambient)
    assert conduction == pytest.approx(solution.heat_flux)
    assert convection == pytest.approx(solution.heat_flux)


def test_equivalent_boundary_conditions_agree_on_common_grid(wall):
    solver = SteadyStateSolver()
    coordinates = np.array([0, 0.05, 0.1, 0.15, 0.2])

    for right in (Dirichlet(333.15), Neumann(300), Robin(303.15, 10)):
        solution = solver.solve(SteadyStateProblem(wall, Dirichlet(373.15), right))
        assert (solution.heat_flux, solution.temperature_gradient, solution.temperature_drop) == (
            pytest.approx((300, -200, 40), rel=1e-9, abs=1e-9)
        )
        np.testing.assert_allclose(
            solution.temperature_at(coordinates), [373.15, 363.15, 353.15, 343.15, 333.15],
            rtol=1e-9, atol=1e-9,
        )


def test_temperature_scale_preserves_gradient_drop_and_heat_flux(wall):
    problem = SteadyStateProblem(wall, Dirichlet(celsius_to_kelvin(100)), Neumann(300))
    x, kelvin = SteadyStateSolver().solve(problem).sample(3)
    celsius = kelvin_to_celsius(kelvin)

    np.testing.assert_allclose(celsius, [100, 80, 60])
    for profile in (kelvin, celsius):
        gradient = np.diff(profile) / np.diff(x)
        np.testing.assert_allclose(gradient, -200)
        np.testing.assert_allclose(-1.5 * gradient, 300)
        assert profile[0] - profile[-1] == pytest.approx(40)


def test_zero_flux_stays_finite_without_representable_wall_resistance():
    wall = Wall((Layer(Material("Test material", 1e-308), 1e308),))
    problem = SteadyStateProblem(wall, Dirichlet(300), Neumann(0))

    x, temperature = SteadyStateSolver().solve(problem).sample(3)

    assert x.dtype == temperature.dtype == np.float64
    np.testing.assert_array_equal(x, [0.0, 5e307, 1e308])
    np.testing.assert_array_equal(temperature, [300.0, 300.0, 300.0])


def test_neumann_solution_is_grid_independent(wall):
    solution = SteadyStateSolver().solve(SteadyStateProblem(wall, Dirichlet(373.15), Neumann(300)))

    for n_points in (3, 101, 1001):
        x, temperature = solution.sample(n_points)
        shared_indices = [0, n_points // 2, -1]
        np.testing.assert_allclose(x[shared_indices], [0, 0.1, 0.2])
        np.testing.assert_allclose(temperature[shared_indices], [373.15, 353.15, 333.15])
        assert solution.temperature_at(0.137) == pytest.approx(345.75)
        assert solution.heat_flux == 300


@pytest.mark.parametrize("left", [Neumann(0), Robin(293.15, 10)])
@pytest.mark.parametrize("right", [Dirichlet(293.15), Neumann(0), Robin(293.15, 10)])
def test_rejects_unsupported_boundary_combinations(wall, left, right):
    combination = f"{type(left).__name__}–{type(right).__name__}"
    with pytest.raises(NotImplementedError, match=combination):
        SteadyStateSolver().solve(SteadyStateProblem(wall, left, right))


def test_rejects_multilayer_wall(wall):
    multilayer = Wall((*wall.layers, Layer(Material("Insulation", 0.04), 0.05)))
    with pytest.raises(NotImplementedError, match="однослойную стенку"):
        SteadyStateSolver().solve(SteadyStateProblem(multilayer, Dirichlet(373.15), Neumann(0)))


@pytest.mark.parametrize("problem", [None, "invalid"])
def test_rejects_wrong_problem_type(problem):
    with pytest.raises(TypeError, match="SteadyStateProblem"):
        SteadyStateSolver().solve(problem)


def test_rejects_temperature_below_absolute_zero(wall):
    problem = SteadyStateProblem(wall, Dirichlet(39), Neumann(300))

    with pytest.raises(ValueError, match="ниже 0 K"):
        SteadyStateSolver().solve(problem)


@pytest.mark.parametrize(
    ("left_temperature", "right"), [(40, Dirichlet(0)), (40, Neumann(300)), (0, Neumann(0))],
)
def test_accepts_absolute_zero_at_right_surface(wall, left_temperature, right):
    solution = SteadyStateSolver().solve(
        SteadyStateProblem(wall, Dirichlet(left_temperature), right)
    )

    assert solution.t_right == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("length", "conductivity", "left", "right", "message"),
    [
        (1e308, 1e-308, 300, Dirichlet(200), "сопротивление стенки"),
        (1e-308, 1e308, 300, Dirichlet(200), "сопротивление стенки"),
        (1.0, 1.0, 300, Robin(200, 1e-308 / 10), "сопротивление с теплоотдачей"),
        (1e-308, 1.0, 300, Dirichlet(200), "плотность теплового потока"),
        (1.0, 1e-308, 300, Neumann(1e308), "градиента"),
        (2.0, 1.0, 300, Neumann(1e308), "температура.*конечной"),
        (2.0, 1.0, 300, Neumann(-1e308), "температура.*конечной"),
        (1.0, 1.0, 1e308, Neumann(-1e308), "температура.*конечной"),
    ],
)
def test_rejects_unrepresentable_derived_quantities(length, conductivity, left, right, message):
    wall = Wall((Layer(Material("Test material", conductivity), length),))
    with pytest.raises(ValueError, match=message):
        SteadyStateSolver().solve(SteadyStateProblem(wall, Dirichlet(left), right))


def test_solver_is_reusable_and_preserves_input_objects(wall):
    left, right = Dirichlet(373.15), Neumann(300)
    problem = SteadyStateProblem(wall, left, right)
    solver = SteadyStateSolver()

    first = solver.solve(problem)
    other = solver.solve(SteadyStateProblem(wall, Dirichlet(293.15), Robin(293.15, 10)))
    repeated = solver.solve(problem)

    assert first == repeated
    assert other.heat_flux == 0
    assert problem.wall is wall and problem.left_bc is left and problem.right_bc is right
    assert wall == Wall((Layer(Material("Concrete", 1.5), 0.2),))
    assert left.temperature == 373.15 and right.heat_flux == 300
