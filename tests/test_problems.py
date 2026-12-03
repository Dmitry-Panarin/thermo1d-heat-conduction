from dataclasses import FrozenInstanceError

import pytest

from thermo1d.boundary_conditions import BoundaryCondition, Dirichlet, Neumann, Robin
from thermo1d.models import Layer, Material, Wall
from thermo1d.problems import SteadyStateProblem


@pytest.fixture
def wall() -> Wall:
    return Wall((Layer(Material("Concrete", 1.5), 0.2),))


@pytest.mark.parametrize(
    "left_bc",
    [Dirichlet(373.15), Neumann(300), Robin(293.15, 10)],
    ids=["left-dirichlet", "left-neumann", "left-robin"],
)
@pytest.mark.parametrize(
    "right_bc",
    [Dirichlet(333.15), Neumann(200), Robin(303.15, 12)],
    ids=["right-dirichlet", "right-neumann", "right-robin"],
)
def test_problem_preserves_input_objects_for_all_boundary_combinations(
    wall: Wall, left_bc: BoundaryCondition, right_bc: BoundaryCondition,
) -> None:
    problem = SteadyStateProblem(wall, left_bc, right_bc)

    assert problem.wall is wall
    assert problem.left_bc is left_bc
    assert problem.right_bc is right_bc


def test_problem_accepts_multilayer_wall(wall: Wall) -> None:
    insulation = Layer(Material("Insulation", 0.04), 0.05)
    multilayer_wall = Wall((*wall.layers, insulation))

    problem = SteadyStateProblem(multilayer_wall, Dirichlet(373.15), Neumann(300))

    assert problem.wall is multilayer_wall
    assert problem.wall.layers == (wall.layers[0], insulation)


@pytest.mark.parametrize("field", ["wall", "left_bc", "right_bc"])
@pytest.mark.parametrize("value", ["invalid", None])
def test_problem_rejects_invalid_field_types(wall: Wall, field: str, value: object) -> None:
    arguments: dict[str, object] = {
        "wall": wall,
        "left_bc": Dirichlet(373.15),
        "right_bc": Neumann(300),
    }
    arguments[field] = value

    with pytest.raises(TypeError, match=field):
        SteadyStateProblem(**arguments)


def test_problem_requires_both_boundary_conditions(wall: Wall) -> None:
    with pytest.raises(TypeError, match="right_bc"):
        SteadyStateProblem(wall, Dirichlet(373.15))


@pytest.mark.parametrize("field", ["wall", "left_bc", "right_bc"])
def test_problem_is_immutable(wall: Wall, field: str) -> None:
    problem = SteadyStateProblem(wall, Dirichlet(373.15), Neumann(300))

    with pytest.raises(FrozenInstanceError):
        setattr(problem, field, getattr(problem, field))


def test_separate_problems_can_share_a_wall(wall: Wall) -> None:
    fixed_flux = Neumann(300)
    convection = Robin(293.15, 10)
    first = SteadyStateProblem(wall, Dirichlet(373.15), fixed_flux)
    second = SteadyStateProblem(wall, Dirichlet(353.15), convection)

    assert first.wall is second.wall is wall
    assert first.right_bc is fixed_flux
    assert second.right_bc is convection
