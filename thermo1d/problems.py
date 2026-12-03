"""Постановки задач одномерной теплопроводности."""

from dataclasses import dataclass

from thermo1d.boundary_conditions import BoundaryCondition
from thermo1d.models import Wall


@dataclass(frozen=True)
class SteadyStateProblem:
    """Стационарная задача для стенки с условиями на левой и правой поверхностях."""

    wall: Wall
    left_bc: BoundaryCondition
    right_bc: BoundaryCondition

    def __post_init__(self) -> None:
        if not isinstance(self.wall, Wall):
            raise TypeError("wall должен быть экземпляром Wall")
        if not isinstance(self.left_bc, BoundaryCondition):
            raise TypeError("left_bc должен быть экземпляром Dirichlet, Neumann или Robin")
        if not isinstance(self.right_bc, BoundaryCondition):
            raise TypeError("right_bc должен быть экземпляром Dirichlet, Neumann или Robin")
