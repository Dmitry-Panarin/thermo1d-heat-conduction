"""Демонстрационный расчёт для однородной стенки."""

from thermo1d.boundary_conditions import Dirichlet, Neumann
from thermo1d.models import Layer, Material, Wall
from thermo1d.problems import SteadyStateProblem
from thermo1d.solver import SteadyStateSolver
from thermo1d.units import kelvin_to_celsius


def main() -> None:
    material = Material("Concrete", conductivity=1.5)
    layer = Layer(material, thickness=0.2)
    wall = Wall((layer,))
    problem = SteadyStateProblem(
        wall,
        left_bc=Dirichlet(temperature=373.15),
        right_bc=Neumann(heat_flux=300),
    )
    solution = SteadyStateSolver().solve(problem)
    right_kelvin = solution.t_right
    right_celsius = kelvin_to_celsius(right_kelvin)
    print(f"Температура правой поверхности: {right_kelvin:.2f} K ({right_celsius:.1f} °C)")


if __name__ == "__main__":
    main()
