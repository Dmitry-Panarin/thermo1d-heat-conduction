"""Аналитические решения задач одномерной теплопроводности."""

from math import isfinite

import numpy as np

from thermo1d.boundary_conditions import Dirichlet, Neumann, Robin
from thermo1d.models import Wall
from thermo1d.problems import SteadyStateProblem
from thermo1d.solutions import SteadyStateSolution


class SteadyStateSolver:
    """Аналитический решатель стационарной теплопроводности в однослойной стенке."""

    def solve(self, problem: SteadyStateProblem) -> SteadyStateSolution:
        """Решить задачу DD, DN или DR и вернуть аналитическое решение в СИ.

        Абсолютные температуры задаются в K, плотность потока в Вт/м²
        направлена вдоль глобальной оси x. Решение не зависит от сетки.
        """
        if not isinstance(problem, SteadyStateProblem):
            raise TypeError("problem должен быть экземпляром SteadyStateProblem")
        wall = problem.wall
        if len(wall.layers) != 1:
            raise NotImplementedError("решатель поддерживает только однослойную стенку")

        left = problem.left_bc
        right = problem.right_bc
        if not isinstance(left, Dirichlet):
            raise NotImplementedError(
                f"условия {type(left).__name__}–{type(right).__name__} не поддерживаются; "
                "слева требуется Dirichlet"
            )

        t_left = float(left.temperature)
        if isinstance(right, Dirichlet):
            heat_flux = (t_left - float(right.temperature)) / self._wall_resistance(wall)
        elif isinstance(right, Neumann):
            heat_flux = float(right.heat_flux)
        elif isinstance(right, Robin):
            coefficient = float(right.heat_transfer_coefficient)
            if coefficient <= 0:
                raise ValueError("коэффициент теплоотдачи вне положительного диапазона float")
            total_resistance = self._wall_resistance(wall) + 1.0 / coefficient
            if not isfinite(total_resistance):
                raise ValueError("суммарное термическое сопротивление с теплоотдачей неконечно")
            heat_flux = (t_left - float(right.ambient_temperature)) / total_resistance
        else:
            raise NotImplementedError(f"условие {type(right).__name__} справа не поддерживается")

        if not isfinite(heat_flux):
            raise ValueError("рассчитанная плотность теплового потока не является конечной")

        layer = wall.layers[0]
        solution = SteadyStateSolution(
            length=layer.thickness,
            conductivity=layer.material.conductivity,
            t_left=t_left,
            heat_flux=heat_flux,
        )
        # Левую температуру проверяет конструктор. Для линейного поля
        # проверка правой поверхности охватывает оставшуюся границу диапазона.
        _ = solution.t_right
        return solution

    @staticmethod
    def _wall_resistance(wall: Wall) -> float:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            resistance = float(wall.thermal_resistance)
        if not isfinite(resistance) or resistance <= 0:
            raise ValueError("термическое сопротивление стенки должно быть конечным и положительным")
        return resistance
