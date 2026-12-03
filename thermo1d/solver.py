"""Аналитические решения задач одномерной теплопроводности."""

from math import isfinite

from thermo1d.boundary_conditions import Dirichlet, Neumann, Robin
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
        right_endpoint = None
        driving_difference = 0.0
        if isinstance(right, Dirichlet):
            right_endpoint = float(right.temperature)
            driving_difference = t_left - right_endpoint
            heat_flux = driving_difference / wall.thermal_resistance
        elif isinstance(right, Neumann):
            heat_flux = float(right.heat_flux)
        elif isinstance(right, Robin):
            coefficient = float(right.heat_transfer_coefficient)
            wall_resistance = wall.thermal_resistance
            film_resistance = 1.0 / coefficient
            total_resistance = wall_resistance + film_resistance
            if not isfinite(total_resistance):
                raise ValueError("суммарное термическое сопротивление с теплоотдачей неконечно")
            ambient = float(right.ambient_temperature)
            driving_difference = t_left - ambient
            heat_flux = driving_difference / total_resistance
            # Взвешенные температуры исключают вычитание близких величин у 0 K.
            right_endpoint = (
                t_left * (film_resistance / total_resistance)
                + ambient * (wall_resistance / total_resistance)
            )
            if right_endpoint == 0 and heat_flux != 0:
                raise ValueError("температура правой поверхности Robin округляется до нуля")
        else:
            raise NotImplementedError(f"условие {type(right).__name__} справа не поддерживается")

        if not isfinite(heat_flux):
            raise ValueError("рассчитанная плотность теплового потока не является конечной")
        if heat_flux == 0 and driving_difference != 0:
            raise ValueError("рассчитанная плотность теплового потока округляется до нуля")

        layer = wall.layers[0]
        solution = SteadyStateSolution(
            length=layer.thickness,
            conductivity=layer.material.conductivity,
            t_left=t_left,
            heat_flux=heat_flux,
            _right_endpoint=right_endpoint,
        )
        # Левую температуру проверяет конструктор. Для линейного поля
        # проверка правой поверхности охватывает оставшуюся границу диапазона.
        _ = solution.temperature_drop
        return solution
