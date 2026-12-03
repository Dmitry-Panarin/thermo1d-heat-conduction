"""Аналитические решения задач одномерной теплопроводности."""

from numbers import Integral, Real

import numpy as np
from numpy.typing import NDArray


def solve_steady_wall(
    length: float,
    conductivity: float,
    t_left: float,
    heat_flux: float,
    n_points: int = 100,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Рассчитать стационарный профиль температуры в однородной стенке.

    length — толщина стенки в м, conductivity — постоянная теплопроводность
    в Вт/(м·К), t_left — температура при x = 0 в °C. Положительный heat_flux
    (Вт/м²) направлен вдоль оси x. Внутренние источники теплоты отсутствуют.

    Возвращает (x, temperature) — два массива из n_points значений,
    включая обе поверхности. При недопустимых параметрах выдаёт ValueError.
    """
    parameters = {
        "length": length,
        "conductivity": conductivity,
        "t_left": t_left,
        "heat_flux": heat_flux,
    }
    for name, value in parameters.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not np.isfinite(float(value))
        ):
            raise ValueError(f"{name} должен быть конечным действительным числом")

    if length <= 0:
        raise ValueError("length должен быть больше нуля")
    if conductivity <= 0:
        raise ValueError("conductivity должен быть больше нуля")
    if (
        isinstance(n_points, bool)
        or not isinstance(n_points, Integral)
        or n_points < 2
    ):
        raise ValueError("n_points должен быть целым числом не меньше двух")

    x = np.linspace(0.0, float(length), num=int(n_points), dtype=np.float64)
    temperature = float(t_left) - (float(heat_flux) / float(conductivity)) * x
    return x, temperature
