"""Аналитическое температурное поле однородной стенки."""

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral, Real
from typing import overload

import numpy as np


def _finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} должен быть действительным числом")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} выходит за диапазон float") from error
    if not isfinite(number):
        raise ValueError(f"{name} должен быть конечным числом")
    if number == 0 and value != 0:
        raise ValueError(f"{name} округляется до нуля в диапазоне float")
    return number


@dataclass(frozen=True)
class SteadyStateSolution:
    """Стационарный профиль в однородной стенке без источников теплоты.

    length задаётся в м, постоянная conductivity — в Вт/(м·К), t_left — в K.
    Положительный heat_flux (Вт/м²) направлен вдоль оси x слева направо.
    """

    length: float
    conductivity: float
    t_left: float
    heat_flux: float
    _right_endpoint: float | None = field(default=None, kw_only=True, repr=False)

    def __post_init__(self) -> None:
        length = _finite_float(self.length, "length")
        conductivity = _finite_float(self.conductivity, "conductivity")
        t_left = _finite_float(self.t_left, "t_left")
        _finite_float(self.heat_flux, "heat_flux")
        if length <= 0:
            raise ValueError("length должен быть больше нуля")
        if conductivity <= 0:
            raise ValueError("conductivity должен быть больше нуля")
        if t_left < 0:
            raise ValueError("t_left не может быть ниже 0 K")
        if self._right_endpoint is not None:
            t_right = _finite_float(self._right_endpoint, "t_right")
            if t_right < 0:
                raise ValueError("t_right не может быть ниже 0 K")

    @property
    def t_right(self) -> float:
        """Абсолютная температура правой поверхности, K."""
        return self.temperature_at(self.length)

    @property
    def temperature_gradient(self) -> float:
        """Производная температуры вдоль оси x, К/м."""
        gradient = -float(self.heat_flux) / float(self.conductivity)
        if not isfinite(gradient):
            raise ValueError("переполнение при вычислении температурного градиента")
        if gradient == 0 and self.heat_flux != 0:
            raise ValueError("температурный градиент округляется до нуля")
        return gradient

    @property
    def temperature_drop(self) -> float:
        """Разность температур левой и правой поверхностей, К."""
        _ = self.t_right  # Проверить физическую допустимость профиля.
        gradient = self.temperature_gradient
        drop = -gradient * float(self.length)
        if not isfinite(drop):
            raise ValueError("переполнение при вычислении перепада температуры")
        if drop == 0 and gradient != 0:
            raise ValueError("перепад температуры округляется до нуля")
        return drop

    @overload
    def temperature_at(self, x: float) -> float: ...

    @overload
    def temperature_at(self, x: np.ndarray) -> np.ndarray: ...

    def temperature_at(self, x: float | np.ndarray) -> float | np.ndarray:
        """Вычислить температуру в K для координат в метрах внутри стенки."""
        if isinstance(x, np.ndarray):
            if x.dtype.kind not in "iuf":
                raise TypeError("x должен содержать действительные числа")
            coordinates = np.asarray(x, dtype=np.result_type(x.dtype, np.float64))
            if not np.all(np.isfinite(coordinates)):
                raise ValueError("x должен содержать только конечные координаты")
        else:
            coordinates = _finite_float(x, "x")

        if np.any(coordinates < 0) or np.any(coordinates > float(self.length)):
            raise ValueError("координаты x должны лежать в пределах стенки [0, length]")

        gradient = self.temperature_gradient
        with np.errstate(over="ignore", invalid="ignore"):
            if self._right_endpoint is None or gradient == 0:
                temperature = float(self.t_left) + gradient * coordinates
            else:
                # Интерполяция сохраняет значения на обеих поверхностях.
                fraction = coordinates / float(self.length)
                temperature = (1.0 - fraction) * float(self.t_left) + fraction * self._right_endpoint
        if not np.all(np.isfinite(temperature)):
            raise ValueError("рассчитанная температура стенки не является конечной")
        if np.any(temperature < 0):
            raise ValueError("рассчитанная температура стенки ниже 0 K")
        if isinstance(x, np.ndarray):
            return np.asarray(temperature)
        return float(temperature)

    def sample(self, n_points: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Вернуть равномерную сетку в м и температуры в K с обеими поверхностями."""
        if isinstance(n_points, bool) or not isinstance(n_points, Integral):
            raise TypeError("n_points должен быть целым числом")
        if n_points < 2:
            raise ValueError("n_points должен быть не меньше двух")

        x = np.linspace(0.0, float(self.length), num=int(n_points))
        return x, self.temperature_at(x)
