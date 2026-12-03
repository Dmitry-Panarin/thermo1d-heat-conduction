"""Граничные условия одномерной теплопроводности."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _require_finite_real(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} должен быть действительным числом")
    if not isfinite(value):
        raise ValueError(f"{name} должен быть конечным числом")


@dataclass(frozen=True)
class Dirichlet:
    """Заданная температура поверхности `temperature` в °C."""

    temperature: float

    def __post_init__(self) -> None:
        _require_finite_real(self.temperature, "temperature")


@dataclass(frozen=True)
class Neumann:
    """Заданная компонента плотности теплового потока `heat_flux` в Вт/м².

    Компонента отсчитывается вдоль глобальной оси x, направленной слева направо.
    """

    heat_flux: float

    def __post_init__(self) -> None:
        _require_finite_real(self.heat_flux, "heat_flux")


@dataclass(frozen=True)
class Robin:
    """Теплоотдача между поверхностью и окружающей средой.

    `ambient_temperature` задаётся в °C, `heat_transfer_coefficient` — в Вт/(м²·К).
    Знак потока вдоль оси x зависит от ориентации поверхности и учитывается
    решателем.
    """

    ambient_temperature: float
    heat_transfer_coefficient: float

    def __post_init__(self) -> None:
        _require_finite_real(self.ambient_temperature, "ambient_temperature")
        _require_finite_real(self.heat_transfer_coefficient, "heat_transfer_coefficient")
        if self.heat_transfer_coefficient <= 0:
            raise ValueError("heat_transfer_coefficient должен быть больше нуля")


BoundaryCondition = Dirichlet | Neumann | Robin
