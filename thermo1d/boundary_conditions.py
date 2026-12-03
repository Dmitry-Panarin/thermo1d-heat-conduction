"""Граничные условия одномерной теплопроводности."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _require_finite_real(value: float, name: str) -> None:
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


@dataclass(frozen=True)
class Dirichlet:
    """Заданная абсолютная температура поверхности `temperature` в K."""

    temperature: float

    def __post_init__(self) -> None:
        _require_finite_real(self.temperature, "temperature")
        if self.temperature < 0:
            raise ValueError("temperature не может быть ниже 0 K")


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
    """Конвективная теплоотдача между поверхностью и окружающей средой.

    `ambient_temperature` задаётся в K, `heat_transfer_coefficient` — в Вт/(м²·К).
    Решатель учитывает направление внешней нормали при определении знака
    потока вдоль оси x.
    """

    ambient_temperature: float
    heat_transfer_coefficient: float

    def __post_init__(self) -> None:
        _require_finite_real(self.ambient_temperature, "ambient_temperature")
        if self.ambient_temperature < 0:
            raise ValueError("ambient_temperature не может быть ниже 0 K")
        _require_finite_real(self.heat_transfer_coefficient, "heat_transfer_coefficient")
        if self.heat_transfer_coefficient <= 0:
            raise ValueError("heat_transfer_coefficient должен быть больше нуля")


BoundaryCondition = Dirichlet | Neumann | Robin
