"""Преобразования абсолютных температур на границе вычислительного ядра."""

from numbers import Real
from typing import overload

import numpy as np


_CELSIUS_OFFSET = 273.15


def _convert_temperature(
    temperature: float | np.ndarray, minimum: float, offset: float,
) -> float | np.ndarray:
    is_array = isinstance(temperature, np.ndarray)
    if is_array:
        if temperature.dtype.kind not in "iuf":
            raise TypeError("temperature должен содержать действительные числа")
        values = np.asarray(temperature, dtype=np.result_type(temperature.dtype, np.float64))
    else:
        if isinstance(temperature, bool) or not isinstance(temperature, Real):
            raise TypeError("temperature должен быть действительным числом")
        try:
            values = float(temperature)
        except OverflowError as error:
            raise ValueError("temperature выходит за диапазон float") from error

    if not np.all(np.isfinite(values)):
        raise ValueError("temperature должен содержать только конечные значения")
    if np.any(values < minimum):
        raise ValueError("temperature ниже абсолютного нуля")

    with np.errstate(over="ignore", invalid="ignore"):
        converted = values + offset
    if not np.all(np.isfinite(converted)):
        raise ValueError("результат преобразования температуры не является конечным")
    if is_array:
        return np.asarray(converted)
    return float(converted)


@overload
def celsius_to_kelvin(temperature: float) -> float: ...


@overload
def celsius_to_kelvin(temperature: np.ndarray) -> np.ndarray: ...


def celsius_to_kelvin(temperature: float | np.ndarray) -> float | np.ndarray:
    """Преобразовать абсолютную температуру из °C в K с сохранением формы."""
    return _convert_temperature(temperature, -_CELSIUS_OFFSET, _CELSIUS_OFFSET)


@overload
def kelvin_to_celsius(temperature: float) -> float: ...


@overload
def kelvin_to_celsius(temperature: np.ndarray) -> np.ndarray: ...


def kelvin_to_celsius(temperature: float | np.ndarray) -> float | np.ndarray:
    """Преобразовать абсолютную температуру из K в °C с сохранением формы."""
    return _convert_temperature(temperature, 0.0, -_CELSIUS_OFFSET)
