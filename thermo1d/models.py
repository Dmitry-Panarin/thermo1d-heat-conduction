"""Материалы и геометрия плоской стенки."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _require_positive_finite(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} должен быть конечным положительным числом")
    try:
        number = float(value)
    except OverflowError as error:
        raise ValueError(f"{name} выходит за диапазон float") from error
    if not isfinite(number) or number <= 0:
        raise ValueError(f"{name} должен быть конечным положительным числом в диапазоне float")


@dataclass(frozen=True)
class Material:
    """Материал с постоянной теплопроводностью в Вт/(м·К)."""

    name: str
    conductivity: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name должен быть непустой строкой")
        _require_positive_finite(self.conductivity, "conductivity")


@dataclass(frozen=True)
class Layer:
    """Однородный слой с толщиной в метрах."""

    material: Material
    thickness: float

    def __post_init__(self) -> None:
        if not isinstance(self.material, Material):
            raise TypeError("material должен быть экземпляром Material")
        _require_positive_finite(self.thickness, "thickness")

    @property
    def thermal_resistance(self) -> float:
        """Термическое сопротивление слоя на единицу площади, м²·К/Вт."""
        resistance = float(self.thickness) / float(self.material.conductivity)
        if not isfinite(resistance) or resistance <= 0:
            raise ValueError("термическое сопротивление слоя вне положительного диапазона float")
        return resistance


@dataclass(frozen=True)
class Wall:
    """Плоская стенка со слоями в порядке от левой поверхности к правой."""

    layers: tuple[Layer, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.layers, tuple):
            raise TypeError("layers должен быть кортежем экземпляров Layer")
        if not self.layers:
            raise ValueError("layers должен содержать хотя бы один слой")
        if not all(isinstance(layer, Layer) for layer in self.layers):
            raise TypeError("все элементы layers должны быть экземплярами Layer")

    @property
    def total_thickness(self) -> float:
        """Суммарная толщина стенки, м."""
        thickness = sum(float(layer.thickness) for layer in self.layers)
        if not isfinite(thickness):
            raise ValueError("суммарная толщина стенки выходит за диапазон float")
        return thickness

    @property
    def thermal_resistance(self) -> float:
        """Суммарное термическое сопротивление на единицу площади, м²·К/Вт."""
        resistance = sum(layer.thermal_resistance for layer in self.layers)
        if not isfinite(resistance):
            raise ValueError("термическое сопротивление стенки выходит за диапазон float")
        return resistance
