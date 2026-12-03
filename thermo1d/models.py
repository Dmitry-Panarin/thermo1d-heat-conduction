"""Материалы и геометрия плоской стенки."""

from dataclasses import dataclass
from math import isfinite
from numbers import Real


def _require_positive_finite(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} должен быть конечным положительным числом")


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
        return self.thickness / self.material.conductivity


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
        return sum(layer.thickness for layer in self.layers)

    @property
    def thermal_resistance(self) -> float:
        """Суммарное термическое сопротивление на единицу площади, м²·К/Вт."""
        return sum(layer.thermal_resistance for layer in self.layers)
