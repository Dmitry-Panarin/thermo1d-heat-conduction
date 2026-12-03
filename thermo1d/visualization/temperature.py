"""Построение температурного профиля с помощью Matplotlib."""

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from thermo1d.solutions import SteadyStateSolution
from thermo1d.units import kelvin_to_celsius


def plot_temperature(
    solution: SteadyStateSolution,
    n_points: int = 100,
    temperature_unit: str = "K",
) -> tuple[Figure, Axes]:
    """Построить профиль температуры в K или °C по координате x в метрах.

    Возвращает фигуру и оси. Отображением, сохранением и закрытием фигуры
    управляет вызывающий код.
    """
    if not isinstance(solution, SteadyStateSolution):
        raise TypeError("solution должен быть экземпляром SteadyStateSolution")
    if not isinstance(temperature_unit, str) or temperature_unit not in ("K", "C"):
        raise ValueError('temperature_unit должен быть "K" или "C"')

    x, temperature = solution.sample(n_points)
    unit_label = "K"
    if temperature_unit == "C":
        temperature = kelvin_to_celsius(temperature)
        unit_label = "°C"

    figure = Figure()
    axes = figure.subplots()
    axes.plot(x, temperature)
    axes.set_xlabel("Координата x, м")
    axes.set_ylabel(f"Температура, {unit_label}")
    axes.set_title("Температурный профиль стенки")
    axes.grid(True)
    return figure, axes
