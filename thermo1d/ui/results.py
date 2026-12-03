"""Численные результаты и график готового решения."""

from io import BytesIO

import matplotlib.pyplot as plt
import streamlit as st

from thermo1d.solutions import SteadyStateSolution
from thermo1d.ui.inputs import TEMPERATURE_LABELS
from thermo1d.units import kelvin_to_celsius
from thermo1d.visualization import plot_temperature


def render_results(solution: SteadyStateSolution, resistance: float, unit: str) -> None:
    """Показать результаты и подготовить PNG для скачивания из памяти."""
    t_left, t_right = solution.t_left, solution.t_right
    if unit == "C":
        t_left = kelvin_to_celsius(t_left)
        t_right = kelvin_to_celsius(t_right)
    label = TEMPERATURE_LABELS[unit]

    st.header("Результаты расчёта")
    left, center, right = st.columns(3)
    left.metric("Левая поверхность", f"{t_left:.8g} {label}")
    center.metric("Правая поверхность", f"{t_right:.8g} {label}")
    right.metric("Плотность теплового потока", f"{solution.heat_flux:.8g} Вт/м²")
    left.metric("Температурный градиент", f"{solution.temperature_gradient:.8g} K/м")
    center.metric("Температурный перепад", f"{solution.temperature_drop:.8g} K")
    right.metric("Термическое сопротивление стенки", f"{resistance:.8g} м²·К/Вт")

    scale, points = st.columns(2)
    graph_unit = scale.selectbox(
        "Шкала графика", tuple(TEMPERATURE_LABELS),
        format_func=TEMPERATURE_LABELS.__getitem__, key="graph_unit",
    )
    n_points = points.number_input(
        "Число точек графика", min_value=2, max_value=2000, value=100, key="graph_points",
    )
    figure, _ = plot_temperature(solution, n_points, graph_unit)
    try:
        with BytesIO() as png:
            figure.savefig(png, format="png")
            st.pyplot(figure)
            st.download_button(
                "Скачать график в PNG", png.getvalue(), "temperature-profile.png",
                mime="image/png", on_click="ignore",
            )
    finally:
        plt.close(figure)
        figure.clear()
