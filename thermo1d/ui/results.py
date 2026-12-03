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

    saved_unit, saved_points = st.session_state.get("graph_preferences", ("C", 100))
    if "graph_unit" not in st.session_state:
        st.session_state["graph_unit"] = saved_unit
    if "graph_points" not in st.session_state:
        st.session_state["graph_points"] = saved_points
    scale, points, size = st.columns(3)
    graph_unit = scale.selectbox(
        "Шкала графика", tuple(TEMPERATURE_LABELS), index=None,
        format_func=TEMPERATURE_LABELS.__getitem__, key="graph_unit",
    )
    n_points = points.number_input(
        "Число точек графика", min_value=2, max_value=2000, value=None, key="graph_points",
    )
    width = size.slider(
        "Ширина графика, px", min_value=400, max_value=1400, step=50,
        value=st.session_state.get("saved_graph_width", 900), key="graph_width",
    )
    st.session_state["saved_graph_width"] = width
    graph_unit = graph_unit if graph_unit is not None else saved_unit
    n_points = n_points if n_points is not None else saved_points
    st.session_state["graph_preferences"] = (graph_unit, n_points)

    figure, _ = plot_temperature(solution, n_points, graph_unit)
    try:
        with BytesIO() as png:
            figure.savefig(png, format="png", bbox_inches="tight", dpi=200)
            chart_png = png.getvalue()
    finally:
        plt.close(figure)
        figure.clear()
    st.image(chart_png, width=width, alt="Температурный профиль стенки")
    st.download_button(
        "Скачать график в PNG", chart_png, "temperature-profile.png",
        mime="image/png", on_click="ignore",
    )
