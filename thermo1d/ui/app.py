"""Компоновка приложения и управление последним расчётом."""

import streamlit as st

from thermo1d.solver import SteadyStateSolver
from thermo1d.ui.inputs import TEMPERATURE_LABELS, render_inputs
from thermo1d.ui.results import render_results


def run() -> None:
    """Отобразить приложение Streamlit."""
    st.set_page_config(page_title="Thermo1D", layout="wide")
    st.title("Thermo1D")
    st.caption("One-dimensional heat conduction")

    with st.sidebar:
        unit = st.selectbox(
            "Шкала ввода и результатов", tuple(TEMPERATURE_LABELS),
            format_func=TEMPERATURE_LABELS.__getitem__, key="temperature_unit",
        )
        input_error = None
        try:
            problem = render_inputs(unit)
        except (ValueError, TypeError, NotImplementedError) as error:
            problem, input_error = None, str(error)
        calculate = st.button("Рассчитать", key="calculate", type="primary")

    failed = st.session_state.get("failed_calculation")
    if failed is not None and failed[0] != problem:
        st.session_state.pop("failed_calculation")
        failed = None

    if calculate and problem is not None:
        try:
            solution = SteadyStateSolver().solve(problem)
            resistance = problem.wall.thermal_resistance
        except (ValueError, TypeError, NotImplementedError) as error:
            failed = (problem, str(error))
            st.session_state["failed_calculation"] = failed
        else:
            st.session_state["last_calculation"] = (problem, solution, resistance)
            st.session_state.pop("failed_calculation", None)
            failed = None

    last = st.session_state.get("last_calculation")
    if input_error:
        st.error(f"Проверьте исходные данные. {input_error}")
    elif failed is not None:
        st.error(f"Не удалось выполнить расчёт. {failed[1]}")
    if last is None:
        if not input_error and failed is None:
            st.info("Задайте параметры стенки и нажмите «Рассчитать».")
    elif problem != last[0] or failed is not None:
        st.info("Результаты предыдущего расчёта скрыты. Нажмите «Рассчитать».")
    else:
        _, solution, resistance = last
        render_results(solution, resistance, unit)
