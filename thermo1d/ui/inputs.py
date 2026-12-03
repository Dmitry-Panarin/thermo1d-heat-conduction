"""Ввод параметров и формирование однослойной задачи в СИ."""

import streamlit as st

from thermo1d.boundary_conditions import BoundaryCondition, Dirichlet, Neumann, Robin
from thermo1d.models import Layer, Material, Wall
from thermo1d.problems import SteadyStateProblem
from thermo1d.units import celsius_to_kelvin, kelvin_to_celsius


BOUNDARY_LABELS = {
    "Dirichlet": "Dirichlet — граничное условие I рода",
    "Neumann": "Neumann — граничное условие II рода",
    "Robin": "Robin — граничное условие III рода",
}
TEMPERATURE_LABELS = {"C": "°C", "K": "K"}


def _store_temperature(widget_key: str, kelvin_key: str, unit: str) -> None:
    value = st.session_state[widget_key]
    if value is not None:
        try:
            if unit == "C":
                value = celsius_to_kelvin(value)
            else:
                kelvin_to_celsius(value)  # Проверить абсолютную температуру.
        except (ValueError, TypeError):
            value = None
    st.session_state[kelvin_key] = value


def _temperature_input(label: str, key: str, default_celsius: float, unit: str) -> float | None:
    kelvin_key = f"{key}_kelvin"
    if kelvin_key not in st.session_state:
        st.session_state[kelvin_key] = celsius_to_kelvin(default_celsius)

    # Ключ зависит от шкалы. При его смене поле получает значение из СИ,
    # а смена подписи или скрытие поля не меняют физическую температуру.
    widget_key = f"{key}_{unit}"
    if widget_key not in st.session_state:
        kelvin = st.session_state[kelvin_key]
        st.session_state[widget_key] = (
            kelvin_to_celsius(kelvin) if kelvin is not None and unit == "C" else kelvin
        )
    st.number_input(
        f"{label}, {TEMPERATURE_LABELS[unit]}",
        min_value=kelvin_to_celsius(0.0) if unit == "C" else 0.0,
        value=None,
        step=1.0,
        format="%.3f",
        key=widget_key,
        on_change=_store_temperature,
        args=(widget_key, kelvin_key, unit),
    )
    return st.session_state[kelvin_key]


def _boundary_number_input(label: str, key: str, default: float) -> float | None:
    # Streamlit удаляет ключ виджета, когда поле скрыто. Состояние поля
    # хранится отдельно, как и для температурных полей.
    saved_key = f"saved_{key}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.get(saved_key, default)
    value = st.number_input(label, value=None, key=key)
    st.session_state[saved_key] = value
    return value


def render_inputs(unit: str) -> SteadyStateProblem:
    """Отобразить поля и собрать задачу из текущих активных параметров."""
    st.subheader("Материал и геометрия")
    name = st.text_input("Название материала", value="Concrete", key="material_name")
    conductivity = st.number_input("Теплопроводность, Вт/(м·К)", value=1.5, key="conductivity")
    thickness = st.number_input("Толщина стенки, м", value=0.2, key="thickness")

    st.subheader("Левая поверхность")
    st.caption(BOUNDARY_LABELS["Dirichlet"])
    t_left = _temperature_input("Температура левой поверхности", "left_temperature", 100.0, unit)

    st.subheader("Правая поверхность")
    right_kind = st.selectbox(
        "Граничное условие справа",
        tuple(BOUNDARY_LABELS),
        index=1,
        format_func=BOUNDARY_LABELS.__getitem__,
        key="right_boundary",
    )
    right: BoundaryCondition
    if right_kind == "Dirichlet":
        t_right = _temperature_input(
            "Температура правой поверхности", "right_temperature", 20.0, unit,
        )
        if t_right is None:
            raise ValueError("Введите допустимую температуру правой поверхности.")
        right = Dirichlet(t_right)
    elif right_kind == "Neumann":
        heat_flux = _boundary_number_input(
            "Плотность теплового потока, Вт/м²", "heat_flux", 300.0,
        )
        st.caption("Положительный поток направлен вдоль оси x слева направо.")
        if heat_flux is None:
            raise ValueError("Введите плотность теплового потока.")
        right = Neumann(heat_flux)
    else:
        ambient = _temperature_input("Температура окружающей среды", "ambient_temperature", 20.0, unit)
        coefficient = _boundary_number_input(
            "Коэффициент теплоотдачи, Вт/(м²·К)", "heat_transfer_coefficient", 10.0,
        )
        if ambient is None:
            raise ValueError("Введите допустимую температуру окружающей среды.")
        if coefficient is None:
            raise ValueError("Введите коэффициент теплоотдачи.")
        right = Robin(ambient, coefficient)

    if t_left is None:
        raise ValueError("Введите допустимую температуру левой поверхности.")
    material = Material(name, conductivity)
    wall = Wall((Layer(material, thickness),))
    return SteadyStateProblem(wall, Dirichlet(t_left), right)
