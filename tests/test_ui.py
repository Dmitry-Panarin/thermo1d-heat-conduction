from pathlib import Path

import pytest
import streamlit as st
from matplotlib.figure import Figure
from streamlit.testing.v1 import AppTest

from thermo1d.solver import SteadyStateSolver


@pytest.fixture
def app():
    entrypoint = Path(__file__).resolve().parents[1] / "app.py"
    return AppTest.from_file(entrypoint, default_timeout=15).run()


def _metrics(app):
    return {metric.label: metric.value for metric in app.metric}


def test_initial_layout_has_problem_inputs(app):
    assert not app.exception
    assert app.title[0].value == "Thermo1D"
    assert app.caption[0].value == "One-dimensional heat conduction"
    assert app.sidebar.text_input(key="material_name").value == "Concrete"
    assert app.sidebar.number_input(key="conductivity").value == 1.5
    assert app.sidebar.number_input(key="thickness").value == 0.2
    assert app.sidebar.number_input(key="left_temperature_C").value == 100
    assert app.sidebar.selectbox(key="right_boundary").value == "Neumann"
    assert app.sidebar.button(key="calculate").label == "Рассчитать"
    assert not app.metric


@pytest.mark.parametrize(
    ("boundary", "fields"),
    [
        ("Dirichlet", {"right_temperature_C"}),
        ("Neumann", {"heat_flux"}),
        ("Robin", {"ambient_temperature_C", "heat_transfer_coefficient"}),
    ],
)
def test_only_selected_boundary_fields_are_visible(app, boundary, fields):
    app.selectbox(key="right_boundary").set_value(boundary).run()

    assert not app.exception
    visible = {widget.key for widget in app.sidebar.number_input}
    assert visible == fields | {"left_temperature_C", "conductivity", "thickness"}


@pytest.mark.parametrize(
    ("start", "temporary", "values"),
    [
        ("Neumann", "Robin", {"heat_flux": -145.0}),
        ("Robin", "Dirichlet", {"ambient_temperature_C": 32.5, "heat_transfer_coefficient": 17.0}),
        ("Dirichlet", "Neumann", {"right_temperature_C": 42.5}),
    ],
)
def test_hidden_right_boundary_inputs_retain_user_values(app, start, temporary, values):
    app.selectbox(key="right_boundary").set_value(start).run()
    for key, value in values.items():
        app.number_input(key=key).set_value(value)
    app.run()
    app.selectbox(key="right_boundary").set_value(temporary).run()
    assert not (values.keys() & {widget.key for widget in app.number_input})

    app.selectbox(key="right_boundary").set_value(start).run()

    assert not app.exception
    for key, value in values.items():
        assert app.number_input(key=key).value == pytest.approx(value)


@pytest.mark.parametrize(
    ("boundary", "right_temperature", "heat_flux", "core_temperature"),
    [
        ("Dirichlet", 20, 600, 293.15),
        ("Neumann", 60, 300, None),
        ("Robin", 54.285714286, 342.857142857, 293.15),
    ],
)
def test_reference_calculations_use_kelvin_in_core(
    app, boundary, right_temperature, heat_flux, core_temperature,
):
    app.selectbox(key="right_boundary").set_value(boundary).run()
    app.button(key="calculate").click().run()

    assert not app.exception and not app.error
    metrics = _metrics(app)
    assert metrics["Левая поверхность"] == "100 °C"
    assert float(metrics["Правая поверхность"].split()[0]) == pytest.approx(right_temperature)
    assert float(metrics["Плотность теплового потока"].split()[0]) == pytest.approx(heat_flux)
    assert metrics["Температурный градиент"].endswith(" K/м")
    assert metrics["Температурный перепад"].endswith(" K")
    assert metrics["Термическое сопротивление стенки"].endswith(" м²·К/Вт")
    problem, solution, resistance = app.session_state["last_calculation"]
    assert problem.left_bc.temperature == pytest.approx(373.15)
    if boundary == "Dirichlet":
        assert problem.right_bc.temperature == pytest.approx(core_temperature)
    elif boundary == "Robin":
        assert problem.right_bc.ambient_temperature == pytest.approx(core_temperature)
    assert solution.t_right == pytest.approx(right_temperature + 273.15)
    assert resistance == pytest.approx(0.133333333333)


@pytest.mark.parametrize(
    ("boundary", "field"), [("Dirichlet", "right_temperature"), ("Robin", "ambient_temperature")],
)
def test_unit_switch_preserves_edited_temperatures_without_resolving(app, monkeypatch, boundary, field):
    app.selectbox(key="right_boundary").set_value(boundary).run()
    app.number_input(key="left_temperature_C").set_value(87.5)
    app.number_input(key=f"{field}_C").set_value(-17.25)
    app.button(key="calculate").click().run()
    assert not app.exception and not app.error
    last = app.session_state["last_calculation"]

    def unexpected_solve(*args):
        pytest.fail("A display setting triggered the solver")

    monkeypatch.setattr(SteadyStateSolver, "solve", unexpected_solve)
    app.selectbox(key="temperature_unit").set_value("K").run()

    assert not app.exception
    assert app.number_input(key="left_temperature_K").value == pytest.approx(360.65)
    assert app.number_input(key=f"{field}_K").value == pytest.approx(255.90)
    assert _metrics(app)["Левая поверхность"] == "360.65 K"
    app.selectbox(key="graph_unit").set_value("K")
    app.number_input(key="graph_points").set_value(2000).run()
    assert not app.exception
    assert app.session_state["last_calculation"] == last
    app.selectbox(key="temperature_unit").set_value("C").run()
    assert app.number_input(key="left_temperature_C").value == pytest.approx(87.5)
    assert app.number_input(key=f"{field}_C").value == pytest.approx(-17.25)
    assert _metrics(app)["Левая поверхность"] == "87.5 °C"


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("conductivity", 0.0, "conductivity"),
        ("thickness", -0.1, "thickness"),
        ("heat_flux", 3000.0, "ниже 0 K"),
        ("left_temperature_C", None, "температуру левой поверхности"),
    ],
)
def test_invalid_calculation_hides_previous_success(app, field, value, message):
    app.button(key="calculate").click().run()
    assert app.metric
    app.number_input(key=field).set_value(value).run()
    assert not app.exception and not app.metric
    assert any("предыдущего расчёта" in info.value for info in app.info)
    app.button(key="calculate").click().run()

    assert not app.exception and not app.metric
    assert message in app.error[0].value
    assert app.session_state["last_calculation"][1].t_right == pytest.approx(333.15)


def test_invalid_robin_coefficient_is_reported(app):
    app.selectbox(key="right_boundary").set_value("Robin").run()
    app.number_input(key="heat_transfer_coefficient").set_value(0.0)
    app.button(key="calculate").click().run()

    assert not app.exception and not app.metric
    assert "heat_transfer_coefficient" in app.error[0].value


def test_changed_problem_requires_new_calculation(app):
    app.button(key="calculate").click().run()
    app.number_input(key="heat_flux").set_value(-300.0).run()
    assert not app.metric
    app.button(key="calculate").click().run()

    assert not app.exception and not app.error
    assert _metrics(app)["Правая поверхность"] == "140 °C"
    assert _metrics(app)["Плотность теплового потока"] == "-300 Вт/м²"


def test_graph_preferences_and_error_state_survive_sequential_calculations(app, monkeypatch):
    solve = SteadyStateSolver.solve
    calls = []

    def count_solve(solver, problem):
        calls.append(problem)
        return solve(solver, problem)

    monkeypatch.setattr(SteadyStateSolver, "solve", count_solve)
    app.button(key="calculate").click().run()
    app.selectbox(key="graph_unit").set_value("K")
    app.slider(key="graph_width").set_value(650)
    app.number_input(key="graph_points").set_value(417).run()
    assert len(calls) == 1

    app.text_input(key="material_name").set_value("Brick")
    app.number_input(key="conductivity").set_value(3.0).run()
    assert not app.metric
    app.button(key="calculate").click().run()
    assert calls[-1].wall.layers[0].material.name == "Brick"
    assert _metrics(app)["Правая поверхность"] == "80 °C"
    assert app.selectbox(key="graph_unit").value == "K"
    assert app.number_input(key="graph_points").value == 417
    assert app.slider(key="graph_width").value == 650

    app.number_input(key="thickness").set_value(0.4).run()
    assert not app.metric
    app.button(key="calculate").click().run()
    assert _metrics(app)["Правая поверхность"] == "60 °C"

    app.number_input(key="heat_flux").set_value(4000.0).run()
    app.button(key="calculate").click().run()
    assert not app.metric and "ниже 0 K" in app.error[0].value
    assert app.session_state["graph_preferences"] == ("K", 417)
    app.selectbox(key="temperature_unit").set_value("K").run()
    assert "ниже 0 K" in app.error[0].value and len(calls) == 4

    app.number_input(key="thickness").set_value(-0.4).run()
    assert len(app.error) == 1
    assert app.error[0].value.startswith("Проверьте исходные данные.")
    assert "ниже 0 K" not in app.error[0].value
    app.number_input(key="thickness").set_value(0.4)
    app.number_input(key="heat_flux").set_value(0.0).run()
    assert not app.error and not app.metric
    assert len(calls) == 4
    app.button(key="calculate").click().run()

    assert not app.exception and not app.error
    assert _metrics(app)["Правая поверхность"] == "373.15 K"
    assert _metrics(app)["Плотность теплового потока"] == "0 Вт/м²"
    assert app.selectbox(key="graph_unit").value == "K"
    assert app.number_input(key="graph_points").value == 417
    assert app.slider(key="graph_width").value == 650
    assert len(calls) == 5


def test_download_is_png_bytes_and_figure_is_released(app, monkeypatch):
    captured = {"figures": []}
    save_figure = Figure.savefig
    image = st.image
    download = st.download_button

    def capture_figure(figure, *args, **kwargs):
        captured["figures"].append(figure)
        return save_figure(figure, *args, **kwargs)

    def capture_image(data, **kwargs):
        captured["image"] = data
        captured["width"] = kwargs["width"]
        return image(data, **kwargs)

    def capture_download(label, data, file_name, **kwargs):
        captured["download"] = (data, file_name, kwargs["mime"])
        return download(label, data, file_name, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture_figure)
    monkeypatch.setattr(st, "image", capture_image)
    monkeypatch.setattr(st, "download_button", capture_download)
    app.button(key="calculate").click().run()

    assert not app.exception
    png, filename, mime = captured["download"]
    assert isinstance(png, bytes) and png.startswith(b"\x89PNG\r\n\x1a\n")
    assert (filename, mime) == ("temperature-profile.png", "image/png")
    assert captured["image"] == png
    assert captured["width"] == 900
    figure, = captured["figures"]
    assert not figure.axes

    def unexpected_solve(*args):
        pytest.fail("Resizing the graph triggered the solver")

    monkeypatch.setattr(SteadyStateSolver, "solve", unexpected_solve)
    app.slider(key="graph_width").set_value(550).run()

    assert not app.exception
    assert captured["width"] == 550
    assert captured["download"] == (png, filename, mime)
