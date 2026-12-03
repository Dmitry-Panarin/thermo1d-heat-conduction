import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from thermo1d.solutions import SteadyStateSolution
from thermo1d.visualization import plot_temperature


@pytest.fixture(autouse=True)
def agg_backend():
    plt.switch_backend("Agg")


@pytest.fixture
def solution():
    return SteadyStateSolution(0.2, 1.5, 373.15, 300)


@pytest.fixture
def draw_plot():
    figures = []

    def draw(solution, **kwargs):
        figure, axes = plot_temperature(solution, **kwargs)
        figures.append(figure)
        return figure, axes

    yield draw

    for figure in figures:
        plt.close(figure)
        figure.clear()


def test_plot_returns_figure_and_axes_with_labels_and_grid(solution, draw_plot):
    figure, axes = draw_plot(solution)

    assert isinstance(figure, Figure)
    assert isinstance(axes, Axes)
    assert axes.figure is figure
    assert axes.get_xlabel() == "Координата x, м"
    assert axes.get_ylabel() == "Температура, K"
    assert axes.get_title() == "Температурный профиль стенки"
    assert any(line.get_visible() for line in axes.get_xgridlines())
    assert any(line.get_visible() for line in axes.get_ygridlines())
    assert len(axes.lines[0].get_xdata()) == 100

    FigureCanvasAgg(figure).draw()


@pytest.mark.parametrize(
    ("unit", "expected", "axis_label"),
    [("K", [373.15, 353.15, 333.15], "Температура, K"),
     ("C", [100, 80, 60], "Температура, °C")],
)
def test_plot_draws_sample_in_requested_scale(solution, draw_plot, unit, expected, axis_label):
    _, axes = draw_plot(solution, n_points=3, temperature_unit=unit)
    x, temperature = solution.sample(3)
    line, = axes.lines

    np.testing.assert_array_equal(line.get_xdata(), x)
    np.testing.assert_allclose(line.get_ydata(), expected)
    if unit == "K":
        np.testing.assert_array_equal(line.get_ydata(), temperature)
    assert axes.get_ylabel() == axis_label


@pytest.mark.parametrize(
    ("heat_flux", "expected"),
    [(300, [373.15, 353.15, 333.15]), (0, [373.15] * 3), (-300, [373.15, 393.15, 413.15])],
)
def test_plot_supports_both_flux_directions_and_zero(draw_plot, heat_flux, expected):
    solution = SteadyStateSolution(0.2, 1.5, 373.15, heat_flux)

    _, axes = draw_plot(solution, n_points=3)

    np.testing.assert_allclose(axes.lines[0].get_ydata(), expected)


@pytest.mark.parametrize(
    ("invalid", "error", "message"),
    [
        ({"solution": object()}, TypeError, "solution"),
        ({"temperature_unit": "F"}, ValueError, "temperature_unit"),
        ({"temperature_unit": None}, ValueError, "temperature_unit"),
        ({"n_points": 1}, ValueError, "n_points"),
        ({"n_points": 2.0}, TypeError, "n_points"),
        ({"n_points": True}, TypeError, "n_points"),
    ],
)
def test_validation_errors_occur_before_figure_creation(
    solution, monkeypatch, invalid, error, message,
):
    def unexpected_figure(*args, **kwargs):
        pytest.fail("Figure was created before validation completed")

    monkeypatch.setattr("thermo1d.visualization.temperature.Figure", unexpected_figure)
    before = plt.get_fignums()
    arguments = {"solution": solution, **invalid}

    with pytest.raises(error, match=message):
        plot_temperature(**arguments)

    assert plt.get_fignums() == before


def test_plot_does_not_call_show_or_change_solution(solution, draw_plot, monkeypatch):
    def unexpected_show(*args, **kwargs):
        pytest.fail("plot_temperature called show()")

    monkeypatch.setattr(plt, "show", unexpected_show)
    monkeypatch.setattr(Figure, "show", unexpected_show)
    before = solution.sample(5)
    before_figures = plt.get_fignums()

    draw_plot(solution, n_points=5, temperature_unit="C")

    assert solution == SteadyStateSolution(0.2, 1.5, 373.15, 300)
    for original, current in zip(before, solution.sample(5), strict=True):
        np.testing.assert_array_equal(original, current)
    assert plt.get_fignums() == before_figures


def test_plots_are_independent(solution, draw_plot):
    first, first_axes = draw_plot(solution, n_points=3)
    second, second_axes = draw_plot(solution, n_points=7, temperature_unit="C")

    assert first is not second
    assert first_axes is not second_axes
    first_axes.set_title("Другой заголовок")
    assert second_axes.get_title() == "Температурный профиль стенки"
    assert len(first_axes.lines[0].get_ydata()) == 3
    assert len(second_axes.lines[0].get_ydata()) == 7
