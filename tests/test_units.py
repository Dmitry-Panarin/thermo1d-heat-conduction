import numpy as np
import pytest

from thermo1d.units import celsius_to_kelvin, kelvin_to_celsius


@pytest.mark.parametrize(
    ("celsius", "kelvin"),
    [(-273.15, 0.0), (-20, 253.15), (0, 273.15), (100, 373.15)],
)
def test_convert_scalar_temperature_in_both_directions(celsius, kelvin):
    result_kelvin = celsius_to_kelvin(celsius)
    result_celsius = kelvin_to_celsius(kelvin)

    assert isinstance(result_kelvin, float)
    assert isinstance(result_celsius, float)
    assert result_kelvin == pytest.approx(kelvin, rel=0, abs=1e-12)
    assert result_celsius == pytest.approx(celsius, rel=0, abs=1e-12)


@pytest.mark.parametrize(
    ("convert", "invalid"), [(celsius_to_kelvin, -273.151), (kelvin_to_celsius, -0.001)],
)
def test_reject_below_absolute_zero(convert, invalid):
    for value in (invalid, np.array([0.0, invalid])):
        with pytest.raises(ValueError, match="ниже абсолютного нуля"):
            convert(value)


@pytest.mark.parametrize("convert", [celsius_to_kelvin, kelvin_to_celsius])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_reject_nonfinite_temperatures(convert, invalid):
    for value in (invalid, np.array([0.0, invalid])):
        with pytest.raises(ValueError, match="конечные"):
            convert(value)


@pytest.mark.parametrize("convert", [celsius_to_kelvin, kelvin_to_celsius])
@pytest.mark.parametrize(
    "invalid",
    [True, "100", None, 1j, [0, 100], np.array([True]), np.array([1j]), np.array(["1"])],
)
def test_reject_invalid_temperature_types(convert, invalid):
    with pytest.raises(TypeError, match="temperature"):
        convert(invalid)


@pytest.mark.parametrize(
    ("convert", "inverse", "values", "expected"),
    [
        (celsius_to_kelvin, kelvin_to_celsius,
         [[-273.15, -17.3], [0, 100]], [[0, 255.85], [273.15, 373.15]]),
        (kelvin_to_celsius, celsius_to_kelvin,
         [[0, 255.85], [273.15, 373.15]], [[-273.15, -17.3], [0, 100]]),
    ],
)
def test_array_conversion_preserves_shape_input_and_round_trips(convert, inverse, values, expected):
    temperatures = np.array(values)
    temperatures.setflags(write=False)

    converted = convert(temperatures)

    assert isinstance(converted, np.ndarray)
    assert converted.shape == temperatures.shape
    np.testing.assert_allclose(converted, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(temperatures, values)
    np.testing.assert_allclose(inverse(converted), values, rtol=0, atol=1e-12)


def test_zero_dimensional_array_remains_an_array():
    converted = celsius_to_kelvin(np.array(0))

    assert isinstance(converted, np.ndarray)
    assert converted.shape == ()
    assert converted.item() == pytest.approx(273.15)


@pytest.mark.parametrize("convert", [celsius_to_kelvin, kelvin_to_celsius])
def test_conversion_remains_finite_at_float_limit(convert):
    maximum = np.finfo(np.float64).max

    assert np.isfinite(convert(maximum))
    assert np.isfinite(convert(np.array([0.0, maximum]))).all()
    with pytest.raises(ValueError, match="диапазон float"):
        convert(10**400)
