from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from thermo1d.boundary_conditions import BoundaryCondition, Dirichlet, Neumann, Robin


@pytest.mark.parametrize(
    "temperature", [373.15, 273.15, 253.15, 0.0], ids=["BC01", "BC02", "BC03", "BC18"],
)
def test_dirichlet_accepts_finite_temperatures(temperature: float) -> None:
    assert Dirichlet(temperature).temperature == temperature


@pytest.mark.parametrize("heat_flux", [300, 0, -300], ids=["BC06", "BC07", "BC08-BC19"])
def test_neumann_accepts_flux_in_both_directions_and_zero(heat_flux: float) -> None:
    assert Neumann(heat_flux).heat_flux == heat_flux


@pytest.mark.parametrize(
    ("ambient_temperature", "coefficient"),
    [(293.15, 10), (253.15, 10), (293.15, 0.001), (273.15, 10), (0.0, 10)],
    ids=["BC11", "BC20", "BC28", "ambient-at-zero-celsius", "absolute-zero"],
)
def test_robin_accepts_valid_parameters(
    ambient_temperature: float, coefficient: float,
) -> None:
    condition = Robin(ambient_temperature, coefficient)

    assert condition.ambient_temperature == ambient_temperature
    assert condition.heat_transfer_coefficient == coefficient


@pytest.mark.parametrize(
    ("condition_type", "parameters", "field", "value"),
    [
        pytest.param(Dirichlet, {}, "temperature", float("nan"), id="BC04"),
        pytest.param(Dirichlet, {}, "temperature", float("inf"), id="BC05"),
        pytest.param(Dirichlet, {}, "temperature", -0.001, id="negative-kelvin"),
        pytest.param(Neumann, {}, "heat_flux", float("nan"), id="BC09"),
        pytest.param(Neumann, {}, "heat_flux", float("inf"), id="BC10"),
        pytest.param(
            Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient", 0, id="BC12",
        ),
        pytest.param(
            Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient", -10, id="BC13",
        ),
        pytest.param(
            Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient",
            float("nan"), id="BC14",
        ),
        pytest.param(
            Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient",
            float("inf"), id="BC15",
        ),
        pytest.param(
            Robin, {"heat_transfer_coefficient": 10}, "ambient_temperature",
            float("nan"), id="BC16",
        ),
        pytest.param(
            Robin, {"heat_transfer_coefficient": 10}, "ambient_temperature",
            float("inf"), id="BC17",
        ),
        pytest.param(
            Robin, {"heat_transfer_coefficient": 10}, "ambient_temperature",
            -0.001, id="negative-ambient-kelvin",
        ),
    ],
)
def test_boundary_conditions_reject_invalid_numbers(
    condition_type: type[BoundaryCondition], parameters: dict[str, float],
    field: str, value: float,
) -> None:
    with pytest.raises(ValueError, match=field):
        condition_type(**parameters, **{field: value})


@pytest.mark.parametrize(
    ("condition_type", "parameters", "field"),
    [
        (Dirichlet, {}, "temperature"),
        (Neumann, {}, "heat_flux"),
        (Robin, {"heat_transfer_coefficient": 10}, "ambient_temperature"),
        (Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient"),
    ],
)
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("100", TypeError), (None, TypeError), (1j, TypeError),
        (True, TypeError), (False, TypeError), (float("-inf"), ValueError),
    ],
)
def test_boundary_fields_reject_wrong_types_and_negative_infinity(
    condition_type: type[BoundaryCondition], parameters: dict[str, float],
    field: str, value: object, error: type[Exception],
) -> None:
    with pytest.raises(error, match=field):
        condition_type(**parameters, **{field: value})


@pytest.mark.parametrize(
    ("condition", "field"),
    [
        (Dirichlet(373.15), "temperature"),
        (Neumann(300), "heat_flux"),
        (Robin(293.15, 10), "ambient_temperature"),
        (Robin(293.15, 10), "heat_transfer_coefficient"),
    ],
)
def test_boundary_conditions_are_immutable(
    condition: BoundaryCondition, field: str,
) -> None:
    with pytest.raises(FrozenInstanceError):
        setattr(condition, field, 1.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(Dirichlet(373.15), True), (Neumann(300), True), (Robin(293.15, 10), True), (100, False)],
)
def test_boundary_condition_union_membership(value: object, expected: bool) -> None:
    assert isinstance(value, BoundaryCondition) is expected


@pytest.mark.parametrize("value", [10**400, Fraction(1, 10**400)])
@pytest.mark.parametrize(
    ("condition_type", "parameters", "field"),
    [
        (Dirichlet, {}, "temperature"),
        (Neumann, {}, "heat_flux"),
        (Robin, {"heat_transfer_coefficient": 10}, "ambient_temperature"),
        (Robin, {"ambient_temperature": 293.15}, "heat_transfer_coefficient"),
    ],
)
def test_boundary_conditions_reject_inputs_outside_float_range(
    condition_type, parameters, field, value,
):
    with pytest.raises(ValueError, match=rf"{field}.*float"):
        condition_type(**parameters, **{field: value})
