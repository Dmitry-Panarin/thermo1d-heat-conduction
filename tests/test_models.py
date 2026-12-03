from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from thermo1d.models import Layer, Material, Wall


@pytest.fixture
def reference_layers() -> tuple[Layer, ...]:
    return (
        Layer(Material("Concrete", 1.5), 0.2),
        Layer(Material("Steel", 50), 0.01),
        Layer(Material("Insulation", 0.04), 0.05),
    )


def test_material_stores_name_and_conductivity() -> None:
    material = Material("Concrete", 1.5)

    assert material.name == "Concrete"
    assert material.conductivity == 1.5


def test_layer_stores_material_and_thickness() -> None:
    material = Material("Concrete", 1.5)
    layer = Layer(material, 0.2)

    assert layer.material is material
    assert layer.thickness == 0.2


@pytest.mark.parametrize(
    ("thickness", "conductivity", "expected"),
    [
        (0.2, 1.5, 0.1333333333),
        (0.4, 1.5, 0.2666666667),
        (0.2, 3.0, 0.0666666667),
    ],
)
def test_layer_thermal_resistance(
    thickness: float, conductivity: float, expected: float,
) -> None:
    layer = Layer(Material("Test material", conductivity), thickness)

    assert layer.thermal_resistance == pytest.approx(expected, rel=1e-9, abs=1e-9)


def test_single_layer_wall_matches_layer_properties(
    reference_layers: tuple[Layer, ...],
) -> None:
    concrete = reference_layers[0]
    wall = Wall((concrete,))

    assert wall.total_thickness == pytest.approx(0.2, rel=1e-9, abs=1e-9)
    assert wall.thermal_resistance == pytest.approx(
        concrete.thermal_resistance, rel=1e-9, abs=1e-9,
    )


def test_three_layer_wall_sums_thickness_and_resistance(
    reference_layers: tuple[Layer, ...],
) -> None:
    wall = Wall(reference_layers)

    assert wall.total_thickness == pytest.approx(0.26, rel=1e-9, abs=1e-9)
    assert wall.thermal_resistance == pytest.approx(1.3835333333, rel=1e-9, abs=1e-9)


def test_wall_preserves_layer_order(reference_layers: tuple[Layer, ...]) -> None:
    layers = reference_layers[::-1]

    assert Wall(layers).layers == layers


@pytest.mark.parametrize("name", ["", " \t", None])
def test_material_requires_a_nonblank_name(name: object) -> None:
    with pytest.raises(ValueError, match="name"):
        Material(name, 1.5)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), "1.5", True])
def test_conductivity_and_thickness_must_be_positive_and_finite(value: object) -> None:
    with pytest.raises(ValueError, match="conductivity"):
        Material("Concrete", value)
    with pytest.raises(ValueError, match="thickness"):
        Layer(Material("Concrete", 1.5), value)


def test_layer_requires_a_material() -> None:
    with pytest.raises(TypeError, match="material"):
        Layer("Concrete", 0.2)


def test_wall_requires_a_nonempty_tuple_of_layers() -> None:
    material = Material("Concrete", 1.5)
    with pytest.raises(ValueError, match="layers"):
        Wall(())
    with pytest.raises(TypeError, match="layers"):
        Wall((material,))
    with pytest.raises(TypeError, match="layers"):
        Wall([Layer(material, 0.2)])


def test_models_are_immutable() -> None:
    material = Material("Concrete", 1.5)
    layer = Layer(material, 0.2)
    wall = Wall((layer,))

    for model, attribute in (
        (material, "conductivity"), (layer, "thickness"), (wall, "layers"),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(model, attribute, None)


@pytest.mark.parametrize("value", [10**400, Fraction(1, 10**400)])
def test_models_reject_positive_parameters_outside_float_range(value):
    with pytest.raises(ValueError, match="conductivity.*float"):
        Material("Test material", value)
    with pytest.raises(ValueError, match="thickness.*float"):
        Layer(Material("Test material", 1), value)


@pytest.mark.parametrize(("thickness", "conductivity"), [(1e308, 1e-308), (1e-308, 1e308)])
def test_layer_rejects_unrepresentable_resistance(thickness, conductivity):
    layer = Layer(Material("Test material", conductivity), thickness)

    with pytest.raises(ValueError, match="сопротивление слоя"):
        _ = layer.thermal_resistance


@pytest.mark.parametrize(
    ("property_name", "thickness", "conductivity", "message"),
    [
        ("total_thickness", 1e308, 1e308, "суммарная толщина"),
        ("thermal_resistance", 1.0, 1e-308, "сопротивление стенки"),
    ],
)
def test_wall_rejects_overflow_in_layer_sum(property_name, thickness, conductivity, message):
    layer = Layer(Material("Test material", conductivity), thickness)
    wall = Wall((layer, layer))

    with pytest.raises(ValueError, match=message):
        getattr(wall, property_name)
