"""Демонстрационный расчёт для однородной стенки."""

from thermo1d.solver import solve_steady_wall
from thermo1d.units import celsius_to_kelvin, kelvin_to_celsius


def main() -> None:
    _, temperature = solve_steady_wall(
        length=0.2,
        conductivity=1.5,
        t_left=celsius_to_kelvin(100),
        heat_flux=300,
    )
    right_celsius = kelvin_to_celsius(temperature[-1])
    print(f"Температура правой поверхности: {temperature[-1]:.2f} K ({right_celsius:.1f} °C)")


if __name__ == "__main__":
    main()
