"""Демонстрационный расчёт для однородной стенки."""

from thermo1d.solver import solve_steady_wall


def main() -> None:
    _, temperature = solve_steady_wall(
        length=0.2,
        conductivity=1.5,
        t_left=100,
        heat_flux=300,
    )
    print(f"Температура правой поверхности: {temperature[-1]:.1f} °C")


if __name__ == "__main__":
    main()
