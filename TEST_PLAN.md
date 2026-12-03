# Thermo1D — Test Plan

## 1. Testing objectives

Тестирование должно обеспечивать:

- корректность моделей физических объектов;
- корректность математических вычислений;
- выполнение граничных условий;
- соблюдение физических закономерностей;
- обработку некорректных входных данных;
- независимость аналитического решения от пространственной дискретизации;
- отсутствие нежелательных побочных эффектов.

Использовать pytest.

Для сравнения вещественных чисел использовать pytest.approx и numpy.testing.assert_allclose.

Ожидаемые результаты контрольных задач должны определяться независимо от реализации тестируемого решателя.

## 2. Material tests

Файл: tests/test_models.py

| ID | Test | Expected result |
|---|---|---|
| M01 | Создание материала с conductivity=1.5 | Успешное создание |
| M02 | conductivity=0 | ValueError |
| M03 | conductivity=-1 | ValueError |
| M04 | conductivity=NaN | ValueError |
| M05 | conductivity=Infinity | ValueError |
| M06 | Пустое название материала | ValueError |
| M07 | Попытка изменить conductivity после создания | FrozenInstanceError |

## 3. Layer tests

| ID | Test | Expected result |
|---|---|---|
| L01 | Толщина 0.2 м | Успешное создание |
| L02 | Толщина 0 | ValueError |
| L03 | Отрицательная толщина | ValueError |
| L04 | Толщина NaN | ValueError |
| L05 | Бесконечная толщина | ValueError |
| L06 | Некорректный объект material | TypeError |
| L07 | L=0.2, λ=1.5 | R≈0.1333333333 |
| L08 | L=0.4, λ=1.5 | R≈0.2666666667 |
| L09 | L=0.2, λ=3.0 | R≈0.0666666667 |

Физические закономерности:

- При увеличении толщины сопротивление увеличивается.
- При увеличении теплопроводности сопротивление уменьшается.

## 4. Wall tests

| ID | Test | Expected result |
|---|---|---|
| W01 | Один слой толщиной 0.2 | total_thickness=0.2 |
| W02 | Слои толщиной 0.2, 0.01, 0.05 | total_thickness≈0.26 |
| W03 | Пустой tuple слоёв | ValueError |
| W04 | Некорректный тип элемента layers | TypeError |
| W05 | Сохранение порядка слоёв | Порядок не изменяется |
| W06 | Суммарное сопротивление | Сумма сопротивлений слоёв |
| W07 | Один слой | R_wall=R_layer |
| W08 | Попытка изменить layers | FrozenInstanceError |

Контрольная многослойная конструкция для тестирования геометрической модели:

- Concrete: L=0.2, λ=1.5
- Steel: L=0.01, λ=50
- Insulation: L=0.05, λ=0.04

Ожидаемые результаты:

- Total thickness = 0.26 m
- Total thermal resistance ≈ 1.3835333333 m²·K/W

На данном этапе это тест модели стенки, а не многослойного температурного решателя.

## 5. Boundary condition tests

Файл: tests/test_boundary_conditions.py

### Dirichlet

| ID | Input | Expected result |
|---|---|---|
| BC01 | temperature=100 | Accepted |
| BC02 | temperature=0 | Accepted |
| BC03 | temperature=-20 | Accepted |
| BC04 | temperature=NaN | ValueError |
| BC05 | temperature=Infinity | ValueError |

### Neumann

| ID | Input | Expected result |
|---|---|---|
| BC06 | heat_flux=300 | Accepted |
| BC07 | heat_flux=0 | Accepted |
| BC08 | heat_flux=-300 | Accepted |
| BC09 | heat_flux=NaN | ValueError |
| BC10 | heat_flux=Infinity | ValueError |

### Robin

| ID | Input | Expected result |
|---|---|---|
| BC11 | T_ambient=20, α=10 | Accepted |
| BC12 | α=0 | ValueError |
| BC13 | α=-10 | ValueError |
| BC14 | α=NaN | ValueError |
| BC15 | α=Infinity | ValueError |
| BC16 | T_ambient=NaN | ValueError |
| BC17 | T_ambient=Infinity | ValueError |

## 6. Problem definition tests

Файл: tests/test_problems.py

| ID | Test | Expected result |
|---|---|---|
| P01 | Wall + Dirichlet + Neumann | Valid problem |
| P02 | Wall + Dirichlet + Dirichlet | Valid problem |
| P03 | Wall + Dirichlet + Robin | Valid problem |
| P04 | Missing required argument | TypeError |
| P05 | Invalid wall type | TypeError |
| P06 | Invalid boundary condition type | TypeError |

Корректно сформированная физическая задача может иметь комбинацию условий, ещё не поддерживаемую решателем v0.1.

Проверка поддерживаемости относится к ответственности решателя.

## 7. Solver benchmark tests

Файл: tests/test_solver.py

### S01 — Dirichlet–Neumann reference problem

Input:

- L = 0.2 m
- λ = 1.5 W/(m·K)
- T_left = 100 °C
- q = 300 W/m²

Expected:

- T(0) = 100 °C
- T(0.05) = 90 °C
- T(0.1) = 80 °C
- T(0.15) = 70 °C
- T(0.2) = 60 °C
- Gradient = −200 K/m
- Temperature drop = 40 K
- Heat flux = 300 W/m²

### S02 — Dirichlet–Dirichlet reference problem

Input:

- L = 0.2 m
- λ = 1.5 W/(m·K)
- T_left = 100 °C
- T_right = 20 °C

Expected:

- q = 600 W/m²
- Gradient = −400 K/m
- T(0.1) = 60 °C
- T(0.2) = 20 °C

### S03 — Dirichlet–Robin reference problem

Input:

- L = 0.2 m
- λ = 1.5 W/(m·K)
- T_left = 100 °C
- T_ambient = 20 °C
- α = 10 W/(m²·K)

Expected:

- q ≈ 342.857142857 W/m²
- T_right ≈ 54.285714286 °C
- T_mid ≈ 77.142857143 °C
- Gradient ≈ −228.571428571 K/m

Проверить одновременно закон Фурье и закон теплоотдачи Ньютона.

### S04 — Zero heat flux

Input:

- L=0.2
- λ=1.5
- T_left=100
- q=0

Expected:

- T(x)=100 для всех x
- Gradient=0
- Temperature drop=0

### S05 — Reverse heat flux

Input:

- L=0.2
- λ=1.5
- T_left=100
- q=-300

Expected:

- T_right=140
- T_mid=120
- Gradient=200
- Temperature drop=-40

### S06 — Equal boundary temperatures

Input:

- T_left=50
- T_right=50

Expected:

- q=0
- T(x)=50 для всех x

### S07 — Reverse temperature difference

Input:

- L=0.2
- λ=1.5
- T_left=20
- T_right=100

Expected:

- q=-600
- Gradient=400
- T_mid=60

### S08 — Equal surface and ambient temperatures

Input:

- T_left=20
- T_ambient=20
- α=10

Expected:

- q=0
- T(x)=20

### S09 — Reverse convection

Input:

- L=0.2
- λ=1.5
- T_left=20
- T_ambient=100
- α=10

Expected:

- q≈-342.857142857
- T_right≈65.714285714

### S10 — Unsupported multilayer model

Передать стенку из двух слоёв решателю v0.1.

Expected: NotImplementedError.

### S11 — Unsupported boundary combinations

Проверить все комбинации, не поддерживаемые v0.1:

- Neumann–Dirichlet
- Neumann–Neumann
- Neumann–Robin
- Robin–Dirichlet
- Robin–Neumann
- Robin–Robin

Expected: NotImplementedError.

Не возвращать фиктивные или частичные решения.

## 8. Physical invariant tests

### PH01 — Left boundary condition

T(0) = T_left.

### PH02 — Fourier's law

Проверить согласованность градиента температуры и плотности теплового потока:

q = −λ · gradient.

### PH03 — Linearity

Для произвольных точек a и b внутри стенки:

T((a+b)/2) = (T(a)+T(b))/2.

### PH04 — Monotonic decrease

При q>0 температурный профиль строго убывает.

### PH05 — Monotonic increase

При q<0 температурный профиль строго возрастает.

### PH06 — Constant temperature

При q=0 температура не зависит от координаты.

### PH07 — Thermal resistance

T_left − T_right = q · R.

### PH08 — Robin energy balance

Для DR-задачи проверить:

λ · (T_left−T_right)/L = α · (T_right−T_ambient).

### PH09 — Maximum principle

Для DD-задачи без внутренних источников температура внутри стенки находится между температурами поверхностей.

Для DR-задачи температура находится между температурой левой поверхности и температурой окружающей среды.

### PH10 — Scaling of thickness

Для DN-задачи при фиксированных q и λ удвоение толщины должно удваивать перепад температуры.

### PH11 — Scaling of conductivity

Для DN-задачи при фиксированных q и L удвоение λ должно уменьшать перепад температуры в два раза.

### PH12 — Equivalent boundary conditions

Проверить, что три физически эквивалентные постановки задачи возвращают одинаковое решение.

Общие параметры:

- L=0.2
- λ=1.5
- T_left=100

DD: T_right=60.

DN: q=300.

DR: α=10, T_ambient=30.

Все три решения должны возвращать:

- q=300
- T_right=60
- T_mid=80

Температурные профили должны совпадать.

## 9. Analytical solution tests

Файл: tests/test_solutions.py

Использовать контрольное решение:

T(x)=100−200x, x∈[0, 0.2].

| ID | Test | Expected result |
|---|---|---|
| A01 | temperature_at(0) | 100 |
| A02 | temperature_at(0.1) | 80 |
| A03 | temperature_at(0.2) | 60 |
| A04 | temperature_at(0.137) | 72.6 |
| A05 | temperature_at(-0.01) | ValueError |
| A06 | temperature_at(0.21) | ValueError |
| A07 | temperature_at(NaN) | ValueError |
| A08 | temperature_at(Infinity) | ValueError |
| A09 | temperature_at(np.array([0, 0.1, 0.2])) | [100, 80, 60] |
| A10 | Массив с координатой вне стенки | ValueError |

## 10. Sampling tests

| ID | Test | Expected result |
|---|---|---|
| SP01 | sample(2) | Два координатных узла |
| SP02 | sample(100) | 100 координатных узлов |
| SP03 | sample(1000) | 1000 координатных узлов |
| SP04 | sample(1) | ValueError |
| SP05 | sample(0) | ValueError |
| SP06 | sample(-10) | ValueError |
| SP07 | sample(10.5) | TypeError |
| SP08 | sample(True) | TypeError |
| SP09 | Начальная координата | x[0]=0 |
| SP10 | Конечная координата | x[-1]=L |
| SP11 | Равномерность координат | np.diff(x) = const |
| SP12 | Размер массивов | len(x)=len(T) |
| SP13 | Тип результата | Два массива NumPy |

### SP14 — Grid independence

Сравнить решения при:

- n_points=3;
- n_points=101;
- n_points=1001.

Температуры в общих точках должны совпадать:

- T(0)=100
- T(0.1)=80
- T(0.2)=60

Плотность теплового потока не должна зависеть от количества точек.

Вычисление temperature_at(0.137) не должно зависеть от предыдущих вызовов sample().

## 11. Visualization tests

Файл: tests/test_visualization.py

Использовать неинтерактивный backend Matplotlib Agg.

| ID | Test | Expected result |
|---|---|---|
| V01 | Построение графика | Возвращает Figure и Axes |
| V02 | Данные графика | Совпадают с solution.sample() |
| V03 | Подпись оси x | Содержит название координаты и единицы |
| V04 | Подпись оси y | Содержит название температуры и единицы |
| V05 | Отсутствие побочных эффектов | plt.show() не вызывается |

После тестов закрывать созданные Figure.

Не тестировать внешний вид графика через точное сравнение пикселей.

## 12. Integration tests

Файл: tests/test_integration.py

### I01 — Full analytical workflow

1. Создать Material.
2. Создать Layer.
3. Создать Wall.
4. Создать граничные условия.
5. Создать SteadyStateProblem.
6. Вызвать SteadyStateSolver.solve().
7. Получить SteadyStateSolution.
8. Проверить температуру правой поверхности.
9. Получить массив температур через sample().
10. Построить график.

Проверить весь процесс для DD, DN и DR.

### I02 — Solver reusability

Использовать один экземпляр SteadyStateSolver для нескольких различных задач.

Проверить отсутствие зависимости результата от предыдущих расчётов.

### I03 — Input immutability

Проверить, что решатель не изменяет Material, Layer, Wall, SteadyStateProblem и граничные условия.

### I04 — Repeatability

Повторные вычисления одной задачи должны давать одинаковые численные результаты.

### I05 — Shared wall, different boundary conditions

Использовать один объект Wall для нескольких разных физических задач.

Убедиться, что решения независимы друг от друга.

## 13. Test implementation guidelines

- Использовать pytest.mark.parametrize для однотипных проверок.
- Использовать fixtures для общих физических моделей.
- Каждый тест должен иметь понятное имя.
- Проверять одну логически связанную ответственность за тест.
- Не вычислять ожидаемые результаты вызовом тестируемого решателя.
- Не заменять физические вычисления mock-объектами.
- Проверять ожидаемые исключения через pytest.raises.
- Для эталонных расчётов использовать относительную погрешность 1e-9 и абсолютную погрешность 1e-9 там, где это применимо.
- Для проверок, основанных на численном дифференцировании, выбирать допуск с учётом ошибки аппроксимации.
- Не использовать случайные тестовые данные без фиксированного seed.

## 14. Definition of Done

Итерация считается завершённой, если:

1. Реализованы только согласованные требования.
2. Все относящиеся к итерации тесты написаны.
3. Все существующие тесты успешно проходят.
4. Физические эталонные задачи дают ожидаемые результаты.
5. Отсутствуют необъяснённые ошибки и предупреждения.
6. Обновлена соответствующая документация.
7. Представлен фактический отчёт о запуске тестов.

Команда запуска тестов:

```bash
python -m pytest -v
```

Не утверждать, что тесты пройдены, если они не были фактически запущены.