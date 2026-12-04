# Métodos numéricos — Simulación y Computación Numérica

Programa con interfaz gráfica donde se escribe **cualquier función f(x)** y se le aplican los métodos vistos en el semestre:

| Pestaña | Qué hace |
|---|---|
| **Taylor** | Polinomio de Taylor Pₙ(x) alrededor de x₀, tabla de derivadas, valor en un punto, error real, cota del error (residuo Rₙ), cota en un intervalo y comparación de ∫f dx con ∫Pₙ dx. |
| **Ecuaciones no lineales** | Bisección, Newton-Raphson (la derivada se calcula sola), secante y regla falsa, con la tabla de iteraciones y la gráfica. Botón para comparar los 4 métodos. |
| **Interpolación** | Lagrange (con los polinomios base Lₖ) y diferencias divididas de Newton (con la tabla), usando f(x) en los nodos o una tabla de datos. Valor interpolado, error real y cota del error. |
| **Errores y binarios** | Error absoluto y relativo, aritmética de k dígitos (redondeo y corte), decimal ↔ binario con el procedimiento paso a paso (detecta binarios periódicos) y representación IEEE 754 de 64 bits. |

## Cómo escribir la función

Se escribe como en el cuaderno: `e^x - 2 - x`, `x - 2sen(x)`, `ln(x) - 5 + x`, `x^4 - 2x^3 - 4x^2 + 4x + 4`, `(x-1)ln(x)`, `raiz(x)`.

Funciones disponibles: `sen`/`sin`, `cos`, `tan`, `exp`, `ln`/`log`, `log10`, `raiz`/`sqrt`, `abs`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, y las constantes `pi` y `e`.
Los campos numéricos aceptan expresiones como `pi/4`, `22/7` o `sqrt(2)`.

## Instalación y uso

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
python main.py        # en Windows también: py main.py
```

## Pruebas

```bash
python -m unittest -v
```

Las pruebas usan ejercicios de los talleres (por ejemplo `600x^4 - 550x^3 + 200x^2 - 20x - 1` con los 4 métodos, y los datos de conductividad del mercurio).

## Estructura

```
main.py                   interfaz gráfica (tkinter + matplotlib)
numerico/funciones.py     lectura de f(x) y de números
numerico/taylor.py        polinomios de Taylor y cotas de error
numerico/raices.py        bisección, Newton, secante, regla falsa
numerico/interpolacion.py Lagrange y diferencias divididas
numerico/errores.py       errores, k dígitos, binarios, IEEE 754
tests/                    pruebas
```
