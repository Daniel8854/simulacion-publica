"""Interpolación polinomial: Lagrange y diferencias divididas de Newton."""
from dataclasses import dataclass

import sympy as sp

from .funciones import Funcion, maximo_abs, x


def _revisar_nodos(xs, ys):
    if len(xs) != len(ys):
        raise ValueError(f"Hay {len(xs)} valores de x y {len(ys)} valores de y; deben ser la misma cantidad.")
    if len(xs) < 2:
        raise ValueError("Se necesitan al menos 2 puntos.")
    if len(set(xs)) != len(xs):
        raise ValueError("Los valores de x no se pueden repetir.")


def _num(v):
    return sp.Float(v, 17)


@dataclass
class ResultadoLagrange:
    bases: list  # L_k(x) sin expandir
    polinomio: sp.Expr  # P(x) expandido


def lagrange(xs, ys) -> ResultadoLagrange:
    _revisar_nodos(xs, ys)
    n = len(xs)
    bases = []
    P = sp.Integer(0)
    for k in range(n):
        Lk = sp.Integer(1)
        for i in range(n):
            if i != k:
                Lk *= (x - _num(xs[i])) / (_num(xs[k]) - _num(xs[i]))
        bases.append(Lk)
        P += _num(ys[k]) * Lk
    return ResultadoLagrange(bases, sp.expand(P))


@dataclass
class ResultadoNewton:
    tabla: list  # tabla[i][j] = f[x_i, ..., x_{i+j}]
    coeficientes: list  # f[x0], f[x0,x1], ..., f[x0..xn]
    forma_newton: sp.Expr
    polinomio: sp.Expr


def diferencias_divididas(xs, ys) -> ResultadoNewton:
    _revisar_nodos(xs, ys)
    n = len(xs)
    tabla = [[float(ys[i])] for i in range(n)]
    for j in range(1, n):
        for i in range(n - j):
            num = tabla[i + 1][j - 1] - tabla[i][j - 1]
            tabla[i].append(num / (xs[i + j] - xs[i]))
    coef = [tabla[0][j] for j in range(n)]
    forma = sp.Integer(0)
    producto = sp.Integer(1)
    for j in range(n):
        forma += _num(coef[j]) * producto
        producto *= x - _num(xs[j])
    return ResultadoNewton(tabla, coef, forma, sp.expand(forma))


def evaluar(P, valor) -> float:
    return float(P.subs(x, valor).evalf(30))


def cota_error(fun: Funcion, xs, xb) -> tuple[float, float]:
    """|f(xb) - P(xb)| <= max|f^(n+1)| / (n+1)! · |Π (xb - x_i)|, con n+1 nodos."""
    m = len(xs)
    d = fun.derivada_funcion(m)
    a, b = min(min(xs), xb), max(max(xs), xb)
    M = maximo_abs(d, a, b)
    prod = 1.0
    for xi in xs:
        prod *= xb - xi
    return M / float(sp.factorial(m)) * abs(prod), M
