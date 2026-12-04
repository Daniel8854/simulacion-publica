"""Polinomios de Taylor: construcción, evaluación y cota del error."""
from dataclasses import dataclass, field

import sympy as sp

from .funciones import Funcion, maximo_abs, x


@dataclass
class ResultadoTaylor:
    n: int
    x0: sp.Expr
    polinomio: sp.Expr
    terminos: list = field(default_factory=list)  # (k, f^(k)(x0), coeficiente f^(k)(x0)/k!)
    derivada_siguiente: sp.Expr = None


def polinomio_taylor(fun: Funcion, x0, n: int) -> ResultadoTaylor:
    if n < 0:
        raise ValueError("El grado n debe ser 0 o mayor.")
    terminos = []
    P = sp.Integer(0)
    for k in range(n + 1):
        dk = sp.simplify(fun.derivada(k).subs(x, x0))
        if dk.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            raise ValueError(f"La derivada {k} de f no está definida en x0 = {x0}.")
        coef = sp.simplify(dk / sp.factorial(k))
        terminos.append((k, dk, coef))
        P += coef * (x - x0) ** k
    return ResultadoTaylor(n, x0, P, terminos, fun.derivada(n + 1))


def evaluar_polinomio(P, valor) -> float:
    return float(P.subs(x, valor).evalf(30))


def cota_error(fun: Funcion, x0: float, n: int, xb: float) -> tuple[float, float]:
    """Cota de |R_n(xb)| = |f^(n+1)(ξ)| / (n+1)! · |xb - x0|^(n+1), con ξ entre x0 y xb.

    Devuelve (cota, M) donde M ≈ max |f^(n+1)| en el intervalo.
    """
    d = fun.derivada_funcion(n + 1)
    M = maximo_abs(d, x0, xb)
    return M / float(sp.factorial(n + 1)) * abs(xb - x0) ** (n + 1), M


def cota_error_intervalo(fun: Funcion, x0: float, n: int, a: float, b: float) -> tuple[float, float]:
    """Cota de |f(x) - P_n(x)| para todo x en [a, b]."""
    d = fun.derivada_funcion(n + 1)
    M = maximo_abs(d, a, b)
    dist = max(abs(a - x0), abs(b - x0))
    return M / float(sp.factorial(n + 1)) * dist ** (n + 1), M


def integrales(fun: Funcion, P, a, b) -> tuple[float, float]:
    """(∫ f dx, ∫ P_n dx) en [a, b]; la de f se calcula numéricamente."""
    int_P = float(sp.integrate(P, (x, a, b)).evalf(30))
    int_f = float(sp.Integral(fun.expr, (x, a, b)).evalf(30))
    return int_f, int_P
