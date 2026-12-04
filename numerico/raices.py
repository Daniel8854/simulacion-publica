"""Métodos para resolver f(x) = 0: bisección, Newton-Raphson, secante y regla falsa.

Cada método devuelve un ResultadoRaiz con la tabla de iteraciones.
Criterio de parada (como en el curso): |p_n - p_{n-1}| < tol
(en bisección se usa la mitad del ancho del intervalo, (b - a)/2 < tol).
"""
import math
from dataclasses import dataclass, field


@dataclass
class ResultadoRaiz:
    metodo: str
    columnas: list
    filas: list = field(default_factory=list)
    raiz: float = None
    convergio: bool = False
    mensaje: str = ""

    @property
    def iteraciones(self):
        return len(self.filas)


def _revisar(tol, max_iter):
    if tol <= 0:
        raise ValueError("La tolerancia debe ser positiva.")
    if max_iter < 1:
        raise ValueError("El máximo de iteraciones debe ser al menos 1.")


def iteraciones_biseccion(a, b, tol):
    """Número mínimo de iteraciones n tal que (b - a)/2^n < tol."""
    return max(1, math.ceil(math.log2(abs(b - a) / tol)))


def biseccion(f, a, b, tol=1e-5, max_iter=100):
    _revisar(tol, max_iter)
    if a >= b:
        raise ValueError("En bisección se necesita a < b.")
    fa, fb = f(a), f(b)
    res = ResultadoRaiz("Bisección", ["n", "a", "b", "p", "f(p)", "error"])
    if fa == 0:
        res.raiz, res.convergio, res.mensaje = a, True, "f(a) = 0: a ya es raíz."
        return res
    if fb == 0:
        res.raiz, res.convergio, res.mensaje = b, True, "f(b) = 0: b ya es raíz."
        return res
    if fa * fb > 0:
        raise ValueError(f"f(a) = {fa:.6g} y f(b) = {fb:.6g} tienen el mismo signo; elija otro intervalo.")
    for n in range(1, max_iter + 1):
        p = a + (b - a) / 2
        fp = f(p)
        err = (b - a) / 2
        res.filas.append((n, a, b, p, fp, err))
        res.raiz = p
        if fp == 0 or err < tol:
            res.convergio = True
            break
        if fa * fp > 0:
            a, fa = p, fp
        else:
            b = p
    return res


def newton(f, df, p0, tol=1e-5, max_iter=100):
    _revisar(tol, max_iter)
    res = ResultadoRaiz("Newton-Raphson", ["n", "p(n-1)", "f(p)", "f'(p)", "p(n)", "error"])
    for n in range(1, max_iter + 1):
        fp, dfp = f(p0), df(p0)
        if dfp == 0:
            res.mensaje = f"f'(p) = 0 en p = {p0:.10g}: el método no puede continuar."
            res.raiz = p0
            return res
        p = p0 - fp / dfp
        err = abs(p - p0)
        res.filas.append((n, p0, fp, dfp, p, err))
        res.raiz = p
        if err < tol:
            res.convergio = True
            return res
        p0 = p
    return res


def secante(f, p0, p1, tol=1e-5, max_iter=100):
    _revisar(tol, max_iter)
    res = ResultadoRaiz("Secante", ["n", "p(n-2)", "p(n-1)", "p(n)", "f(p(n))", "error"])
    q0, q1 = f(p0), f(p1)
    for n in range(2, max_iter + 2):
        if q1 == q0:
            res.mensaje = "f(p(n-1)) = f(p(n-2)): división por cero, el método no puede continuar."
            res.raiz = p1
            return res
        p = p1 - q1 * (p1 - p0) / (q1 - q0)
        fp = f(p)
        err = abs(p - p1)
        res.filas.append((n, p0, p1, p, fp, err))
        res.raiz = p
        if err < tol or fp == 0:
            res.convergio = True
            return res
        p0, q0 = p1, q1
        p1, q1 = p, fp
    return res


def regla_falsa(f, a, b, tol=1e-5, max_iter=100):
    _revisar(tol, max_iter)
    if a >= b:
        raise ValueError("En regla falsa se necesita a < b.")
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError(f"f(a) = {fa:.6g} y f(b) = {fb:.6g} tienen el mismo signo; elija otro intervalo.")
    res = ResultadoRaiz("Regla falsa (falsa posición)", ["n", "a", "b", "p", "f(p)", "error"])
    anterior = None
    for n in range(1, max_iter + 1):
        p = b - fb * (b - a) / (fb - fa)
        fp = f(p)
        err = abs(p - anterior) if anterior is not None else float("nan")
        res.filas.append((n, a, b, p, fp, err))
        res.raiz = p
        if fp == 0 or (anterior is not None and err < tol):
            res.convergio = True
            return res
        if fa * fp < 0:
            b, fb = p, fp
        else:
            a, fa = p, fp
        anterior = p
    return res
