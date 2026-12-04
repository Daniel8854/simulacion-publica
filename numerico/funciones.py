"""Lectura de funciones y números escritos por el usuario.

Permite escribir la función como en clase: ``e^x - 2 - x``, ``2x + sen(x)``,
``ln(x) - 5 + x``, ``raiz(x)``, ``x cos(x)``, etc.
"""
import math

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

x = sp.Symbol("x")

_TRANSFORMACIONES = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_NOMBRES = {
    "x": x,
    "e": sp.E,
    "E": sp.E,
    "pi": sp.pi,
    "exp": sp.exp,
    "ln": sp.log,
    "log": sp.log,
    "log10": lambda a: sp.log(a, 10),
    "sqrt": sp.sqrt,
    "raiz": sp.sqrt,
    "sin": sp.sin,
    "sen": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "tg": sp.tan,
    "sec": sp.sec,
    "csc": sp.csc,
    "cot": sp.cot,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "arcsen": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "abs": sp.Abs,
}


def _leer(texto):
    texto = (texto or "").strip()
    if not texto:
        raise ValueError("No se escribió nada.")
    texto = texto.replace(",", ".") if texto.count(",") and "(" not in texto else texto
    try:
        return parse_expr(texto, local_dict=dict(_NOMBRES), transformations=_TRANSFORMACIONES)
    except Exception as exc:  # noqa: BLE001 - mensaje amigable para el usuario
        raise ValueError(f"No se pudo interpretar «{texto}».") from exc


def leer_numero(texto):
    """Lee un número exacto o una expresión constante: ``pi/4``, ``22/7``, ``sqrt(2)``, ``e^10``."""
    expr = _leer(texto)
    if expr.free_symbols:
        raise ValueError(f"«{texto}» debe ser un número, no puede tener variables.")
    valor = complex(expr.evalf())
    if abs(valor.imag) > 1e-14:
        raise ValueError(f"«{texto}» no es un número real.")
    return expr


def leer_float(texto):
    return float(leer_numero(texto).evalf(30))


def leer_lista(texto):
    """Lee una lista de números separados por espacios o punto y coma: ``0 0.6 0.9`` o ``0; 0,6; 0,9``."""
    texto = (texto or "").strip()
    if not texto:
        raise ValueError("La lista está vacía.")
    if ";" in texto:
        partes = [p.strip().replace(",", ".") for p in texto.split(";")]
    else:
        partes = texto.replace(",", " ").split()
    return [leer_float(p) for p in partes if p]


class Funcion:
    """Una función f(x) escrita por el usuario, con su forma simbólica y numérica."""

    def __init__(self, texto):
        expr = _leer(texto)
        extras = expr.free_symbols - {x}
        if extras:
            nombres = ", ".join(sorted(str(s) for s in extras))
            raise ValueError(f"La función solo puede depender de x (sobra: {nombres}).")
        self.texto = texto.strip()
        self.expr = expr
        self._num = sp.lambdify(x, expr, modules=["numpy"])
        self._derivadas = {0: expr}

    def __str__(self):
        return sp.sstr(self.expr).replace("**", "^")

    def __call__(self, valor):
        """Evalúa f en un número (devuelve float) o en un arreglo de numpy."""
        with np.errstate(all="ignore"):
            if np.ndim(valor) == 0:
                res = complex(self._num(float(valor)))
                if abs(res.imag) > 1e-12 or not math.isfinite(res.real):
                    raise ValueError(f"f({float(valor):g}) no está definida en los reales.")
                return res.real
            arr = np.asarray(valor, dtype=float)
            res = np.asarray(self._num(arr), dtype=complex)
            res = np.broadcast_to(res, arr.shape).copy()
            res[np.abs(res.imag) > 1e-12] = np.nan
            return res.real

    def derivada(self, k=1):
        """Expresión simbólica de la k-ésima derivada."""
        if k not in self._derivadas:
            self._derivadas[k] = sp.diff(self.expr, x, k)
        return self._derivadas[k]

    def derivada_funcion(self, k=1):
        """La k-ésima derivada como objeto Funcion, para evaluarla numéricamente."""
        f = Funcion.__new__(Funcion)
        f.texto = f"d^{k}/dx^{k}"
        f.expr = self.derivada(k)
        f._num = sp.lambdify(x, f.expr, modules=["numpy"])
        f._derivadas = {0: f.expr}
        return f


def maximo_abs(fun, a, b, puntos=4001):
    """Aproxima max |fun(t)| para t en [a, b] evaluando en una malla fina."""
    a, b = min(a, b), max(a, b)
    if a == b:
        return abs(fun(a))
    ts = np.linspace(a, b, puntos)
    vals = np.abs(fun(ts))
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        raise ValueError("La derivada no se puede evaluar en el intervalo.")
    return float(vals.max())
