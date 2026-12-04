"""Pruebas de los métodos numéricos. Ejecutar con:  py -m unittest -v"""
import math
import unittest
from fractions import Fraction

import sympy as sp

from numerico import errores, interpolacion, raices, taylor
from numerico.funciones import Funcion, leer_float, leer_lista, x


class TestFunciones(unittest.TestCase):
    def test_notacion_de_clase(self):
        self.assertAlmostEqual(Funcion("e^x - 2 - x")(1), math.e - 3)
        self.assertAlmostEqual(Funcion("2x sen(x)")(1), 2 * math.sin(1))
        self.assertAlmostEqual(Funcion("ln(x) - 5 + x")(2), math.log(2) - 3)
        self.assertAlmostEqual(Funcion("raiz(x) + x^2")(4), 18)
        self.assertAlmostEqual(Funcion("x cos x")(1), math.cos(1))

    def test_variable_desconocida(self):
        with self.assertRaises(ValueError):
            Funcion("x + y")

    def test_fuera_del_dominio(self):
        with self.assertRaises(ValueError):
            Funcion("ln(x)")(-1)

    def test_numeros(self):
        self.assertAlmostEqual(leer_float("pi/4"), math.pi / 4)
        self.assertAlmostEqual(leer_float("22/7"), 22 / 7)
        self.assertEqual(leer_lista("0 0.6 0.9"), [0, 0.6, 0.9])
        self.assertEqual(leer_lista("0; 0,6; 0,9"), [0, 0.6, 0.9])


class TestTaylor(unittest.TestCase):
    def test_coseno(self):
        r = taylor.polinomio_taylor(Funcion("cos(x)"), 0, 4)
        self.assertEqual(sp.expand(r.polinomio - (1 - x**2 / 2 + x**4 / 24)), 0)

    def test_cota_taller1_ej5(self):
        # f(x) = (x-1) ln x, P3 alrededor de 1, evaluado en 0.5
        f = Funcion("(x-1) ln(x)")
        r = taylor.polinomio_taylor(f, 1, 3)
        aprox = taylor.evaluar_polinomio(r.polinomio, 0.5)
        real = f(0.5)
        cota, _ = taylor.cota_error(f, 1, 3, 0.5)
        self.assertAlmostEqual(aprox, 0.3125, places=12)  # P3 = (x-1)^2 - (x-1)^3/2
        self.assertLessEqual(abs(real - aprox), cota)


class TestRaices(unittest.TestCase):
    def test_biseccion_2senx(self):
        f = Funcion("x - 2 sen(x)")
        r = raices.biseccion(f, 1, 2, 1e-5)
        self.assertTrue(r.convergio)
        self.assertAlmostEqual(r.raiz, 1.895494, delta=1e-5)

    def test_mismo_signo(self):
        with self.assertRaises(ValueError):
            raices.biseccion(Funcion("x^2 + 1"), -1, 1)

    def test_cuatro_metodos_taller3_ej17(self):
        f = Funcion("600x^4 - 550x^3 + 200x^2 - 20x - 1")
        df = f.derivada_funcion(1)
        esperado = 0.2323648
        for r in (
            raices.biseccion(f, 0.1, 1, 1e-4),
            raices.newton(f, df, 0.55, 1e-4),
            raices.secante(f, 0.1, 1, 1e-4),
            raices.regla_falsa(f, 0.1, 1, 1e-9, 500),  # converge lento: tol pequeña
        ):
            self.assertTrue(r.convergio, r.metodo)
            self.assertAlmostEqual(r.raiz, esperado, places=3, msg=r.metodo)

    def test_newton_raiz_cubica(self):
        f = Funcion("x^3 - 2")
        r = raices.newton(f, f.derivada_funcion(1), 1, 1e-10)
        self.assertAlmostEqual(r.raiz, 2 ** (1 / 3), places=9)


class TestInterpolacion(unittest.TestCase):
    def test_lagrange_igual_a_newton(self):
        xs, ys = [300, 500, 700], [0.084, 0.109, 0.127]
        a = interpolacion.lagrange(xs, ys).polinomio
        b = interpolacion.diferencias_divididas(xs, ys).polinomio
        for v in (400, 600):
            self.assertAlmostEqual(interpolacion.evaluar(a, v), interpolacion.evaluar(b, v), places=10)
        self.assertAlmostEqual(interpolacion.evaluar(a, 400), 0.097375, places=9)

    def test_pasa_por_los_nodos(self):
        xs = [8.1, 8.3, 8.6, 8.7]
        ys = [16.94410, 17.56492, 18.50515, 18.82091]
        P = interpolacion.diferencias_divididas(xs, ys).polinomio
        for xi, yi in zip(xs, ys):
            self.assertAlmostEqual(interpolacion.evaluar(P, xi), yi, places=8)
        self.assertAlmostEqual(interpolacion.evaluar(P, 8.4), 17.87713, places=4)

    def test_cota(self):
        f = Funcion("cos(x)")
        xs = [0, 0.6, 0.9]
        P = interpolacion.lagrange(xs, [f(v) for v in xs]).polinomio
        cota, _ = interpolacion.cota_error(f, xs, 0.45)
        self.assertLessEqual(abs(f(0.45) - interpolacion.evaluar(P, 0.45)), cota)


class TestErrores(unittest.TestCase):
    def test_errores(self):
        self.assertAlmostEqual(errores.error_absoluto(math.pi, 22 / 7), 0.00126448926, places=10)
        self.assertAlmostEqual(errores.error_relativo(math.pi, 22 / 7), 4.0249943e-4, places=10)

    def test_k_digitos(self):
        self.assertEqual(errores.k_digitos(2 / 3, 3, "redondeo"), 0.667)
        self.assertEqual(errores.k_digitos(2 / 3, 3, "corte"), 0.666)
        self.assertEqual(errores.k_digitos(133.921, 3), 134.0)
        self.assertEqual(errores.k_digitos(-0.0031415, 2), -0.0031)

    def test_binarios(self):
        self.assertEqual(errores.decimal_a_binario("12.375")[0], "1100.011")
        self.assertEqual(errores.decimal_a_binario("0.1")[0], "0.0(0011)")
        self.assertEqual(errores.binario_a_decimal("1100.011"), Fraction(99, 8))
        self.assertEqual(errores.binario_a_decimal("-0.1"), Fraction(-1, 2))

    def test_flotante(self):
        s, c, f = errores.flotante_64(1.0)
        self.assertEqual((s, c, f), ("0", "01111111111", "0" * 52))
        valor, *_ = errores.desde_flotante_64("0" + "10000000011" + "1011100100010" + "0" * 39)
        self.assertAlmostEqual(valor, 27.56640625)


if __name__ == "__main__":
    unittest.main()
