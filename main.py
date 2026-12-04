"""Calculadora de métodos numéricos — Simulación y Computación Numérica.

Ejecutar con:  py main.py
"""
import math
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
import sympy as sp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from numerico import errores, interpolacion, raices, taylor
from numerico.funciones import Funcion, leer_float, leer_lista, leer_numero, x

FUENTE_MONO = ("Consolas", 10)


def fmt(v, cifras=10):
    if v is None:
        return "-"
    if isinstance(v, float) and math.isnan(v):
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{cifras}g}"


def tabla_texto(columnas, filas, cifras=10):
    celdas = [[fmt(c, cifras) if not isinstance(c, str) else c for c in fila] for fila in filas]
    anchos = [max(len(str(col)), *(len(f[i]) for f in celdas)) if celdas else len(str(col)) for i, col in enumerate(columnas)]
    linea = "  ".join(str(c).rjust(w) for c, w in zip(columnas, anchos))
    sep = "-" * len(linea)
    cuerpo = ["  ".join(c.rjust(w) for c, w in zip(f, anchos)) for f in celdas]
    return "\n".join([linea, sep, *cuerpo])


def bonito(expr, cifras=10):
    """Texto legible de un polinomio/expresión, redondeando los decimales."""
    return sp.sstr(expr.evalf(cifras) if expr.has(sp.Float) else expr).replace("**", "^")


class Pestana(ttk.Frame):
    """Pestaña con panel de datos a la izquierda, resultados (texto) y gráfica a la derecha."""

    def __init__(self, padre, app):
        super().__init__(padre, padding=8)
        self.app = app
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self.panel = ttk.Frame(self)
        self.panel.grid(row=0, column=0, sticky="nsw", padx=(0, 10))

        derecha = ttk.PanedWindow(self, orient="vertical")
        derecha.grid(row=0, column=1, sticky="nsew")

        marco_txt = ttk.Frame(derecha)
        self.salida = tk.Text(marco_txt, font=FUENTE_MONO, wrap="none", height=14)
        sy = ttk.Scrollbar(marco_txt, orient="vertical", command=self.salida.yview)
        sx = ttk.Scrollbar(marco_txt, orient="horizontal", command=self.salida.xview)
        self.salida.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        self.salida.grid(row=0, column=0, sticky="nsew")
        sy.grid(row=0, column=1, sticky="ns")
        sx.grid(row=1, column=0, sticky="ew")
        marco_txt.rowconfigure(0, weight=1)
        marco_txt.columnconfigure(0, weight=1)
        derecha.add(marco_txt, weight=1)

        self.con_grafica = self.usa_grafica()
        if self.con_grafica:
            marco_fig = ttk.Frame(derecha)
            self.fig = Figure(figsize=(6, 3.4), dpi=100)
            self.ax = self.fig.add_subplot(111)
            self.canvas = FigureCanvasTkAgg(self.fig, master=marco_fig)
            NavigationToolbar2Tk(self.canvas, marco_fig).update()
            self.canvas.get_tk_widget().pack(fill="both", expand=True)
            derecha.add(marco_fig, weight=1)

        self._fila = 0
        self.construir()

    def usa_grafica(self):
        return True

    # --- utilidades de formulario ---
    def titulo(self, texto):
        ttk.Label(self.panel, text=texto, font=("Segoe UI", 10, "bold")).grid(
            row=self._fila, column=0, columnspan=2, sticky="w", pady=(8, 2)
        )
        self._fila += 1

    def campo(self, etiqueta, valor="", ancho=16):
        lbl = ttk.Label(self.panel, text=etiqueta)
        lbl.grid(row=self._fila, column=0, sticky="w", pady=2)
        var = tk.StringVar(value=valor)
        ttk.Entry(self.panel, textvariable=var, width=ancho).grid(row=self._fila, column=1, sticky="we", pady=2)
        self._fila += 1
        var.etiqueta = lbl
        return var

    def boton(self, texto, comando):
        ttk.Button(self.panel, text=texto, command=lambda: self.ejecutar(comando)).grid(
            row=self._fila, column=0, columnspan=2, sticky="we", pady=(8, 2)
        )
        self._fila += 1

    def nota(self, texto):
        ttk.Label(self.panel, text=texto, foreground="#555", wraplength=260, justify="left").grid(
            row=self._fila, column=0, columnspan=2, sticky="w", pady=(6, 0)
        )
        self._fila += 1

    def escribir(self, texto):
        self.salida.delete("1.0", "end")
        self.salida.insert("1.0", texto)

    def ejecutar(self, comando):
        try:
            comando()
        except ValueError as exc:
            messagebox.showerror("Revise los datos", str(exc), parent=self)
        except ZeroDivisionError:
            messagebox.showerror("Revise los datos", "Hubo una división por cero con esos datos.", parent=self)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Error", f"Ocurrió un error inesperado:\n{exc}", parent=self)

    def limpiar_grafica(self):
        self.ax.clear()
        self.ax.grid(True, alpha=0.3)
        self.ax.axhline(0, color="black", linewidth=0.8)

    def dibujar(self):
        self.ax.legend(loc="best", fontsize=8)
        self.fig.tight_layout()
        self.canvas.draw()

    def trazar_funcion(self, fun, a, b, etiqueta=None, **kw):
        xs = np.linspace(a, b, 800)
        ys = fun(xs)
        self.ax.plot(xs, ys, label=etiqueta or f"f(x) = {fun}", **kw)
        finitos = ys[np.isfinite(ys)]
        return finitos


# ---------------------------------------------------------------- Taylor
class PestanaTaylor(Pestana):
    def construir(self):
        self.titulo("Polinomio de Taylor Pn(x)")
        self.x0 = self.campo("x0 (centro)", "0")
        self.n = self.campo("Grado n", "4")
        self.titulo("Aproximar f en un punto")
        self.xb = self.campo("x (punto)", "0.5")
        self.titulo("Opcional: intervalo [a, b]")
        self.a = self.campo("a", "")
        self.b = self.campo("b", "")
        self.nota("Con [a, b] se calcula la cota del error en todo el intervalo y se comparan ∫f dx y ∫Pn dx.")
        self.boton("Calcular", self.calcular)
        self.nota("Se aceptan valores como pi/4, 1/3, sqrt(2).")

    def calcular(self):
        fun = self.app.funcion()
        x0 = leer_numero(self.x0.get())
        n = int(self.n.get())
        r = taylor.polinomio_taylor(fun, x0, n)
        x0f = float(x0.evalf(30))

        lineas = [f"f(x) = {fun}", f"Centro x0 = {x0}   Grado n = {n}", ""]
        filas = [(k, sp.sstr(dk), sp.sstr(c), float(c.evalf())) for k, dk, c in r.terminos]
        lineas.append(tabla_texto(["k", "f^(k)(x0)", "f^(k)(x0)/k!", "decimal"], filas))
        lineas += ["", f"P{n}(x) = {bonito(r.polinomio)}", ""]
        lineas.append(f"Derivada usada en el residuo: f^({n + 1})(x) = {sp.sstr(r.derivada_siguiente).replace("**", "^")}")
        lineas.append(f"R{n}(x) = f^({n + 1})(ξ) / {n + 1}! · (x - x0)^{n + 1},  ξ entre x0 y x")

        xb_txt = self.xb.get().strip()
        xb = None
        if xb_txt:
            xb = leer_float(xb_txt)
            aprox = taylor.evaluar_polinomio(r.polinomio, xb)
            real = fun(xb)
            cota, M = taylor.cota_error(fun, x0f, n, xb)
            lineas += [
                "",
                f"En x = {fmt(xb)}:",
                f"  P{n}(x)            = {fmt(aprox, 12)}",
                f"  f(x) (real)       = {fmt(real, 12)}",
                f"  Error absoluto    = {fmt(abs(real - aprox))}",
                f"  Error relativo    = {fmt(abs(real - aprox) / abs(real)) if real != 0 else '-'}",
                f"  max|f^({n + 1})| ≈ {fmt(M)} entre x0 y x",
                f"  Cota del error    = {fmt(cota)}",
                f"  ¿Error <= cota?   {'Sí' if abs(real - aprox) <= cota * (1 + 1e-9) else 'No'}",
            ]

        a_txt, b_txt = self.a.get().strip(), self.b.get().strip()
        if a_txt and b_txt:
            a, b = leer_float(a_txt), leer_float(b_txt)
            if a >= b:
                raise ValueError("En el intervalo se necesita a < b.")
            cota_i, M_i = taylor.cota_error_intervalo(fun, x0f, n, a, b)
            int_f, int_P = taylor.integrales(fun, r.polinomio, a, b)
            lineas += [
                "",
                f"En el intervalo [{fmt(a)}, {fmt(b)}]:",
                f"  max|f^({n + 1})| ≈ {fmt(M_i)}",
                f"  Cota |f(x) - P{n}(x)| <= {fmt(cota_i)}",
                f"  ∫ f(x) dx   = {fmt(int_f, 12)}",
                f"  ∫ P{n}(x) dx = {fmt(int_P, 12)}",
                f"  Error de la integral = {fmt(abs(int_f - int_P))}",
                f"  Cota (∫|R{n}|) <= {fmt(cota_i * (b - a))}",
            ]

        self.escribir("\n".join(lineas))

        # gráfica
        if a_txt and b_txt:
            lo, hi = a, b
        else:
            ancho = max(2.0, 1.5 * abs((xb or x0f) - x0f))
            lo, hi = x0f - ancho, x0f + ancho
        self.limpiar_grafica()
        ys = self.trazar_funcion(fun, lo, hi)
        Pf = sp.lambdify(x, r.polinomio, "numpy")
        xs = np.linspace(lo, hi, 800)
        self.ax.plot(xs, np.broadcast_to(Pf(xs), xs.shape), "--", label=f"P{n}(x)")
        self.ax.plot([x0f], [fun(x0f)], "ko", label="x0")
        if xb is not None:
            self.ax.plot([xb], [taylor.evaluar_polinomio(r.polinomio, xb)], "rs", label="P(x)")
        if ys.size:
            m, M = ys.min(), ys.max()
            margen = 0.2 * (M - m or 1)
            self.ax.set_ylim(m - margen, M + margen)
        self.dibujar()


# ---------------------------------------------------------------- Raíces
METODOS = ["Bisección", "Newton-Raphson", "Secante", "Regla falsa"]


class PestanaRaices(Pestana):
    def construir(self):
        self.titulo("Solución de f(x) = 0")
        ttk.Label(self.panel, text="Método").grid(row=self._fila, column=0, sticky="w")
        self.metodo = tk.StringVar(value=METODOS[0])
        cb = ttk.Combobox(self.panel, textvariable=self.metodo, values=METODOS, state="readonly", width=16)
        cb.grid(row=self._fila, column=1, sticky="we")
        cb.bind("<<ComboboxSelected>>", lambda _e: self.actualizar_etiquetas())
        self._fila += 1
        self.a = self.campo("a", "1")
        self.b = self.campo("b", "2")
        self.tol = self.campo("Tolerancia", "1e-5")
        self.maxit = self.campo("Máx. iteraciones", "100")
        self.boton("Calcular", self.calcular)
        self.boton("Comparar los 4 métodos", self.comparar)
        self.nota(
            "Bisección y regla falsa: intervalo [a, b] con f(a)·f(b) < 0.\n"
            "Newton: solo p0. Secante: p0 y p1.\n"
            "Al comparar: Newton arranca en (a+b)/2 y secante usa p0 = a, p1 = b.\n"
            "La derivada para Newton se calcula sola."
        )
        self.actualizar_etiquetas()

    def actualizar_etiquetas(self):
        m = self.metodo.get()
        if m == "Newton-Raphson":
            self.a.etiqueta.configure(text="p0")
            self.b.etiqueta.configure(text="(no se usa)")
        elif m == "Secante":
            self.a.etiqueta.configure(text="p0")
            self.b.etiqueta.configure(text="p1")
        else:
            self.a.etiqueta.configure(text="a")
            self.b.etiqueta.configure(text="b")

    def _datos(self):
        fun = self.app.funcion()
        tol = leer_float(self.tol.get())
        maxit = int(self.maxit.get())
        return fun, tol, maxit

    def _correr(self, metodo, fun, a, b, tol, maxit):
        if metodo == "Bisección":
            return raices.biseccion(fun, a, b, tol, maxit)
        if metodo == "Newton-Raphson":
            return raices.newton(fun, fun.derivada_funcion(1), a, tol, maxit)
        if metodo == "Secante":
            return raices.secante(fun, a, b, tol, maxit)
        return raices.regla_falsa(fun, a, b, tol, maxit)

    def _resumen(self, fun, r):
        lineas = []
        if r.convergio:
            lineas.append(f"Raíz aproximada p = {fmt(r.raiz, 12)}  en {r.iteraciones} iteraciones")
        else:
            lineas.append(f"NO convergió en {r.iteraciones} iteraciones. Último valor p = {fmt(r.raiz, 12)}")
        if r.mensaje:
            lineas.append(r.mensaje)
        try:
            fp = fun(r.raiz)
            lineas.append(f"f(p) = {fmt(fp)}")
            if r.metodo.startswith("Regla") and r.filas:
                _, a_fin, b_fin, *_ = r.filas[-1]
                ancho = b_fin - a_fin
                if ancho > 10 * leer_float(self.tol.get()):
                    lineas.append(
                        f"Ojo: la raíz está garantizada en [{fmt(a_fin)}, {fmt(b_fin)}], que todavía mide {fmt(ancho, 4)}.\n"
                        "Regla falsa deja un extremo fijo y aquí avanza muy lento: |p(n) - p(n-1)| se hizo menor "
                        "que la tolerancia sin que p esté tan cerca de la raíz. Pruebe una tolerancia menor."
                    )
        except ValueError:
            pass
        return lineas

    def calcular(self):
        fun, tol, maxit = self._datos()
        metodo = self.metodo.get()
        a = leer_float(self.a.get())
        b = leer_float(self.b.get()) if metodo != "Newton-Raphson" else None
        r = self._correr(metodo, fun, a, b, tol, maxit)

        lineas = [f"f(x) = {fun}", f"Método: {r.metodo}   tol = {fmt(tol)}", ""]
        if metodo == "Newton-Raphson":
            lineas.insert(1, f"f'(x) = {sp.sstr(fun.derivada(1)).replace("**", "^")}")
        if metodo == "Bisección":
            lineas.append(f"Iteraciones necesarias en teoría: n >= log2((b-a)/tol) = {raices.iteraciones_biseccion(a, b, tol)}")
            lineas.append("")
        lineas.append(tabla_texto(r.columnas, r.filas))
        lineas.append("")
        lineas += self._resumen(fun, r)
        self.escribir("\n".join(lineas))

        puntos = [fila[3] if metodo in ("Bisección", "Regla falsa", "Secante") else fila[4] for fila in r.filas]
        extremos = [a] + ([b] if b is not None else []) + [p for p in puntos if math.isfinite(p)]
        self._graficar(fun, extremos, {r.metodo: r.raiz}, puntos)

    def comparar(self):
        fun, tol, maxit = self._datos()
        a, b = leer_float(self.a.get()), leer_float(self.b.get())
        filas, raices_ok, lineas_extra = [], {}, []
        for m in METODOS:
            inicio = (a + b) / 2 if m == "Newton-Raphson" else a
            try:
                r = self._correr(m, fun, inicio, b, tol, maxit)
                fp = fun(r.raiz)
                filas.append((m, r.iteraciones, r.raiz, fp, "sí" if r.convergio else "no"))
                raices_ok[m] = r.raiz
            except ValueError as exc:
                filas.append((m, "-", "-", "-", "error"))
                lineas_extra.append(f"{m}: {exc}")
        lineas = [
            f"f(x) = {fun}",
            f"Intervalo [{fmt(a)}, {fmt(b)}]   tol = {fmt(tol)}",
            "",
            tabla_texto(["Método", "Iter.", "Raíz", "f(raíz)", "¿Convergió?"], filas, 12),
        ]
        if lineas_extra:
            lineas += ["", *lineas_extra]
        self.escribir("\n".join(lineas))
        self._graficar(fun, [a, b, *raices_ok.values()], raices_ok, [])

    def _graficar(self, fun, valores, marcadas, iterados):
        lo, hi = min(valores), max(valores)
        margen = 0.25 * (hi - lo or 1)
        lo, hi = lo - margen, hi + margen
        self.limpiar_grafica()
        ys = self.trazar_funcion(fun, lo, hi)
        if iterados:
            pts = [p for p in iterados if lo <= p <= hi]
            self.ax.plot(pts, [0] * len(pts), "|", color="gray", markersize=12, label="iteraciones")
        marcas = ["o", "s", "^", "D"]
        for i, (nombre, p) in enumerate(marcadas.items()):
            self.ax.plot([p], [0], marcas[i % 4], markersize=8, label=f"{nombre}: {p:.8g}")
        if ys.size:
            m, M = np.percentile(ys, [2, 98])
            pad = 0.2 * (M - m or 1)
            self.ax.set_ylim(min(m, 0) - pad, max(M, 0) + pad)
        self.dibujar()


# ---------------------------------------------------------------- Interpolación
class PestanaInterpolacion(Pestana):
    def construir(self):
        self.titulo("Datos")
        self.fuente = tk.StringVar(value="funcion")
        ttk.Radiobutton(self.panel, text="Usar f(x) en los nodos", variable=self.fuente, value="funcion").grid(
            row=self._fila, column=0, columnspan=2, sticky="w"
        )
        self._fila += 1
        ttk.Radiobutton(self.panel, text="Tabla de datos (x, y)", variable=self.fuente, value="tabla").grid(
            row=self._fila, column=0, columnspan=2, sticky="w"
        )
        self._fila += 1
        self.xs = self.campo("Nodos x", "0 0.6 0.9", 22)
        self.ys = self.campo("Valores y", "", 22)
        self.titulo("Método")
        self.metodo = tk.StringVar(value="Lagrange")
        for m in ("Lagrange", "Diferencias divididas"):
            ttk.Radiobutton(self.panel, text=m, variable=self.metodo, value=m).grid(
                row=self._fila, column=0, columnspan=2, sticky="w"
            )
            self._fila += 1
        self.xb = self.campo("Evaluar en x", "0.45", 22)
        self.boton("Calcular", self.calcular)
        self.nota(
            "Separe los números con espacios (0 0.6 0.9) o con punto y coma (0; 0,6; 0,9).\n"
            "«Valores y» solo se usa con la tabla de datos.\n"
            "Puede evaluar en varios puntos a la vez."
        )

    def calcular(self):
        xs = leer_lista(self.xs.get())
        fun = None
        if self.fuente.get() == "funcion":
            fun = self.app.funcion()
            ys = [fun(v) for v in xs]
        else:
            ys = leer_lista(self.ys.get())
        n = len(xs) - 1

        lineas = []
        if fun is not None:
            lineas.append(f"f(x) = {fun}")
        lineas.append(f"{len(xs)} nodos → polinomio de grado <= {n}")
        lineas.append("")
        lineas.append(tabla_texto(["i", "x_i", "y_i"], [(i, xi, yi) for i, (xi, yi) in enumerate(zip(xs, ys))], 12))
        lineas.append("")

        if self.metodo.get() == "Lagrange":
            r = interpolacion.lagrange(xs, ys)
            P = r.polinomio
            lineas.append("Polinomios base de Lagrange:")
            for k, Lk in enumerate(r.bases):
                lineas.append(f"  L{k}(x) = {bonito(sp.expand(Lk), 8)}")
            lineas.append("")
            lineas.append(f"P(x) = Σ y_k·L_k(x) = {bonito(P)}")
        else:
            r = interpolacion.diferencias_divididas(xs, ys)
            P = r.polinomio
            cols = ["x_i", "f[x_i]"] + [f"DD{j}" for j in range(1, n + 1)]
            filas = []
            for i in range(len(xs)):
                fila = [xs[i]] + list(r.tabla[i]) + [""] * (n + 1 - len(r.tabla[i]))
                filas.append(fila)
            lineas.append("Tabla de diferencias divididas (fila i: f[x_i], f[x_i,x_i+1], ...):")
            lineas.append(tabla_texto(cols, filas))
            lineas.append("")
            lineas.append("Coeficientes: " + ", ".join(fmt(c) for c in r.coeficientes))
            lineas.append(f"Forma de Newton: P(x) = {bonito(r.forma_newton, 8)}")
            lineas.append(f"Desarrollado:    P(x) = {bonito(P)}")

        puntos = leer_lista(self.xb.get()) if self.xb.get().strip() else []
        if puntos:
            lineas.append("")
            filas = []
            for xb in puntos:
                aprox = interpolacion.evaluar(P, xb)
                if fun is not None:
                    real = fun(xb)
                    cota, _ = interpolacion.cota_error(fun, xs, xb)
                    filas.append((xb, aprox, real, abs(real - aprox), cota))
                else:
                    filas.append((xb, aprox))
            if fun is not None:
                lineas.append(tabla_texto(["x", "P(x)", "f(x) real", "error abs.", "cota error"], filas, 10))
                lineas.append(f"Cota: max|f^({n + 1})| / {n + 1}! · |Π(x - x_i)|")
            else:
                lineas.append(tabla_texto(["x", "P(x)"], filas, 12))
        self.escribir("\n".join(lineas))

        # gráfica
        todos = xs + puntos
        lo, hi = min(todos), max(todos)
        margen = 0.15 * (hi - lo or 1)
        lo, hi = lo - margen, hi + margen
        self.limpiar_grafica()
        if fun is not None:
            self.trazar_funcion(fun, lo, hi)
        Pf = sp.lambdify(x, P, "numpy")
        xx = np.linspace(lo, hi, 800)
        self.ax.plot(xx, np.broadcast_to(Pf(xx), xx.shape), "--", label="P(x)")
        self.ax.plot(xs, ys, "ko", label="nodos")
        if puntos:
            self.ax.plot(puntos, [interpolacion.evaluar(P, v) for v in puntos], "rs", label="P(x) evaluado")
        self.dibujar()


# ---------------------------------------------------------------- Errores y binarios
class PestanaErrores(Pestana):
    def usa_grafica(self):
        return False

    def construir(self):
        self.titulo("Error absoluto y relativo")
        self.p = self.campo("p (real)", "pi")
        self.pa = self.campo("p* (aprox.)", "22/7")
        self.boton("Calcular errores", self.calc_errores)

        self.titulo("Aritmética de k dígitos")
        self.valor = self.campo("Valor o expresión", "2/3")
        self.k = self.campo("k dígitos", "3")
        self.boton("Redondeo y corte", self.calc_k)

        self.titulo("Decimal → binario")
        self.dec = self.campo("Decimal", "12.375")
        self.boton("Convertir a binario", self.calc_dec_bin)

        self.titulo("Binario → decimal")
        self.bin = self.campo("Binario", "1100.011")
        self.boton("Convertir a decimal", self.calc_bin_dec)

        self.titulo("Punto flotante IEEE 754 (64 bits)")
        self.flo = self.campo("Decimal o 64 bits", "0.1", 22)
        self.boton("Ver representación", self.calc_flotante)

    def calc_errores(self):
        p, pa = leer_float(self.p.get()), leer_float(self.pa.get())
        ea = errores.error_absoluto(p, pa)
        lineas = [
            f"p  = {self.p.get()} = {fmt(p, 15)}",
            f"p* = {self.pa.get()} = {fmt(pa, 15)}",
            "",
            f"Error absoluto  |p - p*|       = {fmt(ea, 12)}",
        ]
        if p != 0:
            er = errores.error_relativo(p, pa)
            lineas.append(f"Error relativo  |p - p*| / |p| = {fmt(er, 12)}")
            if er > 0:
                t = math.floor(math.log10(5 / er))
                lineas.append(f"p* aproxima a p con {max(t, 0)} cifras significativas (error relativo < 5×10^-t)")
        else:
            lineas.append("Error relativo: no definido (p = 0)")
        self.escribir("\n".join(lineas))

    def calc_k(self):
        texto = self.valor.get()
        v = leer_float(texto)
        k = int(self.k.get())
        red = errores.k_digitos(v, k, "redondeo")
        cor = errores.k_digitos(v, k, "corte")
        lineas = [
            f"Valor exacto: {texto} = {fmt(v, 16)}",
            f"Normalizado:  {errores.notacion_normalizada(v, 16)}",
            "",
            f"Redondeo a {k} dígitos: {fmt(red, k)}   ({errores.notacion_normalizada(red, k)})",
            f"  error abs. = {fmt(abs(v - red))}   error rel. = {fmt(abs(v - red) / abs(v)) if v else '-'}",
            f"Corte a {k} dígitos:    {fmt(cor, k)}   ({errores.notacion_normalizada(cor, k)})",
            f"  error abs. = {fmt(abs(v - cor))}   error rel. = {fmt(abs(v - cor) / abs(v)) if v else '-'}",
        ]
        self.escribir("\n".join(lineas))

    def calc_dec_bin(self):
        res, pasos_e, pasos_f = errores.decimal_a_binario(self.dec.get())
        lineas = [f"{self.dec.get()} (decimal) = {res} (binario)", ""]
        lineas.append("Parte entera (divisiones sucesivas entre 2, se leen los residuos de abajo hacia arriba):")
        lineas.append(tabla_texto(["n", "n // 2", "residuo"], pasos_e))
        if pasos_f:
            lineas.append("")
            lineas.append("Parte fraccionaria (multiplicaciones sucesivas por 2, se leen los enteros de arriba hacia abajo):")
            filas = [(str(f), str(d), b) for f, d, b in pasos_f[:40]]
            lineas.append(tabla_texto(["fracción", "× 2", "bit"], filas))
        if "(" in res:
            lineas.append("")
            lineas.append("Los dígitos entre paréntesis se repiten indefinidamente (binario periódico).")
        self.escribir("\n".join(lineas))

    def calc_bin_dec(self):
        q = errores.binario_a_decimal(self.bin.get())
        t = self.bin.get().strip().lstrip("+-")
        entera, _, frac = t.partition(".")
        terminos = [f"1·2^{len(entera) - 1 - i}" for i, c in enumerate(entera) if c == "1"]
        terminos += [f"1·2^-{i}" for i, c in enumerate(frac, start=1) if c == "1"]
        lineas = [
            f"{self.bin.get()} (binario)",
            "  = " + (" + ".join(terminos) or "0"),
            f"  = {q}  (fracción exacta)",
            f"  = {fmt(float(q), 16)} (decimal)",
        ]
        self.escribir("\n".join(lineas))

    @staticmethod
    def _exacto(texto):
        """Valor exacto del texto: 0.1 se lee como 1/10, no como el flotante más cercano."""
        try:
            return sp.Rational(texto.strip().replace(",", "."))
        except (TypeError, ValueError):
            return leer_numero(texto).evalf(50)

    def calc_flotante(self):
        texto = self.flo.get().strip()
        limpio = texto.replace(" ", "")
        if len(limpio) == 64 and set(limpio) <= {"0", "1"}:
            valor, s, c, f = errores.desde_flotante_64(limpio)
            lineas = [
                f"s = {s}   c = {limpio[1:12]} = {c}   f = {f}",
                f"Valor = (-1)^{s} · 2^({c} - 1023) · (1 + f)",
                f"      = {valor!r}",
            ]
        else:
            v = leer_float(texto)
            s, c, f = errores.flotante_64(v)
            cval = int(c, 2)
            mant = 1 + sum(int(b) / 2 ** (i + 1) for i, b in enumerate(f))
            lineas = [
                f"Número: {texto} = {v!r}",
                "",
                f"s (signo, 1 bit)        = {s}",
                f"c (exponente, 11 bits)  = {c} = {cval}",
                f"f (mantisa, 52 bits)    = {f}",
                "",
                f"Valor almacenado = (-1)^{s} · 2^({cval} - 1023) · {mant!r}",
                f"                 = {v!r}",
                f"Valor exacto guardado en la máquina: {sp.Rational(v)}",
                f"Error de representación: {fmt(float(abs(self._exacto(texto) - sp.Rational(v))), 5)}",
            ]
        self.escribir("\n".join(lineas))


# ---------------------------------------------------------------- Ventana
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Métodos numéricos — Simulación y Computación Numérica")
        self.geometry("1200x780")
        self.minsize(950, 600)
        try:
            ttk.Style(self).theme_use("vista")
        except tk.TclError:
            pass

        arriba = ttk.Frame(self, padding=(10, 10, 10, 0))
        arriba.pack(fill="x")
        ttk.Label(arriba, text="f(x) =", font=("Segoe UI", 12, "bold")).pack(side="left")
        self.texto_f = tk.StringVar(value="e^x - 2 - x")
        entrada = ttk.Entry(arriba, textvariable=self.texto_f, font=("Consolas", 12))
        entrada.pack(side="left", fill="x", expand=True, padx=8)
        self.vista = ttk.Label(arriba, text="", foreground="#1a5")
        self.vista.pack(side="left")
        self.texto_f.trace_add("write", lambda *_: self.revisar_funcion())

        ayuda = (
            "Ejemplos: e^x - 2 - x  ·  x - 2sen(x)  ·  ln(x) - 5 + x  ·  x^4 - 2x^3 - 4x^2 + 4x + 4  ·  "
            "raiz(x)  ·  (x-1)ln(x)  ·  cos(x)/x   —  funciones: sen/sin, cos, tan, exp, ln, log10, raiz/sqrt, abs, pi, e"
        )
        ttk.Label(self, text=ayuda, foreground="#555", padding=(10, 2)).pack(fill="x")

        notebook = ttk.Notebook(self)
        notebook.pack(fill="both", expand=True, padx=6, pady=6)
        self.pestanas = {
            "taylor": PestanaTaylor(notebook, self),
            "raices": PestanaRaices(notebook, self),
            "interpolacion": PestanaInterpolacion(notebook, self),
            "errores": PestanaErrores(notebook, self),
        }
        nombres = ["  Taylor  ", "  Ecuaciones no lineales  ", "  Interpolación  ", "  Errores y binarios  "]
        for pestana, nombre in zip(self.pestanas.values(), nombres):
            notebook.add(pestana, text=nombre)
        self.revisar_funcion()

    def revisar_funcion(self):
        try:
            f = Funcion(self.texto_f.get())
            self.vista.configure(text=f"✓ {f}", foreground="#1a5")
        except ValueError:
            self.vista.configure(text="✗ función no válida", foreground="#c33")

    def funcion(self):
        return Funcion(self.texto_f.get())


if __name__ == "__main__":
    App().mainloop()
