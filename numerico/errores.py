"""Teoría del error y sistemas numéricos: errores, aritmética de k dígitos y binarios."""
import struct
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal, localcontext
from fractions import Fraction


def error_absoluto(p, p_aprox):
    return abs(p - p_aprox)


def error_relativo(p, p_aprox):
    if p == 0:
        raise ValueError("El error relativo no está definido cuando el valor real es 0.")
    return abs(p - p_aprox) / abs(p)


def k_digitos(valor, k, modo="redondeo"):
    """Aritmética de k dígitos significativos por redondeo o por corte (truncamiento)."""
    if k < 1:
        raise ValueError("k debe ser al menos 1.")
    if valor == 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 60
        d = Decimal(repr(float(valor)))
        cuanto = Decimal(1).scaleb(d.adjusted() - k + 1)
        regla = ROUND_HALF_UP if modo == "redondeo" else ROUND_DOWN
        return float(d.quantize(cuanto, rounding=regla))


def notacion_normalizada(valor, k):
    """Texto de la forma ±0.d1d2...dk × 10^n."""
    if valor == 0:
        return "0"
    d = Decimal(repr(float(valor)))
    signo = "-" if d < 0 else ""
    d = abs(d)
    n = d.adjusted() + 1
    mant = d.scaleb(-n)
    texto = f"{mant:.{k}f}"
    return f"{signo}{texto} × 10^{n}"


def _leer_fraccion(texto):
    texto = texto.strip().replace(",", ".")
    try:
        return Fraction(texto)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"«{texto}» no es un número decimal válido (ej.: 12.375 o 1/3).") from exc


def decimal_a_binario(texto, max_bits=60):
    """Convierte un decimal exacto a binario.

    Devuelve (resultado, pasos_entera, pasos_fraccion). Si la parte fraccionaria es periódica,
    el periodo va entre paréntesis, p. ej. 0.1 -> 0.0(0011).
    """
    q = _leer_fraccion(texto)
    signo = "-" if q < 0 else ""
    q = abs(q)
    entera = q.numerator // q.denominator
    frac = q - entera

    pasos_entera = []
    n = entera
    if n == 0:
        pasos_entera.append((0, 0, 0))
    while n > 0:
        pasos_entera.append((n, n // 2, n % 2))
        n //= 2
    bin_entera = bin(entera)[2:]

    pasos_frac = []
    bits = []
    vistos = {}
    periodo_desde = None
    while frac != 0 and len(bits) < max_bits:
        if frac in vistos:
            periodo_desde = vistos[frac]
            break
        vistos[frac] = len(bits)
        doble = frac * 2
        bit = int(doble >= 1)
        pasos_frac.append((frac, doble, bit))
        bits.append(str(bit))
        frac = doble - bit

    if not bits:
        resultado = bin_entera
    elif periodo_desde is not None:
        resultado = f"{bin_entera}.{''.join(bits[:periodo_desde])}({''.join(bits[periodo_desde:])})"
    else:
        resultado = f"{bin_entera}.{''.join(bits)}"
        if frac != 0:
            resultado += "…"
    return signo + resultado, pasos_entera, pasos_frac


def binario_a_decimal(texto):
    """Convierte un binario como 101.011 (con signo opcional) a Fraction exacta."""
    t = texto.strip().replace(",", ".")
    signo = -1 if t.startswith("-") else 1
    t = t.lstrip("+-")
    if not t or t.count(".") > 1 or any(c not in "01." for c in t):
        raise ValueError(f"«{texto}» no es un número binario válido (solo 0, 1 y un punto).")
    entera, _, frac = t.partition(".")
    valor = Fraction(int(entera, 2) if entera else 0)
    for i, c in enumerate(frac, start=1):
        if c == "1":
            valor += Fraction(1, 2**i)
    return signo * valor


def flotante_64(valor):
    """Representación IEEE 754 de doble precisión (64 bits): s | c (11 bits) | f (52 bits)."""
    bits = format(struct.unpack(">Q", struct.pack(">d", float(valor)))[0], "064b")
    s, c, f = bits[0], bits[1:12], bits[12:]
    return s, c, f


def desde_flotante_64(bits):
    """Valor decimal de una cadena de 64 bits: (-1)^s · 2^(c-1023) · (1 + f)."""
    b = bits.replace(" ", "")
    if len(b) != 64 or any(ch not in "01" for ch in b):
        raise ValueError("Escriba exactamente 64 bits (0 y 1); los espacios se ignoran.")
    s, c, f = b[0], b[1:12], b[12:]
    valor = struct.unpack(">d", struct.pack(">Q", int(b, 2)))[0]
    return valor, int(s), int(c, 2), f
