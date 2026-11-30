"""Coste cuadrático: ``agrupar`` debe costar ~lineal y dar lo mismo que antes."""
from __future__ import annotations

import random
import time
from statistics import median

import pytest

from legereocr.relaciones import bloques as B
from legereocr.relaciones.bloques import agrupar
from legereocr.relaciones.campos import detectar_campos
from legereocr.tipos import Linea


def _l(texto, x0, y0, x1, y1, orden=-1):
    return Linea(texto=texto, caja=(x0, y0, x1, y1), confianza=0.9, palabras=[], orden=orden)


# ---- versión VIEJA (referencia, copiada de la versión anterior) ----
def _agrupar_lineas_vieja(lineas, alto_linea):
    grupos = [[lineas[0]]]
    for linea in lineas[1:]:
        if _se_une_vieja(grupos[-1], linea, alto_linea):
            grupos[-1].append(linea)
        else:
            grupos.append([linea])
    return grupos


def _se_une_vieja(bloque, linea, alto_linea):
    alto, cy = B._alto, B._centro_y
    previa = bloque[-1]
    altos = [alto(ln) for ln in bloque]
    alto_local = median(altos + [alto(linea)])
    if alto_local <= 0:
        return False
    alto_par = max(alto(previa), alto(linea))
    misma_fila = abs(cy(linea) - cy(previa)) <= B._TOLERANCIA_FILA * alto_par
    mediana_bloque = median(altos)
    ratio = max(alto(linea), mediana_bloque) / max(min(alto(linea), mediana_bloque), 1e-6)
    if ratio > B.RATIO_ALTURA and not (
            misma_fila and B._token_corto_bajo(linea, mediana_bloque)
            and mediana_bloque <= B.FACTOR_ALTURA_TITULO * alto_linea):
        return False
    if misma_fila:
        return True
    y1_fila = max(ln.caja[3] for ln in bloque
                  if abs(cy(ln) - cy(previa)) <= B._TOLERANCIA_FILA * alto_par)
    hueco = linea.caja[1] - y1_fila
    if hueco < -B._TOLERANCIA_SOLAPE * alto_local or hueco >= B.FACTOR_HUECO * alto_local:
        return False
    x0 = min(ln.caja[0] for ln in bloque)
    x1 = max(ln.caja[2] for ln in bloque)
    return min(x1, linea.caja[2]) - max(x0, linea.caja[0]) > 0


def _pagina_aleatoria(rng, n):
    paso = rng.choice([1, 2, 5, 10])      # rejilla gruesa: muchos empates
    lineas = []
    for i in range(n):
        x0 = rng.randrange(0, 20) * paso * 3
        y0 = rng.randrange(0, 40) * paso
        ancho = rng.randrange(1, 15) * paso * 2
        alto = rng.choice([8, 10, 10, 12, 15, 20]) * rng.choice([1, 1, 1, 0.5])
        orden = i if rng.random() < 0.7 else -1
        lineas.append(_l(rng.choice(["a", "Total:", "1.", "x y z", "Campo: valor"]),
                         x0, y0, x0 + ancho, y0 + alto, orden))
    if rng.random() < 0.5:
        for i, ln in enumerate(lineas):
            ln.orden = i
    return lineas


def test_agrupar_igual_que_la_version_vieja_en_miles_de_paginas():
    rng = random.Random(202600000926)
    for _ in range(3000):
        lineas = _pagina_aleatoria(rng, rng.randrange(1, 60))
        utiles = [ln for ln in B._en_orden_lectura(lineas)
                  if ln.texto.strip() and B._caja_real(ln.caja)]
        if not utiles:
            continue
        alto = median(B._alto(ln) for ln in utiles)
        vieja = _agrupar_lineas_vieja(utiles, alto)
        nueva = B._agrupar_lineas(utiles, alto)
        assert [[id(x) for x in g] for g in nueva] == [[id(x) for x in g] for g in vieja]


def test_agrupar_una_columna_densa_no_es_cuadratico():
    def medir(n):
        lineas = [_l(f"linea {i}", 50, 10 + i * 22, 400, 28 + i * 22, i) for i in range(n)]
        t = time.perf_counter()
        b = agrupar(lineas, 600, 100000)
        d = time.perf_counter() - t
        assert len(b) == 1 and len(b[0].lineas) == n
        return d
    medir(500)
    t1 = min(medir(2000) for _ in range(2))
    t2 = min(medir(8000) for _ in range(2))
    # lineal: x4; cuadrático: x16
    assert t2 < 8 * max(t1, 0.01)


def test_detectar_campos_formulario_largo_no_es_cuadratico():
    def medir(n):
        lineas = []
        for i in range(n):
            y = 10 + (i // 2) * 40
            lineas.append(_l(f"Etiq {i}:", 50, y, 150, y + 18, i) if i % 2 == 0
                          else _l(f"valor {i}", 200, y, 400, y + 18, i))
        t = time.perf_counter()
        campos = detectar_campos(lineas)
        d = time.perf_counter() - t
        assert len(campos) == n // 2
        return d
    medir(500)
    t1 = min(medir(2000) for _ in range(2))
    t2 = min(medir(8000) for _ in range(2))
    assert t2 < 8 * max(t1, 0.01)


# ---- aritmética de tablas: relaciones de suma ----
from decimal import Decimal  # noqa: E402
from types import SimpleNamespace  # noqa: E402

from legereocr.tablas import aritmetica as A  # noqa: E402


def _relaciones_viejas(tabla):
    """Copia de ``relaciones_de_tabla`` de la versión anterior (recorre todo ``j``)."""
    relaciones = []
    encabezados = tabla.encabezados or []
    for col, valores in A._columnas_numericas(tabla).items():
        n = len(valores)
        acumulado = [Decimal(0)]
        fraccionarios = [0]
        for _, v in valores:
            acumulado.append(acumulado[-1] + v)
            fraccionarios.append(fraccionarios[-1] + (v != v.to_integral_value()))
        for i in range(A._MIN_SUMANDOS, n):
            fila_total, objetivo = valores[i]
            objetivo_fraccion = objetivo != objetivo.to_integral_value()
            for j in range(0, i - A._MIN_SUMANDOS + 1):
                if not A._significativa(objetivo, i - j,
                                        objetivo_fraccion or fraccionarios[i] > fraccionarios[j]):
                    continue
                if A._cuadra(acumulado[i] - acumulado[j], objetivo):
                    relaciones.append({
                        "tipo": "total_columna",
                        "columna": (encabezados[col] if col < len(encabezados) else f"col_{col + 1}"),
                        "fila": fila_total, "valor": str(objetivo),
                        "sumandos_filas": [f for f, _ in valores[j:i]]})
                    break
    return relaciones


def _tabla_aleatoria(rng):
    n = rng.randrange(3, 40)
    ncol = rng.randrange(1, 3)
    cel = []
    previos = [[] for _ in range(ncol)]
    for f in range(n):
        for c in range(ncol):
            r = rng.random()
            if previos[c] and r < 0.2:       # un total plantado (suma de las k anteriores)
                k = rng.randrange(2, len(previos[c]) + 1) if len(previos[c]) >= 2 else 0
                v = sum(previos[c][-k:]) if k else Decimal(0)
                if rng.random() < 0.2:
                    v += Decimal("0.01") * rng.choice([-2, -1, 1, 2])
            elif r < 0.5:
                v = Decimal(rng.choice([0, 1, 2, 5, 10, 100, 1000, 2500, -500])) + Decimal(rng.choice([0, 0, "0.5", "0.25"]))
            else:
                v = Decimal(rng.randrange(-2000, 90000)) / rng.choice([1, 1, 100])
            previos[c].append(v)
            cel.append(SimpleNamespace(fila=f, columna=c, texto=f"{v:.2f}", es_encabezado=False))
    return SimpleNamespace(celdas=cel, encabezados=["a", "b"])


def test_relaciones_de_tabla_igual_que_la_version_vieja_en_miles_de_tablas():
    rng = random.Random(202600000926)
    con_relacion = 0
    for _ in range(4000):
        t = _tabla_aleatoria(rng)
        nueva = A.relaciones_de_tabla(t)
        assert nueva == _relaciones_viejas(t)
        con_relacion += bool(nueva)
    assert con_relacion > 200       # la propiedad no es vacua


def test_relaciones_de_tabla_no_es_cuadratica():
    def medir(n):
        rng = random.Random(7)
        cel = [SimpleNamespace(fila=i, columna=0, texto=f"{rng.randrange(10**6, 10**8)}.{rng.randrange(100):02d}",
                               es_encabezado=False) for i in range(n)]
        t = SimpleNamespace(celdas=cel, encabezados=["v"])
        t0 = time.perf_counter()
        A.relaciones_de_tabla(t)
        return time.perf_counter() - t0
    medir(300)
    t1 = min(medir(1000) for _ in range(2))
    t2 = min(medir(4000) for _ in range(2))
    assert t2 < 8 * max(t1, 0.005)
