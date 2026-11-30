"""Recursos: tiempo y memoria con entrada hostil (todo sintético)."""

import random
import re
import time

import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name

from legereocr import ingesta
from legereocr.consenso import vlm
from legereocr.ingesta import SeguridadError


def _pdf_mosaico(ruta, paso: float, lado: float = 1.0):
    pdf = pikepdf.Pdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    celda = pdf.make_stream(b"0 0 0.5 0.5 re f")
    celda.Type, celda.PatternType, celda.PaintType, celda.TilingType = Name.Pattern, 1, 1, 1
    celda.BBox, celda.XStep, celda.YStep = Array([0, 0, lado, lado]), paso, paso
    celda.Resources = Dictionary()
    pagina = pdf.pages[0]
    pagina.Resources = Dictionary(Pattern=Dictionary(P1=celda))
    pagina.Contents = pdf.make_stream(b"/Pattern cs /P1 scn 0 0 612 792 re f")
    pdf.save(ruta)
    return ruta


def test_mosaico_de_paso_diminuto_se_rechaza_sin_pintar(tmp_path):
    """Un PDF de ~800 bytes con XStep=0.001 dejaba a pdfium pintando minutos: el costo es 1/paso²."""
    ruta = _pdf_mosaico(tmp_path / "m.pdf", 0.001)
    t0 = time.perf_counter()
    with pytest.raises(SeguridadError):
        for pagina in ingesta.iterar_paginas(str(ruta)):
            _ = pagina.imagen
    assert time.perf_counter() - t0 < 10


def test_mosaico_legitimo_sigue_pintandose(tmp_path):
    ruta = _pdf_mosaico(tmp_path / "ok.pdf", 3.0, lado=3.0)
    paginas = list(ingesta.iterar_paginas(str(ruta)))
    assert paginas[0].imagen.shape[0] > 0


def _referencia_campos(texto):
    """La versión cuadrática original, para comprobar que la lineal da lo mismo."""
    out, ocupado = [], []

    def libre(m):
        return not any(m.start() < b and a < m.end() for a, b in ocupado)

    for m in vlm.FECHA.finditer(texto):
        out.append(("fecha", m.group(), vlm._fecha_ok(m)))
        ocupado.append(m.span())
    for m in vlm.FECHA_ROTA.finditer(texto):
        if libre(m) and re.search(r"[A-Za-z]", m.group()):
            out.append(("fecha", m.group(), False))
            ocupado.append(m.span())
    for tipo, rx in (("monto", vlm.MONTO), ("codigo", vlm.CODIGO), ("cifra", vlm.CIFRAS)):
        for m in rx.finditer(texto):
            if not libre(m):
                continue
            ocupado.append(m.span())
            out.append((tipo, m.group(), bool(vlm.MONTO_BIEN.fullmatch(m.group())) if tipo == "monto" else True))
    return out


def test_campos_criticos_igual_a_la_referencia():
    azar = random.Random(7)
    trozos = ["12/03/2020", "1 de marzo de 2021", "$1.234.567,89", "AB-1234", "202600000926", "texto", "5", "31/02/2020",
              "3 ene 2020", "x", "12-03-20"]
    for _ in range(200):
        texto = " ".join(azar.choice(trozos) for _ in range(azar.randint(1, 25)))
        assert vlm.campos_criticos(texto) == _referencia_campos(texto)


def test_campos_criticos_lineal_con_decenas_de_miles_de_fechas():
    texto = "12/03/2020 " * 20000
    t0 = time.perf_counter()
    assert len(vlm.campos_criticos(texto)) == 20000
    assert time.perf_counter() - t0 < 5


# ------------------------------------------------------------------ aritmética de tablas (cúbica y cuadrática)
from decimal import Decimal  # noqa: E402
from types import SimpleNamespace as NS  # noqa: E402

from legereocr.tablas import aritmetica as ar  # noqa: E402


def _relaciones_referencia(tabla):
    """La versión cúbica original (re-suma cada ventana)."""
    relaciones = []
    encabezados = tabla.encabezados or []
    for col, valores in ar._columnas_numericas(tabla).items():
        n = len(valores)
        for i in range(ar._MIN_SUMANDOS, n):
            fila_total, objetivo = valores[i]
            for j in range(0, i - ar._MIN_SUMANDOS + 1):
                ventana = [v for _, v in valores[j:i]]
                if not ar._significativa(objetivo, i - j, ar._con_decimales(ventana + [objetivo])):
                    continue
                if ar._cuadra(sum(ventana), objetivo):
                    relaciones.append({"tipo": "total_columna",
                                       "columna": encabezados[col] if col < len(encabezados) else f"col_{col + 1}",
                                       "fila": fila_total, "valor": str(objetivo),
                                       "sumandos_filas": [f for f, _ in valores[j:i]]})
                    break
    return relaciones


def _tabla(azar, filas, columnas, entero=False):
    celdas = []
    for f in range(filas):
        for c in range(columnas):
            if azar.random() < 0.1:
                texto = "texto"
            elif entero:
                texto = str(azar.choice([1, 2, 3, 5, 10, 1000, 2000, 3000]))
            else:
                texto = f"{azar.choice([100, 250, 1000, 1250, 2250, 3500])},{azar.choice([0, 50])}"
            celdas.append(NS(fila=f, columna=c, texto=texto, es_encabezado=False))
    return NS(celdas=celdas, encabezados=[f"c{c}" for c in range(columnas)], verificacion={})


@pytest.mark.parametrize("semilla", range(40))
def test_relaciones_de_tabla_igual_a_la_cubica(semilla):
    azar = random.Random(semilla)
    tabla = _tabla(azar, azar.randint(3, 25), azar.randint(1, 3), entero=semilla % 2 == 0)
    assert ar.relaciones_de_tabla(tabla) == _relaciones_referencia(tabla)


def test_relaciones_de_tabla_larga_no_es_cubica():
    azar = random.Random(1)
    tabla = _tabla(azar, 1200, 3)
    t0 = time.perf_counter()
    ar.relaciones_de_tabla(tabla)
    assert time.perf_counter() - t0 < 10        # la cúbica: ~100 s


def _entre_tablas_referencia(paginas_tablas):
    entradas = [(p, i, t) for p, ts in paginas_tablas for i, t in enumerate(ts or [])]
    relaciones = []
    for pagina, i, tabla in entradas:
        for celda in tabla.celdas:
            if celda.es_encabezado:
                continue
            parseo = ar.numero_de(celda.texto)
            if parseo is None or parseo[1] or parseo[0] == 0:
                continue
            valor = parseo[0]
            for pagina_o, j, otra in entradas:
                if (pagina_o, j) == (pagina, i):
                    continue
                for nombre, suma, n, deci in ar._sumas_de_columnas(otra):
                    if not ar._significativa(valor, n, deci or ar._con_decimales([valor])):
                        continue
                    if ar._cuadra(suma, valor):
                        relaciones.append({"tipo": "total_entre_tablas", "pagina": pagina, "tabla": i,
                                           "fila": celda.fila, "columna": celda.columna, "valor": str(valor),
                                           "suma_de": {"pagina": pagina_o, "tabla": j, "columna": nombre,
                                                       "sumandos": n}})
    return relaciones


@pytest.mark.parametrize("semilla", range(20))
def test_total_entre_tablas_igual_a_la_referencia(semilla):
    azar = random.Random(100 + semilla)
    documento = [(p, [_tabla(azar, azar.randint(2, 6), azar.randint(1, 3), entero=semilla % 2 == 0)
                      for _ in range(azar.randint(1, 3))]) for p in range(azar.randint(2, 6))]
    esperado = _entre_tablas_referencia(documento)
    assert ar.relacionar_documento(documento) == esperado


def test_total_entre_tablas_con_muchas_tablas_no_es_cuadratico():
    azar = random.Random(2)
    documento = [(p, [_tabla(azar, 30, 3)]) for p in range(150)]
    t0 = time.perf_counter()
    ar.relacionar_documento(documento)
    assert time.perf_counter() - t0 < 10        # antes: 50 tablas = 29 s


def test_total_de_columna_se_sigue_detectando():
    celdas = [NS(fila=f, columna=0, texto=t, es_encabezado=False)
              for f, t in enumerate(["1.000", "2.000", "3.000", "6.000", "9.000"])]
    tabla = NS(celdas=celdas, encabezados=["monto"], verificacion={})
    relaciones = ar.relaciones_de_tabla(tabla)
    assert relaciones == _relaciones_referencia(tabla)
    assert [r["fila"] for r in relaciones] == [2, 3, 4]
    assert relaciones[1]["sumandos_filas"] == [0, 1, 2]
