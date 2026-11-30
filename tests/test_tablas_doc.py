"""``tablas_de_pagina``: única fuente de tablas para Word y Excel (imágenes sintéticas, sin modelos)."""
from __future__ import annotations

import cv2
import numpy as np

from legereocr.salidas.tablas_doc import CeldaDoc, TablaDoc, tablas_de_pagina
from legereocr.tablas import Celda, Tabla
from legereocr.tipos import Linea, Pagina, Palabra, Transformacion

ANCHO, ALTO = 1200, 900


def _papel():
    return np.full((ALTO, ANCHO, 3), 255, np.uint8)


def _rejilla(img, xs, ys, quitar_v=False, grosor=3):
    for y in ys:
        cv2.line(img, (xs[0], y), (xs[-1], y), (0, 0, 0), grosor)
    if not quitar_v:
        for x in xs:
            cv2.line(img, (x, ys[0]), (x, ys[-1]), (0, 0, 0), grosor)


def _linea(texto, caja):
    x0, y0, x1, y1 = caja
    ancho = (x1 - x0) / max(1, len(texto.split()))
    palabras = [Palabra(t, (x0 + k * ancho, y0, x0 + (k + 1) * ancho - 4, y1), 0.95)
                for k, t in enumerate(texto.split())]
    return Linea(texto, caja, 0.95, palabras)


def _pagina(lineas, tablas=None):
    p = Pagina(indice=0, ancho=ANCHO, alto=ALTO, lineas=lineas, transformacion=Transformacion())
    if tablas is not None:
        p.tablas = tablas
    return p


def _lineas_en_celdas(xs, ys, prefijo="t"):
    lineas = []
    for f in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            cx = (xs[c] + xs[c + 1]) // 2
            cy = (ys[f] + ys[f + 1]) // 2
            lineas.append(_linea(f"{prefijo}{f}{c}", (cx - 30, cy - 12, cx + 30, cy + 12)))
    return lineas


def test_tabla_reglada_con_todos_los_bordes():
    img = _papel()
    xs, ys = [100, 433, 766, 1100], [200, 400, 600]
    _rejilla(img, xs, ys)
    tablas = tablas_de_pagina(_pagina(_lineas_en_celdas(xs, ys)), img)
    assert len(tablas) == 1
    t = tablas[0]
    assert isinstance(t, TablaDoc) and t.origen == "reglas" and not t.dudosa
    assert (t.n_filas, t.n_columnas) == (2, 3)
    assert all(isinstance(c, CeldaDoc) for c in t.celdas)
    assert all(all(c.bordes.values()) for c in t.celdas)
    assert sorted(c.texto for c in t.celdas) == ["t00", "t01", "t02", "t10", "t11", "t12"]
    assert all(len(c.lineas) == 1 for c in t.celdas)


def test_tabla_de_una_fila_de_pie_se_detecta():
    img = _papel()
    xs, ys = [100, 500, 800, 1100], [700, 760]
    _rejilla(img, xs, ys)
    tablas = tablas_de_pagina(_pagina(_lineas_en_celdas(xs, ys)), img)
    assert len(tablas) == 1 and (tablas[0].n_filas, tablas[0].n_columnas) == (1, 3)


def test_recuadro_con_tabla_dentro_no_traga_las_celdas():
    img = _papel()
    cv2.rectangle(img, (60, 100), (1140, 800), (0, 0, 0), 3)          # recuadro exterior
    xs, ys = [200, 500, 800, 1000], [300, 400, 500]
    _rejilla(img, xs, ys)
    lineas = _lineas_en_celdas(xs, ys) + [_linea("texto del recuadro", (100, 130, 500, 160))]
    tablas = tablas_de_pagina(_pagina(lineas), img)
    assert len(tablas) == 1
    t = tablas[0]
    assert (t.n_filas, t.n_columnas) == (2, 3)
    assert sorted(c.texto for c in t.celdas) == ["t00", "t01", "t02", "t10", "t11", "t12"]
    assert all("recuadro" not in c.texto for c in t.celdas)


def test_bordes_solo_donde_hay_regla():
    img = _papel()
    xs, ys = [100, 433, 766, 1100], [200, 400, 600]
    _rejilla(img, xs, ys, quitar_v=True)                  # solo horizontales: sin celdas por reglas
    celdas = [Celda(f, c, 1, 1, (xs[c] + 6, ys[f] + 6, xs[c + 1] - 6, ys[f + 1] - 6), f"t{f}{c}",
                    0.9, 0.9, 0.9, es_encabezado=(f == 0))
              for f in range(2) for c in range(3)]
    n3 = Tabla(region=(100, 200, 1100, 600), confianza_region=0.9, n_filas=2, n_columnas=3,
               celdas=celdas, encabezados=[], registros=[])
    tablas = tablas_de_pagina(_pagina(_lineas_en_celdas(xs, ys), [n3]), img)
    assert len(tablas) == 1 and tablas[0].origen == "nivel3"
    sup = [c for c in tablas[0].celdas if c.fila == 0]
    assert all(c.bordes["arriba"] and c.bordes["abajo"] for c in sup)
    assert not any(c.bordes["izq"] or c.bordes["der"] for c in tablas[0].celdas)
    assert all(c.encabezado for c in sup)


def test_tabla_dudosa_se_conserva_marcada_y_sin_duplicar():
    img = _papel()
    xs, ys = [100, 433, 766, 1100], [200, 400, 600]
    _rejilla(img, xs, ys)
    celdas = [Celda(f, c, 1, 1, (xs[c], ys[f], xs[c + 1], ys[f + 1]), "x", 0.5, 0.5, 0.5)
              for f in range(2) for c in range(3)]
    misma = Tabla(region=(100, 200, 1100, 600), confianza_region=0.9, n_filas=2, n_columnas=3,
                  celdas=celdas, encabezados=[], registros=[], dudosa=True)
    otra = Tabla(region=(100, 700, 1100, 850), confianza_region=0.9, n_filas=1, n_columnas=1,
                 celdas=[Celda(0, 0, 1, 1, (100, 700, 1100, 850), "suelta", 0.5, 0.5, 0.5)],
                 encabezados=[], registros=[], dudosa=True)
    tablas = tablas_de_pagina(_pagina(_lineas_en_celdas(xs, ys), [misma, otra]), img)
    assert len(tablas) == 2                               # la repetida no se duplica
    assert tablas[0].origen == "reglas" and tablas[0].dudosa      # marcada, no tirada
    assert tablas[1].origen == "nivel3" and tablas[1].dudosa


def test_texto_girado_se_marca_vertical():
    img = _papel()
    xs, ys = [100, 200, 600, 1100], [200, 500]
    _rejilla(img, xs, ys)
    lineas = [_linea("VERTICAL", (130, 220, 170, 480)), _linea("normal", (300, 330, 420, 360)),
              _linea("otro", (800, 330, 900, 360))]
    t = tablas_de_pagina(_pagina(lineas), img)[0]
    por_col = {c.columna: c for c in t.celdas}
    assert por_col[0].vertical and not por_col[1].vertical


def test_sin_imagen_ni_tablas_devuelve_vacio():
    assert tablas_de_pagina(_pagina([_linea("hola", (10, 10, 60, 30))]), None) == []


def _palabras_en(y, trozos):
    """Una línea OCR por trozo: ``(texto, x0, x1)`` en la fila ``y`` (alto 30)."""
    return [_linea(t, (x0, y, x1, y + 30)) for t, x0, x1 in trozos]


def test_nivel3_con_columna_corrida_se_rehace_desde_el_texto():
    # Encabezado alineado a la izquierda y números a la derecha: el nivel 3 trae 5 columnas con una vacía.
    filas = [
        (100, [("Concepto", 100, 260), ("Cantidad", 400, 560), ("Valor total", 800, 960)]),
        (140, [("Papel carta", 100, 280), ("10", 500, 540), ("$ 150.000", 860, 1000)]),
        (180, [("Tinta negra", 100, 280), ("4", 510, 540), ("$ 359.600", 860, 1000)]),
        (220, [("TOTAL", 100, 200), ("$ 509.600", 860, 1000)]),
    ]
    lineas = [ln for y, t in filas for ln in _palabras_en(y, t)]
    ys = [95, 135, 175, 215, 255]
    cols = [(100, 380), (390, 600), (620, 800), (810, 1000), (1000, 1010)]
    celdas = [Celda(f, c, 1, 1, (cols[c][0], ys[f], cols[c][1], ys[f + 1]), "", 0.5, 0.5, 0.5)
              for f in range(4) for c in range(5)]
    n3 = Tabla(region=(90, 90, 1010, 255), confianza_region=0.9, n_filas=4, n_columnas=5,
               celdas=celdas, encabezados=[], registros=[])
    tablas = tablas_de_pagina(_pagina(lineas, [n3]), None)
    assert len(tablas) == 1 and (tablas[0].n_filas, tablas[0].n_columnas) == (4, 3)
    texto = {(c.fila, c.columna): c.texto for c in tablas[0].celdas}
    assert texto[(0, 1)] == "Cantidad" and texto[(1, 1)] == "10" and texto[(2, 2)] == "$ 359.600"
    assert texto[(3, 2)] == "$ 509.600" and texto[(3, 1)] == ""


def _pal(texto, y, x0=120, x1=300):
    return Palabra(texto, (x0, y - 15, x1, y + 15), 0.9)


def test_celda_de_dos_filas_con_resto_de_regla_se_parte():
    from legereocr.salidas.estructura_tabla import CeldaVisual, _partir_filas_fundidas

    ys = [100.0, 200.0, 300.0]
    celda = CeldaVisual(caja=(100, 100, 600, 300), fila=0, columna=1, rowspan=2,
                        palabras=[_pal("uno", 150), _pal("dos", 250)])
    con_resto = np.zeros((400, 700), np.uint8)
    con_resto[199:202, 100:500] = 255                       # regla casi completa
    assert len(_partir_filas_fundidas([celda], ys, con_resto)) == 2
    sin_resto = np.zeros((400, 700), np.uint8)              # celda fundida de verdad
    assert len(_partir_filas_fundidas([celda], ys, sin_resto)) == 1


def test_celda_con_dos_lineas_en_un_solo_renglon_de_fila_no_se_parte():
    from legereocr.salidas.estructura_tabla import CeldaVisual, _partir_filas_fundidas

    ys = [100.0, 200.0, 300.0]
    celda = CeldaVisual(caja=(100, 100, 600, 300), fila=0, columna=0, rowspan=2,
                        palabras=[_pal("a", 130), _pal("b", 160), _pal("c", 250)])
    tinta = np.full((400, 700), 255, np.uint8)
    assert len(_partir_filas_fundidas([celda], ys, tinta)) == 1


def test_filas_finales_de_ancho_completo_se_sueltan():
    from legereocr.salidas.estructura_tabla import CeldaVisual, _sin_cola_ancha

    ys = [0.0, 50.0, 100.0, 150.0, 200.0, 250.0]
    celdas = [CeldaVisual(caja=(0, ys[f], 100, ys[f + 1]), fila=f, columna=c)
              for f in range(3) for c in range(2)]
    celdas += [CeldaVisual(caja=(0, 150, 200, 200), fila=3, columna=0, colspan=2),
               CeldaVisual(caja=(0, 200, 200, 250), fila=4, columna=0, colspan=2)]
    nuevas, nys = _sin_cola_ancha(celdas, ys, 2)
    assert len(nuevas) == 6 and nys == ys[:4]


def test_giro_residual_de_las_reglas_se_mide_y_se_corrige():
    from legereocr.salidas.estructura_tabla import angulo_reglas, construir_tablas

    img = _papel()
    xs, ys = [100, 433, 766, 1100], [200, 330, 460, 590]
    _rejilla(img, xs, ys)
    m = cv2.getRotationMatrix2D((ANCHO / 2, ALTO / 2), 0.8, 1.0)
    img = cv2.warpAffine(img, m, (ANCHO, ALTO), borderValue=(255, 255, 255))
    assert abs(angulo_reglas(img) + 0.8) < 0.25          # el que lo endereza
    assert angulo_reglas(_papel()) == 0.0
    palabras = [p for ln in _lineas_en_celdas(xs, ys) for p in ln.palabras]
    tv = construir_tablas(img, palabras)
    assert len(tv) == 1 and (tv[0].n_filas, tv[0].n_columnas) == (3, 3) and tv[0].giro
    assert all(len(c.palabras) == 1 for c in tv[0].celdas)


def test_linea_sin_palabras_conserva_su_texto_en_la_celda():
    img = _papel()
    xs, ys = [100, 433, 766, 1100], [200, 400, 600]
    _rejilla(img, xs, ys)
    lineas = _lineas_en_celdas(xs, ys)
    lineas[0] = Linea("Sur", (120, 220, 200, 380), 0.9, [])          # solo el texto de la línea
    tablas = tablas_de_pagina(_pagina(lineas), img)
    assert any(c.texto == "Sur" for c in tablas[0].celdas)


def _banda(palabras):
    from legereocr.salidas.estructura_tabla import CeldaVisual

    xs = [100.0, 300.0, 500.0, 700.0]
    ys = [100.0, 130.0, 700.0]
    cab = CeldaVisual(caja=(100, 100, 700, 130), fila=0, columna=0, colspan=3, palabras=[])
    cuerpo = CeldaVisual(caja=(100, 130, 700, 700), fila=1, columna=0, colspan=3, palabras=palabras)
    return [cab, cuerpo], ys, xs


def test_cuerpo_de_tres_reglas_se_parte_en_una_fila_por_renglon():
    from legereocr.salidas.estructura_tabla import _partir_bandas_sin_reglas

    pals = [_pal(f"c{c}f{f}", 160 + 60 * f, 110 + 200 * c, 170 + 200 * c) for f in range(6) for c in range(3)]
    celdas, ys, xs = _banda(pals)
    celdas, ys = _partir_bandas_sin_reglas(celdas, ys, xs)
    assert len(ys) - 1 == 7 and {c.fila for c in celdas} == set(range(7))
    assert sorted((c.fila, c.columna) for c in celdas if c.fila) == [(f, k) for f in range(1, 7) for k in range(3)]
    assert all(len(c.palabras) == 1 for c in celdas if c.fila)


def test_celda_que_envuelve_en_una_columna_no_parte_la_banda():
    from legereocr.salidas.estructura_tabla import _partir_bandas_sin_reglas

    pals = [_pal("a", 160, 110, 170), _pal("b", 160, 310, 370), _pal("c", 160, 510, 570),
            _pal("a2", 200, 110, 170)]                      # solo la columna 0 envuelve a un segundo renglon
    pals += [_pal("a3", 260, 110, 170), _pal("b3", 260, 310, 370), _pal("c3", 260, 510, 570)]
    celdas, ys, xs = _banda(pals)
    n = len(celdas)
    celdas, ys = _partir_bandas_sin_reglas(celdas, ys, xs)
    assert len(ys) - 1 == 3 and len(celdas) == n + 5    # 2 filas de cuerpo (la que envuelve + la siguiente), no 3
    assert [len(c.palabras) for c in celdas if (c.fila, c.columna) == (1, 0)] == [2]


def test_parrafo_en_celda_ancha_no_se_parte():
    from legereocr.salidas.estructura_tabla import _partir_bandas_sin_reglas

    pals = [_pal(f"p{i}{j}", 160 + 45 * i, 110 + 100 * j, 200 + 100 * j) for i in range(4) for j in range(6)]
    celdas, ys, xs = _banda(pals)
    celdas, ys = _partir_bandas_sin_reglas(celdas, ys, xs)
    assert len(ys) - 1 == 2 and len(celdas) == 2


def test_celda_sombreada_lleva_su_fondo_y_el_papel_blanco_no():
    from legereocr.salidas.tablas_doc import _medir_fondos

    img = np.full((400, 600, 3), 255, np.uint8)
    img[100:160, 50:300] = (200, 190, 235)                  # BGR rosado
    cv2.putText(img, "texto", (70, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    rosa = CeldaDoc(fila=0, columna=0, caja=(50, 100, 300, 160))
    blanca = CeldaDoc(fila=1, columna=0, caja=(50, 200, 300, 260))
    oscura = CeldaDoc(fila=2, columna=0, caja=(320, 100, 560, 160))
    img[100:160, 320:560] = (60, 50, 50)
    _medir_fondos([TablaDoc(caja=(50, 100, 560, 260), n_filas=3, n_columnas=2, celdas=[rosa, blanca, oscura])], img)
    assert rosa.fondo == "EBBEC8" and blanca.fondo == "" and oscura.fondo == ""


def test_word_escribe_el_relleno_de_la_celda():
    import io
    from docx import Document
    from legereocr.salidas.word_tablas import agregar_tabla

    c = CeldaDoc(fila=0, columna=0, caja=(0, 0, 100, 40), fondo="EBBEC8")
    t = TablaDoc(caja=(0, 0, 100, 40), n_filas=1, n_columnas=1, celdas=[c])
    doc = Document()
    agregar_tabla(doc, t, esc=0.5, ancho_max_pt=400)
    buf = io.BytesIO(); doc.save(buf)
    assert 'w:fill="EBBEC8"' in Document(io.BytesIO(buf.getvalue())).element.xml


def test_rejilla_de_bandas_firme_no_es_dudosa_en_el_consenso():
    from legereocr.tablas.consenso import _banda_virtual_firme

    class _Tv:
        bandas_virtuales = False
        celdas = []
        caja = (0, 0, 10, 10)
    assert _banda_virtual_firme(_Tv(), [object()]) is False
