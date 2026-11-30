"""Reconstrucción estructural de tablas desde líneas + export a Word (.docx).

Sintético: se dibuja una tabla con OpenCV y se colocan palabras en las celdas;
se verifica que ``construir_tablas`` recupera la rejilla y reparte el texto, y
que ``documento_a_word`` produce un .docx con una tabla nativa.
"""
from __future__ import annotations

import numpy as np
import pytest

from legereocr.salidas.estructura_tabla import construir_tablas, detectar_celdas
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion


def _imagen_con_tabla():
    """Imagen 900x1200 con una tabla 2filas×3columnas dibujada (líneas negras)."""
    import cv2

    img = np.full((900, 1200, 3), 255, np.uint8)
    x0, y0, x1, y1 = 100, 200, 1100, 600        # tabla grande (> 2% area)
    xs = [100, 433, 766, 1100]
    ys = [200, 400, 600]
    for x in xs:
        cv2.line(img, (x, y0), (x, y1), (0, 0, 0), 3)
    for y in ys:
        cv2.line(img, (x0, y), (x1, y), (0, 0, 0), 3)
    return img, xs, ys


def _palabra(texto, caja):
    return Palabra(texto=texto, caja=caja, confianza=0.95)


def _palabras_en_celdas(xs, ys):
    """Una palabra centrada en cada celda con su texto = 'r{f}c{c}'."""
    palabras = []
    for f in range(len(ys) - 1):
        for c in range(len(xs) - 1):
            cx = (xs[c] + xs[c + 1]) // 2
            cy = (ys[f] + ys[f + 1]) // 2
            palabras.append(_palabra(f"r{f}c{c}", (cx - 30, cy - 12, cx + 30, cy + 12)))
    return palabras


def test_detectar_celdas_encuentra_la_rejilla():
    img, xs, ys = _imagen_con_tabla()
    celdas = detectar_celdas(img)
    # 2 filas × 3 columnas = 6 celdas (± alguna por el grosor de las líneas)
    assert len(celdas) >= 6


def test_construir_tablas_rejilla_y_texto_en_celdas():
    img, xs, ys = _imagen_con_tabla()
    palabras = _palabras_en_celdas(xs, ys)
    tablas = construir_tablas(img, palabras)
    assert len(tablas) == 1
    t = tablas[0]
    assert t.n_filas == 2 and t.n_columnas == 3
    # cada celda recuperó su palabra en la posición lógica correcta
    por_pos = {(c.fila, c.columna): c.texto() for c in t.celdas}
    assert por_pos.get((0, 0)) == "r0c0"
    assert por_pos.get((1, 2)) == "r1c2"


def test_construir_tablas_ignora_ruido_pequeno():
    """Un recuadro minúsculo (una casilla) no es una tabla."""
    import cv2

    img = np.full((900, 1200, 3), 255, np.uint8)
    cv2.rectangle(img, (50, 50), (90, 90), (0, 0, 0), 2)     # casilla diminuta
    assert construir_tablas(img, []) == []


def test_documento_a_word_genera_tabla_nativa(tmp_path):
    docx = pytest.importorskip("docx")

    img, xs, ys = _imagen_con_tabla()
    palabras = _palabras_en_celdas(xs, ys)
    lineas = [Linea(texto=p.texto, caja=p.caja, confianza=0.95, palabras=[p])
              for p in palabras]
    lineas.append(Linea(texto="parrafo fuera de tabla", caja=(100, 700, 900, 740),
                        confianza=0.95,
                        palabras=[_palabra("parrafo fuera de tabla",
                                           (100, 700, 900, 740))]))
    pagina = Pagina(indice=0, ancho=1200, alto=900, lineas=lineas,
                    transformacion=Transformacion(), diagnostico={}, bloques=[])
    doc = Documento(paginas=[pagina], ruta="x", version_pipeline="test")

    from legereocr.salidas.word import documento_a_word
    salida = tmp_path / "t.docx"
    documento_a_word(doc, salida, {0: img}, modelos_dir="modelos")
    leido = docx.Document(str(salida))
    assert len(leido.tables) == 1
    assert leido.tables[0].cell(0, 0).text == "r0c0"
    textos_parrafos = " ".join(p.text for p in leido.paragraphs)
    assert "parrafo fuera de tabla" in textos_parrafos


def _pagina_tabla_sin_reglas(dudosa: bool):
    """Título, tabla 3x3 SIN líneas (la del nivel 3) y TOTAL, todo en un bloque."""
    from legereocr.tablas import Celda, Tabla
    from legereocr.tipos import Bloque

    titulo = Linea(texto="REGISTRO", caja=(100, 50, 400, 90), confianza=0.95,
                   palabras=[_palabra("REGISTRO", (100, 50, 400, 90))])
    celdas, lineas_tabla = [], []
    for f in range(3):
        for c in range(3):
            caja = (100 + 300 * c, 150 + 60 * f, 350 + 300 * c, 190 + 60 * f)
            texto = f"f{f}c{c}"
            celdas.append(Celda(fila=f, columna=c, rowspan=1, colspan=1, caja=caja,
                                texto=texto, confianza=0.9, conf_estructura=0.9,
                                conf_ocr=0.95, es_encabezado=f == 0))
            lineas_tabla.append(Linea(texto=texto, caja=caja, confianza=0.95,
                                      palabras=[_palabra(texto, caja)]))
    total = Linea(texto="TOTAL 425", caja=(100, 400, 500, 440), confianza=0.95,
                  palabras=[_palabra("TOTAL 425", (100, 400, 500, 440))])
    lineas = [titulo, *lineas_tabla, total]
    pagina = Pagina(indice=0, ancho=1200, alto=900, lineas=lineas,
                    transformacion=Transformacion(), diagnostico={},
                    bloques=[Bloque(tipo="tabla", caja=(100, 50, 950, 440), lineas=lineas)])
    pagina.tablas = [Tabla(region=(90, 140, 960, 320), confianza_region=0.9, n_filas=3,
                           n_columnas=3, celdas=celdas, encabezados=["f0c0", "f0c1", "f0c2"],
                           registros=[], dudosa=dudosa)]
    return Documento(paginas=[pagina], ruta="x", version_pipeline="test")


def _cuerpo_docx(ruta):
    import docx

    cuerpo = []
    for el in docx.Document(str(ruta)).element.body.iterchildren():
        etiqueta = el.tag.split("}")[1]
        if etiqueta == "tbl":
            cuerpo.append("TABLA")
        elif etiqueta == "p":
            texto = "".join(t.text or "" for t in el.iter() if t.tag.endswith("}t"))
            if texto:
                cuerpo.append(texto)
    return cuerpo


def test_documento_a_word_tabla_sin_reglas_entra_del_nivel3(tmp_path):
    # sin rejilla de líneas el Word solo daba párrafos; ahora entra la tabla del nivel 3
    # (sin bordes) y lo que el bloque trae antes y después queda en su sitio
    docx = pytest.importorskip("docx")
    from legereocr.salidas.word import documento_a_word

    salida = tmp_path / "t.docx"
    documento_a_word(_pagina_tabla_sin_reglas(dudosa=False), salida,
                     {0: np.full((900, 1200, 3), 255, np.uint8)}, modelos_dir="modelos")

    assert _cuerpo_docx(salida) == ["REGISTRO", "TABLA", "TOTAL 425"]
    tabla = docx.Document(str(salida)).tables[0]
    assert [c.text for c in tabla.rows[2].cells] == ["f2c0", "f2c1", "f2c2"]
    assert tabla.style.name != "Table Grid"


def test_documento_a_word_quita_lo_que_xml_no_admite(tmp_path):
    # un Documento de otra fuente (VLM, armado a mano) con controles no tumba python-docx
    docx = pytest.importorskip("docx")
    from legereocr.salidas.word import documento_a_word

    doc = _pagina_tabla_sin_reglas(dudosa=False)
    pagina = doc.paginas[0]
    pagina.lineas[0].texto = "REG\x01ISTRO"
    pagina.lineas[-1].texto = "TOTAL\x00 425"
    pagina.tablas[0].celdas[6].texto = "f2\x0bc0"
    salida = tmp_path / "t.docx"
    documento_a_word(doc, salida, {0: np.full((900, 1200, 3), 255, np.uint8)},
                     modelos_dir="modelos")

    assert _cuerpo_docx(salida) == ["REGISTRO", "TABLA", "TOTAL 425"]
    tabla = docx.Document(str(salida)).tables[0]
    assert [c.text for c in tabla.rows[2].cells] == ["f2c0", "f2c1", "f2c2"]


def test_documento_a_word_tabla_dudosa_queda_como_texto(tmp_path):
    pytest.importorskip("docx")
    from legereocr.salidas.word import documento_a_word

    salida = tmp_path / "t.docx"
    documento_a_word(_pagina_tabla_sin_reglas(dudosa=True), salida,
                     {0: np.full((900, 1200, 3), 255, np.uint8)}, modelos_dir="modelos")

    cuerpo = _cuerpo_docx(salida)
    assert "TABLA" not in cuerpo
    assert "f2c1" in " ".join(cuerpo)
