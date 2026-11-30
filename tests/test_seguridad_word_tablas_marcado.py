"""Auditoría de seguridad: tablas de Word, marcado de Markdown, hOCR/ALTO y enlaces.

Cada prueba de ataque falla con el código anterior y pasa con el arreglo; las de uso legítimo muestran que la salida
normal no cambia. 
"""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import pytest

from legereocr.tipos import Bloque, Documento, Linea, Pagina, Palabra, Transformacion

docx = pytest.importorskip("docx")

from legereocr.salidas import tablas_doc as td  # noqa: E402
from legereocr.salidas.word_tablas import agregar_tabla  # noqa: E402


def _tabla(filas: int, cols: int, spans: list[tuple[int, int, int, int]] = ()) -> td.TablaDoc:
    """Rejilla ``filas`` x ``cols`` con una celda por posición libre y las fusiones ``(fila, col, rowspan, colspan)``."""
    tapadas, celdas = set(), []
    por_inicio = {(f, c): (rs, cs) for f, c, rs, cs in spans}
    for f, c, rs, cs in spans:
        tapadas |= {(i, j) for i in range(f, f + rs) for j in range(c, c + cs)} - {(f, c)}
    for i in range(filas):
        for j in range(cols):
            if (i, j) in tapadas:
                continue
            rs, cs = por_inicio.get((i, j), (1, 1))
            caja = (j * 20.0, i * 20.0, (j + cs) * 20.0 - 1, (i + rs) * 20.0 - 1)
            texto = f"f{i}c{j}"
            ln = Linea(texto, caja, 0.9, [Palabra(texto, caja, 0.9)])
            celdas.append(td.CeldaDoc(fila=i, columna=j, rowspan=rs, colspan=cs, caja=caja, texto=texto, lineas=[ln],
                                      vertical=(i + j) % 7 == 0))
    return td.TablaDoc(caja=(0, 0, cols * 20.0, filas * 20.0), n_filas=filas, n_columnas=cols, celdas=celdas,
                       fronteras_x=[j * 20.0 for j in range(cols + 1)], fronteras_y=[i * 20.0 for i in range(filas + 1)])


# ------------------------------------------------------------------------------------------- D-1 Word de tablas

def test_word_tabla_grande_no_es_cuadratica():
    """D-1: ``Table.cell`` recorre la tabla entera en cada llamada; con una por celda, 900 celdas costaban 37 s y una
    rejilla rulada de 200 x 200 (que el detector de reglas no acota), horas. 1600 celdas deben salir en segundos."""
    t = _tabla(40, 40)
    d = docx.Document()
    t0 = time.perf_counter()
    agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0)
    assert time.perf_counter() - t0 < 15.0
    tabla = d.tables[0]
    assert tabla.cell(39, 39).text == "f39c39" and tabla.cell(0, 0).text == "f0c0"


def test_word_tabla_con_fusiones_igual_que_python_docx():
    """Uso legítimo: cada texto cae en la celda que ``Table.cell`` da para su posición y las fusiones (también una que
    crece sobre otra ya hecha) quedan como antes."""
    spans = [(0, 0, 1, 3), (1, 0, 2, 1), (2, 2, 2, 2), (5, 1, 1, 2)]
    t = _tabla(6, 5, spans)
    d = docx.Document()
    agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0)
    tabla = d.tables[0]
    for f, c, rs, cs in spans:
        assert tabla.cell(f, c)._tc is tabla.cell(f + rs - 1, c + cs - 1)._tc
        assert tabla.cell(f, c).text == f"f{f}c{c}"
    for celda in t.celdas:
        assert celda.texto in tabla.cell(celda.fila, celda.columna).text
    tcs = [tabla.cell(i, j)._tc for i in range(6) for j in range(5)]      # la lista mantiene vivos los proxies de lxml
    assert len({id(tc) for tc in tcs}) == 6 * 5 - sum(rs * cs - 1 for *_, rs, cs in spans)


def test_word_tabla_fusion_que_crece_sobre_otra():
    """Una fusión pedida que toca una vertical previa crece hasta cubrirla (python-docx): la rejilla mantenida a mano
    debe apuntar a la celda fundida en TODA su extensión, no solo en el rectángulo pedido."""
    t = _tabla(3, 3, [(0, 0, 2, 1)])
    t.celdas.append(td.CeldaDoc(fila=1, columna=0, colspan=2, caja=(0, 20, 39, 39), texto="crece",
                                lineas=[Linea("crece", (0, 20, 39, 39), 0.9, [Palabra("crece", (0, 20, 39, 39), 0.9)])]))
    d = docx.Document()
    agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0)
    tabla = d.tables[0]
    assert tabla.cell(0, 0)._tc is tabla.cell(1, 1)._tc is tabla.cell(0, 1)._tc
    assert "crece" in tabla.cell(0, 1).text


# ------------------------------------------------------------------------------- cobertura sin hallazgo (salidas)

_HOSTIL = ["<script>alert(1)</script>", "[click](javascript:alert(1))", "\\[x](javascript:alert(1))",
           "<img src=x onerror=alert(1)>", "![i](http://evil.example/x.png)", "\x01\x0b\x1f\ufffe ctrl",
           "\u202eRLO fdp.exe", "]]> <!-- --> &amp;", "javascript:alert(1)", "\\\\attacker\\share\\x",
           "file:///C:/Windows/win.ini", "http://evil.example/\"onmouseover=\"x", "<svg/onload=alert(1)>"]


def _doc_hostil(tmp_path):
    import cv2
    img = np.full((800, 1000, 3), 255, np.uint8)
    lineas = []
    for i, t in enumerate(_HOSTIL):
        y = 30.0 + i * 50
        caja = (40.0, y, 700.0, y + 30.0)
        lineas.append(Linea(t, caja, 0.9, [Palabra(w, (40.0 + 60 * k, y, 95.0 + 60 * k, y + 30.0), 0.9)
                                           for k, w in enumerate(t.split(" "))]))
        cv2.putText(img, "x" * 18, (40, int(y) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    pag = Pagina(0, 1000, 800, lineas, Transformacion())
    pag.bloques = [Bloque("titulo", lineas[0].caja, lineas[0:2]), Bloque("lista", lineas[2].caja, lineas[2:5]),
                   Bloque("campo_formulario", lineas[5].caja, lineas[5:7]), Bloque("parrafo", lineas[7].caja, lineas[7:])]
    ruta = tmp_path / "o.png"
    cv2.imencode(".png", img)[1].tofile(str(ruta))
    return Documento([pag], str(ruta), "x"), img


def test_markdown_titulos_y_listas_no_inyectan_marcado(tmp_path):
    from legereocr.salidas.markdown import markdown
    doc, _ = _doc_hostil(tmp_path)
    s = markdown(doc)
    assert not re.search(r"<(?!!-- p)", s)                 # solo el marcador de página propio
    assert not re.search(r"(?<!\\)\[", s)
    assert "\u202e" not in s


@pytest.mark.parametrize("formato", ["hocr", "alto"])
def test_hocr_alto_cenidos_bien_formados_y_coordenadas_finitas(tmp_path, formato):
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    doc, img = _doc_hostil(tmp_path)
    doc.paginas[0].lineas.append(Linea("rara", (float("nan"), -5.0, float("inf"), 9e9), 0.9,
                                       [Palabra("rara", (float("nan"), -5.0, float("inf"), 9e9), 0.9)]))
    s = (hocr if formato == "hocr" else alto)(doc, imagenes={0: img})
    ET.fromstring(s.encode("utf-8"))
    nums = re.findall(r'bbox ([^;"]+)|(?:HPOS|VPOS|WIDTH|HEIGHT)="([^"]*)"', s)
    valores = [float(v) for a, b in nums for v in (a or b).split()]
    assert valores and all(math.isfinite(v) and v >= 0 for v in valores)
    assert "<script" not in s and "<img" not in s and "<svg/" not in s


def test_word_enlaces_solo_web_y_correo(tmp_path):
    """Los enlaces de Word salen del texto del documento: solo ``http(s)`` y ``mailto``; nunca ``javascript:``,
    ``file:`` ni rutas UNC (fuga de credenciales NTLM al hacer clic)."""
    from legereocr.salidas.word import documento_a_word
    doc, img = _doc_hostil(tmp_path)
    salida = tmp_path / "o.docx"
    documento_a_word(doc, salida, imagenes={0: img}, modelos_dir=tmp_path / "sin_modelos")
    with zipfile.ZipFile(salida) as z:
        for n in z.namelist():
            if n.endswith((".xml", ".rels")):
                ET.fromstring(z.read(n))
        rels = z.read("word/_rels/document.xml.rels").decode("utf-8")
    externos = re.findall(r'<Relationship [^>]*TargetMode="External"[^>]*>', rels)
    destinos = [re.search(r'Target="([^"]*)"', r).group(1) for r in externos]
    assert destinos and all(d.startswith(("http://", "https://", "mailto:")) for d in destinos)
    assert not any(c in d for d in destinos for c in ('"', "<", ">", "\u202e"))


# ------------------------------------------------------------------- segunda fase (re-ataque de D-1, D-3..D-5)

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _rejilla_coherente(d) -> None:
    """Cada fila suma las columnas de la rejilla, cada celda lleva un p\u00e1rrafo y el .docx se reabre con python-docx."""
    import io
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    d2 = docx.Document(buf)
    for tbl in d2.element.body.iter(_W + "tbl"):
        g = len(tbl.findall(f"{_W}tblGrid/{_W}gridCol"))
        for tr in tbl.findall(_W + "tr"):
            suma = 0
            for tc in tr.findall(_W + "tc"):
                gs = tc.find(f"{_W}tcPr/{_W}gridSpan")
                suma += int(gs.get(_W + "val")) if gs is not None else 1
                assert tc.find(_W + "p") is not None
            assert suma == g


def _celda(f, c, rs=1, cs=1):
    caja = (c * 20.0, f * 20.0, (c + cs) * 20.0 - 1, (f + rs) * 20.0 - 1)
    texto = f"f{f}c{c}"
    return td.CeldaDoc(fila=f, columna=c, rowspan=rs, colspan=cs, caja=caja, texto=texto,
                       lineas=[Linea(texto, caja, 0.9, [Palabra(texto, caja, 0.9)])])


def _tabla_de(filas, cols, celdas):
    return td.TablaDoc(caja=(0, 0, cols * 20.0, filas * 20.0), n_filas=filas, n_columnas=cols, celdas=celdas,
                       fronteras_x=[j * 20.0 for j in range(cols + 1)], fronteras_y=[i * 20.0 for i in range(filas + 1)])


def test_word_tabla_vertical_sobre_horizontal_no_revienta():
    """Regresi\u00f3n de D-1: tras cada fusi\u00f3n le\u00eda ``tc.bottom``, y python-docx lanza ``ValueError`` (no hay ``w:tc`` en esa
    columna) si bajo la vertical queda una horizontal que empieza m\u00e1s a la izquierda. Tabla COHERENTE que el c\u00f3digo previo
    a D-1 armaba bien (5 de 1123 as\u00ed en 1500 tablas aleatorias)."""
    t = _tabla_de(3, 3, [_celda(2, 0, cs=2), _celda(0, 1, rs=2), _celda(0, 0), _celda(1, 0), _celda(0, 2),
                         _celda(1, 2), _celda(2, 2)])
    d = docx.Document()
    assert agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0) is not None
    tabla = d.tables[0]
    assert tabla.cell(0, 1)._tc is tabla.cell(1, 1)._tc and tabla.cell(2, 0)._tc is tabla.cell(2, 1)._tc
    assert tabla.cell(2, 1).text == "f2c0" and tabla.cell(1, 1).text == "f0c1"
    _rejilla_coherente(d)


def test_word_tabla_incoherente_omite_la_fusion_y_no_tumba_el_word(caplog):
    """Spans que se pisan: en L (python-docx: «requested span not rectangular», antes de tocar nada) y una vertical que
    cruza una horizontal ya hecha (``_tc_below`` lanza ``ValueError`` DESPUÉS de marcar la primera fila). La fusión
    imposible se omite sin rastro (las filas tocadas se reponen), se registra, y el resto de la tabla sale."""
    from legereocr.salidas.word_tablas import _fusion_transaccional  # noqa: F401 - existe la transacción
    en_l = _tabla_de(3, 3, [_celda(0, 0, rs=2), _celda(0, 0, cs=2)] + [_celda(i, j) for i in range(3) for j in range(3)
                                                                      if (i, j) not in ((0, 0), (1, 0))])
    cruce = _tabla_de(3, 3, [_celda(1, 0, cs=2), _celda(0, 1, rs=3), _celda(0, 0), _celda(0, 2), _celda(2, 0),
                             _celda(1, 2), _celda(2, 2)])
    for t in (en_l, cruce):
        d = docx.Document()
        caplog.clear()
        with caplog.at_level("WARNING", logger="legereocr.salidas.word_tablas"):
            r = agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0)
        assert r is not None and "1 fusiones de celdas omitidas" in caplog.text
        _rejilla_coherente(d)
        texto = " ".join(c.text for fila in d.tables[0].rows for c in fila.cells)
        assert all(c.texto in texto for c in t.celdas)
    fila0 = d.tables[0]._tbl.tr_lst[0]
    assert not [tc for tc in fila0.tc_lst if tc.vMerge is not None]       # la marca de la fusión fallida se repuso


def test_word_tabla_imposible_sale_como_parrafos(monkeypatch):
    """Si la tabla no se puede armar, sale como p\u00e1rrafos con su texto y el Word de la p\u00e1gina no revienta."""
    from legereocr.salidas import word_tablas

    def revienta(*a, **k):
        raise RuntimeError("x")

    monkeypatch.setattr(word_tablas, "_escribir_celda", revienta)
    d = docx.Document()
    assert agregar_tabla(d, _tabla(3, 2), esc=0.36, ancho_max_pt=500.0) is None
    assert not d.tables
    assert [p.text for p in d.paragraphs] == ["f0c0\tf0c1", "f1c0\tf1c1", "f2c0\tf2c1"]


def test_word_cadena_de_spans_que_se_pisan_acotada():
    """Re-ataque de D-1: cada celda de cada fila con colspan 2 pisando la siguiente (1560 fusiones que se pisan, cada una
    rehace la rejilla entera). Con el presupuesto de celdas recorridas no vuelve a lo cuadr\u00e1tico."""
    celdas = [_celda(i, j, cs=2 if j < 39 else 1) for i in range(40) for j in range(40)]
    d = docx.Document()
    t0 = time.perf_counter()
    agregar_tabla(d, _tabla_de(40, 40, celdas), esc=0.36, ancho_max_pt=500.0)
    assert time.perf_counter() - t0 < 15.0
    _rejilla_coherente(d)


def test_word_span_gigante_y_columnas_altas_acotados():
    """Re-ataque de D-1: (a) un span de toda la tabla con todas sus celdas debajo mete miles de celdas lógicas en una
    sola celda de Word, y cada una recorría los párrafos ya puestos (512 x 60: más de 5 min); (b) cada columna un span
    de toda la altura: ``merge`` de python-docx busca la fila de abajo recorriendo la tabla entera (512 x 60: 50 s)."""
    import io
    gigante = _tabla_de(128, 30, [_celda(0, 0, rs=128, cs=30)] + [_celda(i, j) for i in range(128) for j in range(30)
                                                                  if (i, j) != (0, 0)])
    columnas = _tabla_de(512, 12, [_celda(0, j, rs=512) for j in range(12)])
    for t in (gigante, columnas):
        d = docx.Document()
        t0 = time.perf_counter()
        agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0)
        assert time.perf_counter() - t0 < 15.0
        d.save(io.BytesIO())
    texto = d.tables[0].cell(511, 11).text
    assert texto == "f0c11"
    d = docx.Document()
    agregar_tabla(d, gigante, esc=0.36, ancho_max_pt=500.0)
    unica = d.tables[0].cell(127, 29).text
    assert "f0c0" in unica and "f127c29" in unica                  # las que sobran van en un párrafo, no se pierden


def test_word_cajas_no_finitas_no_abortan(tmp_path):
    """D-3: una caja NaN/inf abortaba ``documento_a_word`` (``int(nan)``). El rengl\u00f3n no finito toma la uni\u00f3n de sus
    palabras finitas, la palabra no finita se descarta, el bloque se rehace, y el documento del llamador no se toca."""
    from legereocr.salidas.word import documento_a_word
    cajas = [(math.nan, 30.0, 150.0, 50.0), (40.0, 70.0, math.inf, 90.0), (40.0, 110.0, 150.0, 130.0),
             (40.0, 150.0, 150.0, 170.0)]
    lineas = []
    for i, caja in enumerate(cajas):
        y = 30.0 + 40 * i
        lineas.append(Linea(f"renglon {i}", caja, 0.99, [Palabra("renglon", (40.0, y, 120.0, y + 20.0), 0.99),
                                                       Palabra(str(i), (130.0, y, 150.0, y + 20.0), 0.99)]))
    lineas[3].palabras[0] = Palabra("renglon", (40.0, -math.inf, 120.0, 170.0), 0.99)
    pag = Pagina(0, 1000, 800, lineas, Transformacion())
    pag.bloques = [Bloque("parrafo", (math.nan, 0.0, 10.0, 10.0), lineas[:2]), Bloque("parrafo", cajas[2], lineas[2:])]
    doc = Documento([pag], "x.png", "x")
    img = np.full((800, 1000, 3), 255, np.uint8)
    img[30:170:40, 40:150] = 0                                  # tinta: el maquetado mide los recortes de cada caja
    antes = repr(doc)
    salida = tmp_path / "o.docx"
    documento_a_word(doc, salida, imagenes={0: img}, modelos_dir=tmp_path / "sin_modelos")
    assert repr(doc) == antes
    texto = "\n".join(p.text for p in docx.Document(str(salida)).paragraphs)
    assert all(f"renglon {i}" in texto for i in range(4))


def test_markdown_sin_controles_c0():
    """D-4: los controles C0 (salvo TAB y LF), DEL, U+FFFE/U+FFFF y sustitutos sueltos se quitan del Markdown, tambi\u00e9n
    en el bloque monoespaciado; el CR ya no parte el p\u00e1rrafo. Tildes, emoji y otras escrituras quedan intactas."""
    from legereocr.salidas.markdown import markdown
    textos = ["a\x01b\x0bc\x1fd\ufffee\x7f\t\u00f1\u00e1\U0001f600 \u4e2d\u6587 \u05e2\u05d1\u05e8\u05d9\u05ea", "uno\r# no es titulo", "x\x00y\ud800z"]
    lineas = [Linea(t, (40.0, 30.0 + 50 * i, 700.0, 60.0 + 50 * i), 0.9,
                    [Palabra(t, (40.0, 30.0 + 50 * i, 700.0, 60.0 + 50 * i), 0.9)]) for i, t in enumerate(textos)]
    pag = Pagina(0, 1000, 800, lineas, Transformacion())
    for tipo in ("parrafo", "tabla", "lista", "titulo"):
        pag.bloques = [Bloque(tipo, lineas[0].caja, lineas)]
        s = markdown(Documento([pag], "x.png", "x"))
        assert not re.search("[\x00-\x08\x0b-\x1f\x7f\ud800-\udfff\ufffe\uffff]", s), tipo
        assert "abcde" in s and "\t\u00f1\u00e1\U0001f600 \u4e2d\u6587 \u05e2\u05d1\u05e8\u05d9\u05ea" in s and "xyz" in s and ("uno# no es titulo" if tipo == "tabla" else "uno # no es titulo") in s, tipo


def _anonimizado(tmp_path):
    import cv2
    from legereocr.anonimizar import anonimizar
    img = np.full((400, 900, 3), 255, np.uint8)
    lineas = []
    for i, palabras in enumerate([["Correo", "SECRETO7731"], ["Contrato", "202600000926"]]):
        y, x, ps = 60 + 120 * i, 40, []
        for w in palabras:
            (tw, th), _ = cv2.getTextSize(w, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
            cv2.putText(img, w, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
            ps.append(Palabra(w, (float(x), float(y), float(x + tw), float(y + th + 8)), 0.5))
            x += tw + 30
        lineas.append(Linea(" ".join(palabras), (ps[0].caja[0], ps[0].caja[1], ps[-1].caja[2], ps[-1].caja[3]), 0.5, ps))
    doc = Documento([Pagina(0, 900, 400, lineas, Transformacion())], str(tmp_path / "o.png"), "x")
    return anonimizar(doc, valores=["SECRETO7731"]).documento, img


def test_anonimizado_con_imagenes_del_original_se_niega(tmp_path):
    """D-5 (reproducido): con ``imagenes=`` del original, el Word y el PDF transcrito de un documento anonimizado pegaban
    el recorte del rengl\u00f3n dudoso con el secreto SIN quemar. Ahora todo escritor con ``imagenes`` se niega; sin ellas,
    el Word sale y no lleva im\u00e1genes."""
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    from legereocr.salidas.pdf_transcrito import pdf_transcrito
    from legereocr.salidas.pdf_vectorial import pdf_vectorial
    from legereocr.salidas.svg import svg
    from legereocr.salidas.word import documento_a_word
    anon, img = _anonimizado(tmp_path)
    assert anon.diagnostico.get("anonimizado")
    assert "SECRETO7731" not in " ".join(ln.texto for ln in anon.paginas[0].lineas)
    for escribir in (lambda: documento_a_word(anon, tmp_path / "a.docx", {0: img}),
                     lambda: pdf_transcrito(anon, tmp_path / "a.pdf", {0: img}),
                     lambda: pdf_vectorial(anon, tmp_path / "v.pdf", {0: img}),
                     lambda: svg(anon, tmp_path / "a.svg", {0: img}),
                     lambda: hocr(anon, {0: img}), lambda: alto(anon, {0: img})):
        with pytest.raises(ValueError, match="anonimizado"):
            escribir()
    documento_a_word(anon, tmp_path / "b.docx")
    with zipfile.ZipFile(tmp_path / "b.docx") as z:
        assert not [n for n in z.namelist() if n.startswith("word/media/")]


# --------------------------------------------------------------------------- tercera fase (D-6..D-9)

def _doc_cajas_nan(tmp_path):
    doc, img = _doc_hostil(tmp_path)
    nan = (float("nan"), -5.0, float("inf"), 9e9)
    pag = doc.paginas[0]
    pag.lineas.append(Linea("rara", nan, 0.9, [Palabra("rara", nan, 0.9)]))
    pag.bloques.append(Bloque("parrafo", nan, [pag.lineas[-1]]))
    return doc, img


@pytest.mark.parametrize("formato", ["svg", "pdf"])
def test_d9_caja_no_finita_no_aborta_svg_ni_pdf_vectorial(tmp_path, formato):
    """D-9: una caja NaN/infinita abortaba el SVG (``ValueError``) y el PDF vectorial: misma guarda que el Word."""
    from legereocr.salidas.pdf_vectorial import pdf_vectorial
    from legereocr.salidas.svg import svg
    doc, img = _doc_cajas_nan(tmp_path)
    if formato == "svg":
        rutas = svg(doc, tmp_path / "n.svg", {0: img})
        ET.fromstring(rutas[0].read_bytes())
    else:
        pdf_vectorial(doc, tmp_path / "n.pdf", {0: img})
        assert (tmp_path / "n.pdf").read_bytes().startswith(b"%PDF")
    assert math.isnan(doc.paginas[0].lineas[-1].caja[0])        # el documento del llamador no se toca


def test_d9_documento_sano_no_se_copia(tmp_path):
    from legereocr.salidas.word import _cajas_finitas
    doc, _ = _doc_hostil(tmp_path)
    assert _cajas_finitas(doc) is doc


def _doc_saltos():
    caja = lambda y: (10.0, y, 300.0, y + 20.0)       # noqa: E731
    textos = ["dos\n# otro", "\n- x", "tres\r## y", "normal"]
    lineas = [Linea(t, caja(10.0 + 30 * i), 0.9, [Palabra(t, caja(10.0 + 30 * i), 0.9)]) for i, t in enumerate(textos)]
    pag = Pagina(0, 400, 300, lineas, Transformacion())
    pag.bloques = [Bloque("parrafo", caja(10.0), lineas[:2]), Bloque("lista", caja(70.0), lineas[2:3]),
                   Bloque("campo_formulario", caja(100.0), lineas[3:])]
    return Documento([pag], "x.png", "x")


def test_d6_salto_dentro_de_un_renglon_no_abre_estructura():
    from legereocr.salidas.markdown import markdown
    s = markdown(_doc_saltos())
    assert "dos # otro" in s and "x" in s
    assert not [ln for ln in s.splitlines() if ln.startswith("#")]
    assert not [ln for ln in s.splitlines() if re.match(r"- x\s*$", ln)]
    assert "\r" not in s


def test_d6_union_entre_renglones_no_cambia():
    """Uso legítimo: sin saltos dentro de los renglones, el texto de un bloque se une igual que siempre."""
    from legereocr.salidas.markdown import markdown
    caja = lambda y: (10.0, y, 300.0, y + 20.0)       # noqa: E731
    ls = [Linea(t, caja(10.0 + 30 * i), 0.9, [Palabra(t, caja(10.0 + 30 * i), 0.9)])
          for i, t in enumerate(["uno dos", "tres cua-", "tro"])]
    pag = Pagina(0, 400, 300, ls, Transformacion())
    pag.bloques = [Bloque("parrafo", caja(10.0), ls)]
    assert "uno dos tres cuatro" in markdown(Documento([pag], "x.png", "x"))
    assert Bloque("lista", caja(10.0), ls).texto() == "uno dos\ntres cua-\ntro"


def test_d7_rejilla_enorme_sale_como_parrafos_sin_perder_texto():
    """D-7: 512 x 200 costaba 70 s y 1.3 GB; sobre el tope sale como párrafos y el texto se conserva."""
    from legereocr.salidas import word_tablas
    filas, cols = 300, 100
    assert filas * cols > word_tablas._MAX_POSICIONES_WORD
    t = _tabla_de(filas, cols, [_celda(i, j) for i in range(filas) for j in range(cols)])
    d = docx.Document()
    t0 = time.perf_counter()
    assert agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0) is None
    assert time.perf_counter() - t0 < 5.0
    assert not d.tables and len(d.paragraphs) == filas
    assert d.paragraphs[-1].text.split("\t")[-1] == f"f{filas - 1}c{cols - 1}"


def test_d7_tabla_dentro_del_tope_sigue_siendo_tabla():
    d = docx.Document()
    assert agregar_tabla(d, _tabla(40, 40), esc=0.36, ancho_max_pt=500.0) is not None and d.tables


def test_d8_span_fuera_de_la_rejilla_conserva_el_texto():
    """D-8: una celda con span (o posición) fuera de la rejilla se descartaba entera, con su texto."""
    celdas = [_celda(0, 0), _celda(0, 1, rs=1, cs=9), _celda(1, 0, rs=7), _celda(1, 1), _celda(5, 0), _celda(0, 7)]
    t = _tabla_de(2, 2, celdas)
    d = docx.Document()
    assert agregar_tabla(d, t, esc=0.36, ancho_max_pt=500.0) is not None
    texto = " ".join(c.text for fila in d.tables[0].rows for c in fila.cells)
    for c in celdas:
        assert c.texto in texto
    _rejilla_coherente(d)


def test_d8_tabla_coherente_da_el_mismo_objeto_y_xml():
    from legereocr.salidas.word_tablas import _sujetar_a_rejilla
    t = _tabla(4, 3, [(0, 0, 1, 2), (1, 1, 2, 1)])
    assert _sujetar_a_rejilla(t, 4, 3) is t
