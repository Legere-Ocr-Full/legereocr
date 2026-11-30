"""Banco de techo de las salidas (benchmark/banco_salidas): métricas puras y agregación.

Sin modelos, sin Chrome, sin WSL: datos sintéticos (PIL / listas).
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
AQUI = RAIZ / "benchmark" / "banco_salidas"
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(RAIZ / "benchmark" / "word_excel"))

import banco  # noqa: E402
import metricas as M  # noqa: E402


def _cargar(nombre: str, archivo: str):
    """Carga un módulo del banco bajo otro nombre (``medir`` también existe en ``benchmark/word_excel``)."""
    if archivo == "medir.py":
        return M.cargar_medir()
    spec = importlib.util.spec_from_file_location(nombre, AQUI / archivo)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = mod
    spec.loader.exec_module(mod)
    return mod


def w(t, x, y, ancho=60.0, alto=20.0, **kw):
    return {"t": t, "c": [x, y, x + ancho, y + alto], **kw}


# ------------------------------------------------------------------ banco
def test_particion_estable_y_binaria():
    assert banco.particion("omni_01") == banco.particion("omni_01")
    assert {banco.particion(f"p{k}") for k in range(40)} == {"ajuste", "prueba"}


def test_agrupar_lineas_separa_filas_y_columnas():
    pals = [w("a", 0, 0), w("b", 70, 0), w("c", 500, 0), w("d", 0, 40), w("e", 70, 41)]
    ls = banco.agrupar_lineas(pals)
    textos = [ln["t"] for ln in ls]
    assert textos == ["a b", "c", "d e"]          # c queda lejos (hueco > 2 alturas): otra columna
    assert ls[0]["c"] == [0, 0, 130, 20]


# ------------------------------------------------------------------ texto
def test_f1_bolsa_perdidas_e_inventadas():
    m = M.f1_bolsa(["a", "b", "c", "d"], ["a", "b", "x"])
    assert m["perdidas"] == pytest.approx(0.5)
    assert m["inventadas"] == pytest.approx(1 / 3)
    assert M.f1_bolsa(["a"], ["a"])["f1_palabras"] == 1.0


def test_ed_secuencia():
    assert M.ed_secuencia(["a", "b", "c"], ["a", "b", "c"]) == 0
    assert M.ed_secuencia(["a", "b", "c"], ["a", "c"]) == pytest.approx(1 / 3)
    assert M.ed_secuencia([], ["a"]) is None


def test_metricas_texto_orden_solo_si_es_fiable():
    assert "cer_orden" not in M.metricas_texto("uno dos", ["uno", "dos"], False)
    assert M.metricas_texto("uno dos", ["uno", "dos"], True)["cer_orden"] == 0.0


# ------------------------------------------------------------------ posición y renglones
def test_posicion_exacta_y_desplazada():
    ref = [w("hola", 100, 100), w("mundo", 200, 100)]
    pares = [(0, 0), (1, 1)]
    exacta = M.posicion(ref, [dict(p, p=0) for p in ref], pares, 1000.0)
    assert exacta["pos_med_pt"] == 0 and exacta["pct_media_altura"] == 100.0 and exacta["iou_palabras"] == 1.0
    corrida = [w("hola", 100, 100 + 30), w("mundo", 200, 100)]      # 30 px > media altura (10 px)
    m = M.posicion(ref, corrida, pares, 1000.0)
    assert m["pct_media_altura"] == 50.0
    assert m["pos_med_pt"] == pytest.approx(15 * 792 / 1000)


def test_posicion_normaliza_por_alto_de_pagina():
    ref = [w("x", 0, 0)]
    a = M.posicion(ref, [w("x", 0, 10)], [(0, 0)], 500.0)["pos_med_pt"]
    b = M.posicion(ref, [w("x", 0, 20)], [(0, 0)], 1000.0)["pos_med_pt"]
    assert a == pytest.approx(b)


def test_solapes_cuenta_pares_por_cien_palabras():
    assert M.solapes([w("a", 0, 0), w("b", 200, 0)])["solapes_x100"] == 0
    m = M.solapes([w("a", 0, 0), w("b", 10, 0), w("c", 300, 0), w("d", 600, 0)])
    assert m["solapes_x100"] == pytest.approx(25.0)


def test_variacion_de_tamano_en_el_renglon():
    parejo = [w("a", 0, 0, tam=10), w("b", 70, 0, tam=10), w("c", 140, 0, tam=10)]
    mixto = [w("a", 0, 0, tam=10), w("b", 70, 0, tam=20), w("c", 140, 0, tam=10)]
    assert M.variacion_tamano(parejo)["var_tam_renglon"] == 0
    assert M.variacion_tamano(mixto)["var_tam_renglon"] > 0.2


def test_duplicados():
    pals = [w("a", 0, 0), w("a", 1, 0), w("b", 100, 0)]
    assert M.duplicados(pals)["duplicados_pct"] == pytest.approx(100 / 3)
    assert M.duplicados([w("a", 0, 0), w("a", 300, 0)])["duplicados_pct"] == 0


def test_renglones_partidos_distinto():
    ref = [w("a", 0, 0), w("b", 70, 0), w("c", 0, 40), w("d", 70, 40)]
    pares = [(0, 0), (1, 1), (2, 2), (3, 3)]
    igual = M.renglones(ref, [dict(p) for p in ref], pares)
    assert igual["renglones_distintos_pct"] == 0
    partido = [w("a", 0, 0), w("b", 70, 25), w("c", 0, 40), w("d", 70, 40)]      # b cae en otro renglón
    assert M.renglones(ref, partido, pares)["renglones_distintos_pct"] > 0


def test_reconstruccion_completa_en_una_pagina_perfecta():
    ref = [w("uno", 10, 10), w("dos", 100, 10), w("tres", 10, 50)]
    verdad = {"palabras_marco": ref, "texto": "uno dos tres", "orden_fiable": True}
    m = M.metricas_reconstruccion(verdad, [dict(p, p=0, tam=10) for p in ref], 300.0, 300.0, 2)
    assert m["pos_med_pt"] == 0 and m["perdidas"] == 0 and m["inventadas"] == 0
    assert m["paginas_de_mas"] == 1 and m["cer_orden"] == 0


# ------------------------------------------------------------------ imagen
def _hoja(texto=True):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (300, 200), "white")
    if texto:
        d = ImageDraw.Draw(im)
        d.rectangle((20, 30, 200, 50), fill="black")
        d.rectangle((20, 80, 120, 95), fill="black")
    return np.asarray(im)[:, :, ::-1].copy()


def test_ssim_e_iou_de_tinta():
    a = _hoja()
    assert M.ssim(a, a) == pytest.approx(1.0)
    assert M.iou_tinta(a, a) == pytest.approx(1.0)
    en_blanco = _hoja(texto=False)
    assert M.ssim(a, en_blanco) < 0.99
    assert M.iou_tinta(a, en_blanco) < 0.1


# ------------------------------------------------------------------ hOCR / ALTO / Markdown
HOCR = ('<?xml version="1.0"?><html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<div class="ocr_page" title="bbox 0 0 100 50"><span class="ocr_line" title="bbox 0 0 90 20">'
        '<span class="ocrx_word" title="bbox 0 0 40 20; x_wconf 99">hola</span> '
        '<span class="ocrx_word" title="bbox 50 0 90 20">&amp;mundo</span></span></div></body></html>')
ALTO = ('<?xml version="1.0"?><alto xmlns="http://www.loc.gov/standards/alto/ns-v4#"><Layout>'
        '<Page ID="p1" WIDTH="100" HEIGHT="50"><PrintSpace HPOS="0" VPOS="0" WIDTH="100" HEIGHT="50">'
        '<TextBlock ID="b1" HPOS="0" VPOS="0" WIDTH="90" HEIGHT="20"><TextLine ID="l1" HPOS="0" VPOS="0" WIDTH="90" HEIGHT="20">'
        '<String ID="s1" CONTENT="hola" HPOS="0" VPOS="0" WIDTH="40" HEIGHT="20"/></TextLine></TextBlock>'
        '</PrintSpace></Page></Layout></alto>')


def test_leer_hocr_y_alto():
    h = M.leer_hocr(HOCR)
    assert h["dims"] == [100.0, 50.0] and [p["t"] for p in h["palabras"]] == ["hola", "&mundo"] and len(h["lineas"]) == 1
    a = M.leer_alto(ALTO)
    assert a["dims"] == [100.0, 50.0] and a["palabras"][0]["c"] == [0, 0, 40, 20]


def test_validar_hocr():
    assert M.validar_hocr(HOCR) == (True, "")
    ok, err = M.validar_hocr(HOCR.replace("bbox 50 0 90 20", "bbox 50 0 190 20"))
    assert not ok and "fuera" in err
    assert not M.validar_hocr("<html>")[0]


def test_metricas_estructurales_con_cambio_de_escala():
    verdad = {"palabras_marco": [w("hola", 0, 0, 40, 20), w("mundo", 50, 0, 40, 20)]}
    # la salida vive en un marco el doble de grande (hOCR de la imagen corregida): se reescala al marco de trabajo
    leido = {"dims": [200.0, 100.0], "lineas": [{"t": "", "c": [0, 0, 180, 40]}],
             "palabras": [{"t": "hola", "c": [0, 0, 80, 40]}, {"t": "mundo", "c": [100, 0, 180, 40]}]}
    m = M.metricas_estructurales(verdad, leido, 100.0, 50.0)
    assert m["iou_palabras"] == pytest.approx(1.0) and m["iou_lineas"] == pytest.approx(1.0)


def test_roturas_html_detecta_tabla_y_lista_sin_renderizar():
    md = "# T\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n- uno\n- dos\n"
    bueno = "<h1>T</h1><table><tr><td>1</td></tr></table><ul><li>uno</li></ul>"
    assert M.roturas_html(md, bueno)["roturas"] == 0
    malo = "<h1>T</h1><p>| a | b | |---|---| | 1 | 2 |</p><p>- uno - dos</p>"
    r = M.roturas_html(md, malo)
    assert r["tablas_md"] == 1 and r["listas_md"] == 1 and r["roturas"] == 2


# ------------------------------------------------------------------ agregación
def test_agregar_y_peor_decil():
    medir = _cargar("banco_medir", "medir.py")
    assert medir.peor_decil([0.1, 0.5, 0.9], 1) == pytest.approx(0.1)       # ↑: el peor es el más bajo
    assert medir.peor_decil([0.1, 0.5, 0.9], -1) == pytest.approx(0.9)      # ↓: el peor es el más alto
    res = {"paginas": {"a": {"particion": "ajuste"}, "b": {"particion": "prueba"}},
           "filas": {"legere": {"a": {"pdf_fiel": {"iou_palabras": 0.5, "paginas": 1}},
                                "b": {"pdf_fiel": {"iou_palabras": 0.7}}}}}
    agg = medir.agregar(res)
    d = agg["pdf_fiel"]["iou_palabras"]["legere"]
    assert d["todo"]["n"] == 2 and d["todo"]["media"] == pytest.approx(0.6) and d["ajuste"]["media"] == 0.5
    assert "paginas" not in agg["pdf_fiel"]


def test_informe_celdas():
    inf = _cargar("banco_informe", "informe.py")
    agg = {"pdf_fiel": {"iou_palabras": {"legere": {"prueba": {"n": 3, "media": 0.5, "peor_decil": 0.2}},
                                         "legere_verdad": {"prueba": {"n": 3, "media": 0.6, "peor_decil": 0.3}}}}}
    assert inf.celda(agg, "pdf_fiel", "iou_palabras", "legere", "prueba", ".2f") == "0.50 (0.20)"
    assert inf.delta_ocr(agg, "pdf_fiel", "iou_palabras", "prueba", ".2f") == "-0.10"
    assert inf.celda(agg, "pdf_fiel", "iou_palabras", "otra", "prueba", ".2f") == "—"


def test_delta_ocr_solo_en_paginas_comunes():
    medir = _cargar("banco_medir", "medir.py")
    res = {"paginas": {k: {"particion": "prueba"} for k in "abc"},
           "filas": {"legere": {"a": {"pdf_fiel": {"iou_palabras": 0.5}}, "b": {"pdf_fiel": {"iou_palabras": 0.7}},
                                "c": {"pdf_fiel": {"iou_palabras": 0.1}}},
                     "legere_verdad": {"a": {"pdf_fiel": {"iou_palabras": 0.9}}, "b": {"pdf_fiel": {"iou_palabras": 0.9}}}}}
    d = medir.agregar(res)["pdf_fiel"]["iou_palabras"]["delta_ocr"]["prueba"]
    assert d["n"] == 2 and d["media"] == pytest.approx(-0.3)


# ------------------------------------------------------------------ segunda vuelta (competencia completa)
def test_leer_hocr_de_tesseract_comillas_simples():
    """Tesseract entrega class='...' y title='...' con comillas simples (y comillas dobles dentro del title)."""
    h = M.leer_hocr(
        "<div class='ocr_page' id='page_1' title='image \"in.png\"; bbox 0 0 200 100; ppageno 0'>"
        "<span class='ocr_line' id='l1' title=\"bbox 0 0 90 20; baseline 0 0\">"
        "<span class='ocrx_word' id='w1' title='bbox 0 0 40 20; x_wconf 95'><strong>hola</strong></span> "
        "<span class='ocrx_word' id='w2' title='bbox 50 0 90 20; x_wconf 91'>mundo</span></span></div>")
    assert h["dims"] == [200.0, 100.0] and len(h["lineas"]) == 1
    assert [p["t"] for p in h["palabras"]] == ["hola", "mundo"] and h["palabras"][1]["c"] == [50, 0, 90, 20]


def test_validar_alto_resuelve_xlink_en_local(tmp_path):
    """El import de xlink del XSD de la LoC no sale a la red (la LoC responde 429 a las repeticiones)."""
    xsd = tmp_path / "alto_min.xsd"
    xsd.write_text(
        '<xsd:schema xmlns="urn:t" xmlns:xsd="http://www.w3.org/2001/XMLSchema" xmlns:xlink="http://www.w3.org/1999/xlink" '
        'targetNamespace="urn:t" elementFormDefault="qualified">'
        '<xsd:import namespace="http://www.w3.org/1999/xlink" schemaLocation="http://www.loc.gov/standards/xlink/xlink.xsd"/>'
        '<xsd:element name="a"><xsd:complexType><xsd:attributeGroup ref="xlink:simpleLink"/></xsd:complexType></xsd:element>'
        '</xsd:schema>', "utf-8")
    assert M.validar_alto('<a xmlns="urn:t"/>', xsd) == (True, "")
    ok, _ = M.validar_alto('<b xmlns="urn:t"/>', xsd)
    assert not ok


def test_buscar_archivo_nombres_de_la_competencia(tmp_path):
    medir = M.cargar_medir()
    (tmp_path / "pdf_buscable.pdf").write_bytes(b"x")
    (tmp_path / "hocr.hocr").write_text("x", "utf-8")
    assert medir.buscar_archivo(tmp_path, "pdf_fiel").name == "pdf_buscable.pdf"
    assert medir.buscar_archivo(tmp_path, "hocr").name == "hocr.hocr"
    assert not medir.buscar_archivo(tmp_path, "word").is_file()          # sin alterno: devuelve la ruta canónica
    (tmp_path / "hocr.html").write_text("y", "utf-8")
    assert medir.buscar_archivo(tmp_path, "hocr").name == "hocr.html"    # el nombre propio manda


def test_tokens_markdown_quita_etiquetas_html():
    medir = M.cargar_medir()
    md = '<table><tr><td>hola</td><td>mundo</td></tr></table>\n<img src="x.png" alt="">\n## Titulo & mas'
    t = medir.tokens_markdown(md)
    assert t[:2] == ["hola", "mundo"] and "titulo" in t
    assert not any("td" in x or "img" in x or "png" in x for x in t)


def test_verdad_de_pagina_degradado_usa_el_gemelo_limpio(tmp_path):
    import json
    gen = _cargar("banco_generar", "generar.py")
    (tmp_path / "verdad").mkdir()
    limpio = {"id": "sint_x_limpio", "verdad_cajas": True, "variante": "limpio", "imagen": "L.png", "palabras": [], "lineas": []}
    (tmp_path / "verdad" / "sint_x_limpio.json").write_text(json.dumps(limpio), "utf-8")
    deg = {"id": "sint_x_deg", "verdad_cajas": False, "variante": "deg", "imagen": "D.jpg"}
    v = gen.verdad_de_pagina(deg, tmp_path)
    assert v is not None and v["imagen"] == "D.jpg" and v["verdad_cajas"]
    assert gen.verdad_de_pagina(limpio, tmp_path) is limpio
    assert gen.verdad_de_pagina({"id": "omni_00", "verdad_cajas": False, "variante": None}, tmp_path) is None


def test_comparacion_pareada_con_ic95():
    informe = _cargar("banco_informe", "informe.py")
    filas = {"legere": {}, "otro": {}}
    paginas = {}
    for k in range(12):
        pid = f"p{k}"
        paginas[pid] = {"particion": "prueba"}
        filas["legere"][pid] = {"hocr": {"f1_palabras": 0.9}}
        filas["otro"][pid] = {"hocr": {"f1_palabras": 0.5 + 0.01 * k}}
    r = {"paginas": paginas, "filas": filas}
    c = informe.comparar(r, "hocr", "f1_palabras", "otro", "prueba")
    assert c["n"] == 12 and c["veredicto"] == "gana" and c["lo"] > 0
    for pid in filas["otro"]:                      # al revés, Legere pierde
        filas["otro"][pid]["hocr"]["f1_palabras"] = 0.99
    assert informe.comparar(r, "hocr", "f1_palabras", "otro", "prueba")["veredicto"] == "pierde"
    assert informe.comparar(r, "hocr", "f1_palabras", "otro", "ajuste") is None      # sin páginas de esa partición
