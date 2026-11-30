"""Arnés de métricas de Word/Excel (benchmark/word_excel): emparejamiento y métricas puras.

Sin modelos, sin WSL ni LibreOffice: solo funciones puras con datos sintéticos.
"""
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "benchmark" / "word_excel"))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas" / "externos"))

import comun  # noqa: E402
import medir  # noqa: E402


def palabra(t, x, y, tam=10.0, negrita=False, p=0):
    return {"t": t, "caja": [x, y, x + 6 * len(t), y + tam], "tam": tam, "negrita": negrita, "p": p}


def pagina(palabras, imagenes=(), ancho=612.0, alto=792.0):
    return {"ancho": ancho, "alto": alto, "palabras": [{k: v for k, v in w.items() if k != "p"} for w in palabras],
            "imagenes": list(imagenes)}


def test_emparejar_por_texto_ignora_tildes_y_puntuacion():
    ref = [palabra("Contrato", 0, 0), palabra("No.", 50, 0), palabra("202600000926", 80, 0)]
    hip = [palabra("contrato", 0, 5), palabra("No", 50, 5), palabra("202600000926,", 80, 5)]
    assert comun.emparejar_palabras(ref, hip) == [(0, 0), (1, 1), (2, 2)]


def test_emparejar_con_palabra_extra_y_orden_distinto():
    ref = [palabra("a", 0, 0), palabra("b", 10, 0), palabra("c", 20, 0), palabra("d", 30, 0)]
    hip = [palabra("a", 0, 0), palabra("x", 5, 0), palabra("c", 20, 0), palabra("b", 10, 0), palabra("d", 30, 0)]
    pares = dict(comun.emparejar_palabras(ref, hip))
    assert pares[0] == 0 and pares[2] == 2 and pares[3] == 4
    assert pares[1] == 3          # 'b' fuera de orden: lo recoge el vecino de igual texto


def test_error_posicion_normaliza_por_tamano_de_pagina():
    ref = [palabra("hola", 100, 200)]
    hip = [palabra("hola", 50, 100)]                       # página la mitad de grande
    e = comun.error_posicion(ref, hip, [(0, 0)], [(600, 800)], [(300, 400)])
    assert e[0] == pytest.approx(0.0)
    e2 = comun.error_posicion(ref, [palabra("hola", 103, 204)], [(0, 0)], [(600, 800)], [(600, 800)])
    assert e2[0] == pytest.approx(5.0)


def test_error_posicion_pagina_distinta_penaliza():
    ref = [palabra("a", 10, 10, p=0)]
    hip = [palabra("a", 10, 10, p=1)]
    e = comun.error_posicion(ref, hip, [(0, 0)], [(600, 800)], [(600, 800), (600, 800)])
    assert e[0] == 800.0


def test_percentil_y_f1_binario():
    assert comun.percentil([1, 2, 3, 4, 5], 0.5) == 3
    assert comun.percentil([], 0.9) is None
    assert comun.f1_binario([True, True, False], [True, False, False]) == pytest.approx(2 / 3)
    assert comun.f1_binario([False, False], [False, False]) is None
    assert comun.f1_binario([False], [True]) == 0.0


def test_cer():
    assert comun.cer("hola mundo", "hola mundo") == 0.0
    assert comun.cer("abcd", "abxd") == pytest.approx(0.25)
    assert comun.cer("", "x") == 1.0


def test_iou_e_imagenes():
    assert comun.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert comun.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    ious = comun.emparejar_imagenes([[0, 0, 10, 10], [50, 0, 60, 10]], [[50, 0, 60, 10]], (100, 100), (100, 100))
    assert ious == [0.0, 1.0]


def test_numeros_es_co():
    assert comun.a_numero("$ 1.234.567") == 1234567.0
    assert comun.a_numero("12,5%") == 12.5
    assert comun.a_numero("(1.000)") == -1000.0
    assert comun.a_numero("Papel") is None
    assert comun.a_numero("202600000926") == 202600000926.0
    assert comun.parece_numero("$ 15.000") and not comun.parece_numero("A-01")
    assert comun.clave_celda("$ 1.234.567") == comun.clave_celda(1234567)
    assert comun.clave_celda("Papel  Carta") == comun.clave_celda("papel carta")


def test_f1_conjuntos():
    assert comun.f1_conjuntos(["a", "b"], ["a", "b"]) == 1.0
    assert comun.f1_conjuntos(["a", "b"], ["a", "c"]) == pytest.approx(0.5)
    assert comun.f1_conjuntos([], []) is None


def test_metricas_word_identidad_y_degradacion():
    pals = [palabra("Titulo", 100, 50, 16, True), palabra("cuerpo", 100, 100), palabra("texto", 150, 100)]
    ref = {"origen": "verdad", "estilo": True, "paginas": [pagina(pals, [[10, 10, 60, 40]])], "tablas": None}
    m = medir.metricas_word(ref, ref["paginas"] and {"paginas": ref["paginas"]})
    assert m["paginas_ok"] == 1 and m["pos_med"] == 0 and m["tam_err_med"] == 0
    assert m["negrita_f1"] == 1.0 and m["img_iou"] == 1.0 and m["cer"] == 0.0

    peor = [palabra("Titulo", 100, 60, 12, False), palabra("cuerpo", 100, 110), palabra("texto", 150, 110)]
    hip = {"paginas": [pagina(peor)]}                      # sin imagen, título sin negrita y más chico
    m2 = medir.metricas_word(ref, hip)
    assert m2["pos_med"] == pytest.approx(10.0)
    assert m2["negrita_f1"] == 0.0
    assert m2["tam_err_med"] == 0.0     # mediana: solo el título cambió de tamaño
    assert m2["img_presentes"] == 0.0 and m2["img_n_hip"] == 0


def test_metricas_word_paginas_distintas():
    ref = {"origen": "verdad", "estilo": True, "paginas": [pagina([palabra("a", 1, 1)])], "tablas": None}
    hip = {"paginas": [pagina([palabra("a", 1, 1)]), pagina([])]}
    assert medir.metricas_word(ref, hip)["paginas_ok"] == 0


def test_referencia_ocr_sin_estilo_no_mide_tamano():
    ref = {"origen": "ocr", "estilo": False, "paginas": [pagina([palabra("a", 1, 1)])], "tablas": None}
    m = medir.metricas_word(ref, {"paginas": ref["paginas"]})
    assert m["tam_err_med"] is None and m["negrita_f1"] is None and m["teds"] is None


def test_teds_tablas_y_html():
    celdas = [[{"texto": "A", "rowspan": 1, "colspan": 1}, {"texto": "B", "rowspan": 1, "colspan": 1}],
              [{"texto": "1", "rowspan": 1, "colspan": 2}]]
    t = {"filas": celdas, "html": comun.tabla_a_html(celdas)}
    assert medir.teds_tablas([t], [t]) == (1.0, 1.0)
    vacia = {"filas": [], "html": "<table></table>"}
    teds, _ = medir.teds_tablas([t], [vacia])
    assert teds < 0.5
    assert medir.teds_tablas([t], []) == (0.0, 0.0)
    assert medir.teds_tablas([], [t]) == (None, None)


def test_tablas_de_docx_spans(tmp_path):
    docx = pytest.importorskip("docx")
    d = docx.Document()
    t = d.add_table(rows=3, cols=3)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Cab"
    t.cell(1, 2).merge(t.cell(2, 2)).text = "V"
    t.cell(1, 0).text = "x"
    ruta = tmp_path / "t.docx"
    d.save(ruta)
    tabla = medir.tablas_de_docx(ruta)[0]
    assert tabla["filas"][0][0]["colspan"] == 2 and tabla["filas"][0][0]["texto"] == "Cab"
    assert any(c["rowspan"] == 2 for f in tabla["filas"] for c in f)
    assert len(tabla["filas"][0]) == 2 and len(tabla["filas"][2]) == 2


def test_metricas_excel_numeros_tipados_y_celdas_f1():
    hojas = [{"nombre": "T", "celdas": [
        {"r": 1, "c": 1, "v": "Concepto"}, {"r": 1, "c": 2, "v": "Valor"},
        {"r": 2, "c": 1, "v": "Papel"}, {"r": 2, "c": 2, "v": 150000},
        {"r": 3, "c": 1, "v": "Tinta"}, {"r": 3, "c": 2, "v": "$ 359.600"}]}]
    ref = [{"filas": [[{"texto": "Concepto", "fila": 0, "col": 0}, {"texto": "Valor", "fila": 0, "col": 1}],
                      [{"texto": "Papel", "fila": 1, "col": 0}, {"texto": "$ 150.000", "fila": 1, "col": 1}],
                      [{"texto": "Tinta", "fila": 2, "col": 0}, {"texto": "$ 359.600", "fila": 2, "col": 1}]]}]
    m = medir.metricas_excel(hojas, ref)
    assert m["num_tipadas_pct"] == 50.0
    assert m["celdas_f1"] == 1.0 and m["celdas_f1_sinpos"] == 1.0
    desplazada = [{"nombre": "T", "celdas": [{**c, "r": c["r"] + 2, "c": c["c"] + 1} for c in hojas[0]["celdas"]]}]
    assert medir.metricas_excel(desplazada, ref)["celdas_f1"] == 1.0   # tolera el desplazamiento
    todo_a1 = [{"nombre": "T", "celdas": [{"r": 1, "c": 1, "v": "x" * 300}]}]
    assert medir.metricas_excel(todo_a1, ref)["a1_largo"] == 1


def test_clave_celda_normaliza_tipados():
    import datetime as dt
    assert comun.clave_celda("30%") == comun.clave_celda(0.3)
    assert comun.clave_celda("12,5%") == comun.clave_celda(0.125)
    assert comun.clave_celda("$ 1.234.567") == comun.clave_celda(1234567)
    assert comun.clave_celda("1,234.5") == comun.clave_celda(1234.5)
    assert comun.clave_celda("1,234,567") == comun.clave_celda(1234567)
    assert comun.clave_celda("(1.000)") == comun.clave_celda(-1000)
    assert comun.clave_celda("15/03/2026") == comun.clave_celda(dt.date(2026, 3, 15)) \
        == comun.clave_celda(dt.datetime(2026, 3, 15)) == comun.clave_celda("2026-03-15")
    assert comun.clave_celda("Papel") != comun.clave_celda("papeles")


def test_encabezado_plano_compone_y_sube_el_cuerpo():
    def c(f, k, t, rs=1, cs=1):
        return {"texto": t, "fila": f, "col": k, "rowspan": rs, "colspan": cs}
    t = {"filas": [[c(0, 0, "Item", rs=2), c(0, 1, "Resp", cs=2)], [c(1, 1, "Area"), c(1, 2, "Persona")],
                   [c(2, 0, "1"), c(2, 1, "Compras"), c(2, 2, "A")]]}
    assert sorted(medir.encabezado_plano(t)) == [
        (0, 0, "Item"), (0, 1, "Resp — Area"), (0, 2, "Resp — Persona"),
        (1, 0, "1"), (1, 1, "Compras"), (1, 2, "A")]
    simple = {"filas": [[c(0, 0, "a"), c(0, 1, "b")], [c(1, 0, "1"), c(1, 1, "2")]]}
    assert len(medir.encabezado_plano(simple)) == 4


def test_metricas_excel_ignora_la_vista_fiel():
    hojas = [{"nombre": "P1-T1", "celdas": [{"r": 1, "c": 1, "v": "x"}]},
             {"nombre": "P1-T1 vista", "celdas": [{"r": 1, "c": 1, "v": "y"}]}]
    assert medir.metricas_excel(hojas, None)["n_hojas"] == 1
