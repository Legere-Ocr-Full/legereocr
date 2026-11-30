"""Union: columnas partidas o juntas distinto (``colmap``) y continuacion sin tabla detectada (``sintabla``)."""
from legereocr.post import union_paginas as up
from tests.test_union_paginas import CAB, COLS, doc, filas, linea, pagina, tabla, par_tablas

COLS5 = [100, 300, 560, 700, 900]
COLS3 = [100, 300, 560, 900]


def _con(monkeypatch, extra):
    monkeypatch.setenv("LEGERE_UNION_EXTRA", extra)


def _par(f1, f2, xs1, xs2):
    t1, t2 = tabla(f1, 1300 - 40 * len(f1), xs=xs1), tabla(f2, 120, xs=xs2)
    return doc(pagina(0), pagina(1)), {0: [t1], 1: [t2]}


def test_columnas_juntas_distinto_no_unen_sin_la_variante(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol")
    f2 = [["Ítem", "Descripción", "Cantidad", "Valor"]] + [[str(n), f"Concepto {n}", str(n * 2), "1"] for n in range(13, 20)]
    f1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
    d, t = _par(f1, f2, COLS3, COLS)
    assert not up.analizar(d, t)["tablas"]


def test_columnas_partidas_distinto_con_cabecera_y_numeracion_unen(monkeypatch):
    f1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
    f2 = [["Ítem", "Descripción", "Cantidad", "Valor"]] + [[str(n), f"Concepto {n}", str(n * 2), "1"] for n in range(13, 20)]
    d, t = _par(f1, f2, [100, 300, 560, 900], [100, 300, 560, 700, 900])
    _con(monkeypatch, "marcas,cabfuera,cabcol,colmap")
    assert len(up.analizar(d, t)["tablas"]) == 1


def test_columnas_distintas_con_fronteras_que_no_mapean_no_unen(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,colmap")
    f1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
    f2 = [["Ítem", "Descripción", "Cantidad", "Valor"]] + [[str(n), f"Concepto {n}", str(n * 2), "1"] for n in range(13, 20)]
    d, t = _par(f1, f2, [100, 300, 560, 900], [100, 200, 420, 600, 900])
    assert not up.analizar(d, t)["tablas"]


def test_columnas_distintas_con_otra_cabecera_no_unen(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,colmap")
    f1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
    f2 = [["Codigo", "Proveedor", "Plazo", "Garantia"]] + [[str(n), f"Concepto {n}", str(n * 2), "1"] for n in range(13, 20)]
    d, t = _par(f1, f2, [100, 300, 560, 900], [100, 300, 560, 700, 900])
    assert not up.analizar(d, t)["tablas"]


def test_columnas_distintas_con_numeracion_que_reinicia_no_unen(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,colmap")
    f1 = [["Ítem", "Descripción", "Cantidad Valor"]] + [[str(n), f"Concepto {n}", f"{n * 2}"] for n in range(1, 13)]
    f2 = [["Ítem", "Descripción", "Cantidad", "Valor"]] + [[str(n), f"Otro {n}", str(n * 2), "1"] for n in range(1, 8)]
    d, t = _par(f1, f2, [100, 300, 560, 900], [100, 300, 560, 700, 900])
    assert not up.analizar(d, t)["tablas"]


# ---------------------------------------------------------------- continuacion sin tabla detectada
def _renglon(y, textos, xs=COLS):
    return [linea(t, xs[j] + 5, y) for j, t in enumerate(textos) if t]


def _sin_tabla(cab_arriba=True, titulo=None, primer=13, filas_n=4, texto_pie=False, cab=CAB):
    t1 = tabla(filas(1, 12), 1300 - 40 * 13)
    ls = []
    y = 100
    if titulo:
        ls += [linea(titulo, 100, y)]
        y += 60
    if cab_arriba:
        ls += _renglon(y, cab)
        y += 40
    for n in range(primer, primer + filas_n):
        ls += _renglon(y, [str(n), f"Concepto {n}", str(n * 2), f"{n * 1000}"])
        y += 40
    previo = [linea("Nota al pie de la tabla", 100, 1302)] if texto_pie else []
    return doc(pagina(0, previo), pagina(1, ls)), {0: [t1], 1: []}


def test_sin_tabla_con_cabecera_y_renglones_alineados_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla()
    r = up.analizar(d, t)
    assert not r["tablas"]
    assert [(e["de"]["pagina"], e["pagina"]) for e in r["sin_tabla"]] == [(0, 1)]


def test_sin_tabla_no_existe_sin_la_variante(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol")
    d, t = _sin_tabla()
    assert up.analizar(d, t)["sin_tabla"] == []


def test_sin_tabla_sin_cabecera_pero_con_numeracion_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla(cab_arriba=False)
    assert len(up.analizar(d, t)["sin_tabla"]) == 1


def test_sin_tabla_sin_cabecera_ni_numeracion_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla(cab_arriba=False, primer=1)     # reinicia la cuenta
    assert up.analizar(d, t)["sin_tabla"] == []


def test_sin_tabla_con_titulo_en_medio_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla(titulo="Capitulo nuevo de la oferta")
    assert up.analizar(d, t)["sin_tabla"] == []


def test_sin_tabla_con_cabecera_de_otro_lote_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    cab_p = CAB[:-1] + ["Valor lote 9"]
    t1 = tabla([cab_p] + filas(1, 12, cab=False), 1300 - 40 * 13)
    ls = _renglon(100, CAB[:-1] + ["Valor lote 10"])
    for k, n in enumerate(range(13, 17)):
        ls += _renglon(140 + 40 * k, [str(n), f"Concepto {n}", str(n * 2), "1000"])
    d = doc(pagina(0), pagina(1, ls))
    assert up.analizar(d, {0: [t1], 1: []})["sin_tabla"] == []


def test_sin_tabla_con_pocos_renglones_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla(filas_n=2)
    assert up.analizar(d, t)["sin_tabla"] == []


def test_sin_tabla_con_texto_despues_de_la_primera_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    d, t = _sin_tabla(texto_pie=True)
    assert up.analizar(d, t)["sin_tabla"] == []


def test_prosa_arriba_de_la_pagina_siguiente_no_une(monkeypatch):
    _con(monkeypatch, "marcas,cabfuera,cabcol,sintabla")
    t1 = tabla(filas(1, 12), 1300 - 40 * 13)
    prosa = [linea("El contratista entregara los bienes en el sitio indicado por la entidad", 100, 120 + 40 * k) for k in range(5)]
    d = doc(pagina(0), pagina(1, prosa))
    assert up.analizar(d, {0: [t1], 1: []})["sin_tabla"] == []
