"""Foliación: lectura del folio por página y validación de la secuencia (sintético, sin modelos)."""
from __future__ import annotations

import pytest

from legereocr import foliacion
from legereocr.tipos import Documento, Linea, Pagina, Transformacion

W, H = 1000, 1400
POS = {"pie": (W / 2, H * 0.95), "pie-der": (W * 0.85, H * 0.95), "arriba": (W * 0.85, H * 0.04),
       "cuerpo": (W * 0.5, H * 0.5)}


def _ln(texto, pos="pie", conf=0.97):
    cx, cy = POS[pos]
    return Linea(texto, (cx - 40, cy - 12, cx + 40, cy + 12), conf, [])


def _pag(i, folio=None, pos="pie", extra=()):
    lineas = [Linea("Texto del cuerpo del documento de prueba", (100, 200 + 40 * k, 800, 224 + 40 * k), 0.95, [])
              for k in range(6)]
    lineas.extend(extra)
    if folio is not None:
        lineas.append(_ln(folio, pos))
    return Pagina(indice=i, ancho=W, alto=H, lineas=lineas, transformacion=Transformacion())


def _doc(folios, plantilla="{n}", pos="pie", **kw):
    paginas = []
    for i, f in enumerate(folios):
        txt = None if f is None else plantilla.format(n=f, **kw)
        paginas.append(_pag(i, txt, pos))
    return Documento(paginas=paginas, ruta="x", version_pipeline="t")


def _anotar(doc):
    foliacion.anotar_documento(doc)
    return doc.diagnostico["foliacion"]


def _tipos(f):
    return sorted(a["tipo"] for a in f["avisos"])


def test_secuencia_limpia():
    doc = _doc(range(1, 11))
    f = _anotar(doc)
    assert f["estado"] == "ok" and f["con_folio"] == 10 and f["avisos"] == []
    assert [p.diagnostico["folio"]["valor"] for p in doc.paginas] == list(range(1, 11))
    assert doc.paginas[0].diagnostico["folio"]["zona"] == "pie-centro"


def test_salto_con_folios_faltantes():
    f = _anotar(_doc([1, 2, 3, 6, 7, 8, 9]))
    assert _tipos(f) == ["salto"]
    assert f["avisos"][0]["folios_faltantes"] == [4, 5] and f["avisos"][0]["paginas"] == [2, 3]


def test_repetido():
    f = _anotar(_doc([1, 2, 3, 3, 4, 5, 6]))
    assert _tipos(f) == ["repetido"] and f["avisos"][0]["paginas"] == [2, 3]


def test_desorden_por_intercambio():
    f = _anotar(_doc([1, 2, 4, 3, 5, 6, 7]))
    assert _tipos(f) == ["desorden"] and f["avisos"][0]["paginas"] == [2, 3]


def test_lectura_dudosa_no_es_aviso_de_salto():
    f = _anotar(_doc([1, 2, 3, 4, 15, 6, 7, 8]))                 # «5» leído «15»
    assert _tipos(f) == ["lectura_dudosa"] and f["estado"] == "ok"
    assert f["avisos"][0]["esperado"] == 5


def test_pagina_sin_leer_no_inventa_salto():
    f = _anotar(_doc([1, 2, None, 4, 5, 6]))
    assert f["avisos"] == [] and f["con_folio"] == 5


def test_total_declarado_distinto_del_real():
    f = _anotar(_doc(range(1, 9), "Página {n} de {N}", N=10))
    assert _tipos(f) == ["total_distinto"]
    assert f["series"][0]["total_declarado"] == 10
    assert _anotar(_doc(range(1, 9), "Página {n} de {N}", N=8))["avisos"] == []


def test_reinicio_de_numeracion_son_dos_series_sin_aviso():
    f = _anotar(_doc([1, 2, 3, 4, 1, 2, 3, 4]))
    assert len(f["series"]) == 2 and f["avisos"] == []


def test_romano_y_arabigo_son_series_distintas():
    f = _anotar(_doc(["i", "ii", "iii", "iv", 1, 2, 3, 4], "{n}"))
    assert [s["numeracion"] for s in f["series"]] == ["romano", "arabigo"] and f["avisos"] == []


@pytest.mark.parametrize("texto,valor,numeracion", [
    ("Folio 12", 12, "arabigo"), ("FOLIO No. 12", 12, "arabigo"), ("Pág. 12", 12, "arabigo"),
    ("Page 12 of 40", 12, "arabigo"), ("- 12 -", 12, "arabigo"), ("(12)", 12, "arabigo"),
    ("12 / 40", 12, "arabigo"), ("Página l2", 12, "arabigo"), ("1O", 10, "arabigo"),
    ("Página XII", 12, "romano"), ("Fo1io 12", 12, "arabigo"), ("1V", 4, "romano"), ("V11", 7, "romano"), ("X1", 11, "romano"),
])
def test_formatos_de_folio(texto, valor, numeracion):
    r = foliacion._interpretar(texto, foliacion._regex_palabra(foliacion.PALABRAS_FOLIO),
                               foliacion.PALABRAS_FOLIO)
    assert r is not None and r[0] == valor and r[1] == numeracion


@pytest.mark.parametrize("texto", [
    "Carrera 7 No. 12-34", "12/03/2026", "Tel 6015550101", "Total 1250", "l", "O", "Texto cualquiera 5 mas",
    "Folios del expediente", "Pagina de inicio",
])
def test_lo_que_no_es_folio(texto):
    assert foliacion._interpretar(texto, foliacion._regex_palabra(foliacion.PALABRAS_FOLIO),
                                  foliacion.PALABRAS_FOLIO) is None


def test_ruido_en_el_pie_no_crea_folios():
    paginas = [_pag(i, None, extra=[_ln("12/03/2026", "pie-der"), _ln("Carrera 7 No. 12-34", "pie")])
               for i in range(5)]
    doc = Documento(paginas=paginas, ruta="x", version_pipeline="t")
    f = _anotar(doc)
    assert f["estado"] == "sin_folios" and f["con_folio"] == 0
    assert "folio" not in doc.paginas[0].diagnostico


def test_numero_suelto_en_el_cuerpo_se_ignora():
    paginas = [_pag(i, str(i + 1), extra=[_ln(str(100 + i), "cuerpo")]) for i in range(6)]
    f = _anotar(Documento(paginas=paginas, ruta="x", version_pipeline="t"))
    assert f["con_folio"] == 6 and f["avisos"] == []


def test_numero_suelto_aislado_es_ruido():
    doc = _doc([None, None, 7, None, None, None])
    assert _anotar(doc)["con_folio"] == 0


def test_folio_arriba_a_la_derecha_y_palabras_configurables():
    doc = _doc(range(1, 6), "Seite {n}", pos="arriba")
    assert _anotar(doc)["estado"] == "ok"
    doc2 = _doc(range(1, 6), "Fl. {n}", pos="arriba")
    assert _anotar(doc2)["con_folio"] == 0                       # «Fl.» no está en la lista por defecto
    foliacion.anotar_documento(doc2, palabras=["fl."])
    assert doc2.diagnostico["foliacion"]["con_folio"] == 5


def test_palabras_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_FOLIO_PALABRAS", "fl.")
    assert _anotar(_doc(range(1, 6), "Fl. {n}", pos="arriba"))["con_folio"] == 5


def test_apagado_por_entorno(monkeypatch):
    monkeypatch.setenv("LEGERE_FOLIACION", "0")
    doc = _doc(range(1, 6))
    foliacion.anotar_documento(doc)
    assert "foliacion" not in doc.diagnostico


def test_documentos_degenerados_no_lanzan():
    for paginas in ([], [Pagina(0, 0, 0, [], Transformacion())], [_pag(0, "5")]):
        doc = Documento(paginas=paginas, ruta="x", version_pipeline="t")
        foliacion.anotar_documento(doc)                          # no debe lanzar
    assert doc.diagnostico["foliacion"]["avisos"] == []


def test_folio_unico_con_palabra_se_acepta_pero_sin_avisos():
    doc = _doc(["Página 1 de 1"], "{n}")
    f = _anotar(doc)
    assert f["con_folio"] == 1 and f["avisos"] == []


def test_indices_de_pagina_respetan_pagina_indice():
    doc = _doc([1, 2, 3, 6, 7, 8, 9])
    for p in doc.paginas:
        p.indice += 10                                           # p. ej. analizar(paginas=slice(10, 17))
    f = _anotar(doc)
    assert f["avisos"][0]["paginas"] == [12, 13]


def test_el_pipeline_anota_la_foliacion(tmp_path):
    from legereocr import api
    doc = _doc([1, 2, 3, 5, 6, 7])
    api._anotar_documento(doc, tmp_path / "no_existe.pdf")
    assert [a["tipo"] for a in doc.diagnostico["foliacion"]["avisos"]] == ["salto"]


def test_resumen_cli_muestra_folio_y_avisos(capsys):
    from legereocr import cli
    doc = _doc([1, 2, 3, 5, 6, 7])
    foliacion.anotar_documento(doc)
    cli._imprimir_resumen(doc.paginas, doc)
    salida = capsys.readouterr().out
    assert "folio" in salida.splitlines()[0] and "foliación: salto de folio" in salida


def test_un_uno_final_es_otra_serie_y_no_ensucia_la_anterior():
    f = _anotar(_doc([1, 2, 3, 4, 5, 6, None, None, 1], "Página {n}"))
    assert len(f["series"]) == 2 and f["avisos"] == []


def test_un_uno_suelto_a_mitad_es_lectura_erronea_no_reinicio():
    f = _anotar(_doc([1, 2, 3, 4, 1, 6, 7, 8]))
    assert len(f["series"]) == 1 and f["estado"] != "con_avisos"


def test_baja_confianza_degrada_el_aviso_a_lectura_dudosa():
    doc = _doc([1, 2, 3, 6, 7, 8, 9])
    for p in doc.paginas[2:4]:
        p.lineas[-1].confianza = 0.5
    f = _anotar(doc)
    assert [a["tipo"] for a in f["avisos"]] == ["lectura_dudosa"] and f["estado"] == "ok"
    assert f["avisos"][0]["original"] == "salto"


def test_total_declarado_no_se_acusa_con_paginas_sin_leer_de_por_medio():
    doc = _doc(["Página 1 de 8", "Página 2 de 8", "Página 3 de 8", "Página 4 de 8", None, None, None, None, None, None],
               "{n}")
    assert not [a for a in _anotar(doc)["avisos"] if a["tipo"] == "total_distinto"]


def test_series_validadas_por_separado_en_un_documento_largo_con_pocos_folios():
    folios = [None] * 20 + list(range(1, 11)) + [None] * 30
    f = _anotar(_doc(folios))
    assert f["estado"] == "ok" and f["series"][0]["validada"] is True
