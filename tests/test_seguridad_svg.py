"""Seguridad de las salidas vectoriales: entrada hostil (texto OCR, ruido, tamaño) y CLI."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from legereocr import cli
from legereocr.salidas import _calco, svg
from legereocr.salidas import _vectorial as V
from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion

NS = "{http://www.w3.org/2000/svg}"
PROHIBIDO = re.compile(r"href|url\(|<image|<script|foreignObject|<use|javascript|<!ENTITY|<!DOCTYPE",
                       re.IGNORECASE)
MALICIOSO = ['<script>alert(1)</script>', 'a & b "q" \'s\' <b>', "ctrl\x00\x01\x08\x0b\x1f fin", "]]> --> </text><svg onload=x>"]


def _doc_hostil():
    img = np.full((200, 600, 3), 235, np.uint8)
    cv2.putText(img, "HOLA MUNDO XX", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    lineas = []
    for i, t in enumerate(MALICIOSO):
        caja = (20.0, 20.0 + 40 * i, 580.0, 55.0 + 40 * i)
        lineas.append(Linea(t, caja, 0.95, [Palabra(p, (20.0 + 100 * j, caja[1], 110.0 + 100 * j, caja[3]), 0.95)
                                           for j, p in enumerate(t.split())]))
    pag = Pagina(0, 600, 200, lineas, Transformacion(), diagnostico={"dpi_efectivo": 100.0})
    return Documento(paginas=[pag], ruta="x", version_pipeline="t"), {0: img}


@pytest.mark.parametrize("modo", V.MODOS)
def test_texto_hostil_se_escapa_y_el_svg_sigue_siendo_xml(tmp_path, modo):
    doc, imgs = _doc_hostil()
    ruta = svg(doc, tmp_path / "h.svg", imgs, modo=modo, ibp=1)[0]
    crudo = ruta.read_text(encoding="utf-8")
    raiz = ET.fromstring(crudo)                                   # XML bien formado pese al texto
    assert not PROHIBIDO.search(crudo)
    assert "<script" not in crudo and "<svg onload" not in crudo
    assert not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", crudo)   # sin caracteres de control
    assert not [a for e in raiz.iter() for a in e.attrib if a.lower().startswith("on")]   # sin manejadores de eventos
    etiquetas = {e.tag for e in raiz.iter()}
    assert etiquetas <= {NS + n for n in ("svg", "rect", "path", "g", "text", "tspan", "title", "desc")}


def test_svg_no_trae_referencias_externas_ni_scripts(tmp_path):
    doc, imgs = _doc_hostil()
    for modo in V.MODOS:
        crudo = svg(doc, tmp_path / f"{modo}.svg", imgs, modo=modo, ibp=1)[0].read_text(encoding="utf-8")
        assert not PROHIBIDO.search(crudo)
        assert crudo.count("xmlns=") == 1


def test_ruido_puro_se_acota_con_aviso():
    rng = np.random.default_rng(0)
    ruido = (rng.random((300, 300)) * 255).astype(np.uint8)
    calco = _calco.trazar(ruido, ibp=0, tope=_calco.Limites(max_contornos=50, max_curvas=2000, max_segundos=30))
    assert len(calco.contornos) <= 50
    assert calco.n_curvas <= 2500
    assert calco.avisos


def test_tope_de_tiempo_degrada_a_poligonales_con_aviso():
    img, _ = _doc_hostil()[1][0], None
    gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    calco = _calco.trazar(gris, ibp=0, tope=_calco.Limites(0, 0, 1e-9))
    assert calco.contornos                                         # sigue entregando una forma utilizable
    assert any("tiempo" in a or "segundos" in a for a in calco.avisos)


def test_tope_de_bytes_corta_el_dibujo_con_aviso(tmp_path):
    doc, imgs = _doc_hostil()
    pv = V.construir(imgs[0], doc.paginas[0], modo="calco", ibp=1)
    texto = svg_mod_pagina(pv, 2000)
    assert len(texto.encode("utf-8")) < 20000
    ET.fromstring(texto)
    assert any("LEGERE_SVG_MAX_BYTES" in a for a in pv.avisos)


def svg_mod_pagina(pv, tope):
    from legereocr.salidas.svg import pagina_a_svg
    return pagina_a_svg(pv, tope)


def test_variables_de_tope_invalidas_no_rompen(monkeypatch):
    monkeypatch.setenv("LEGERE_SVG_MAX_CONTORNOS", "-5")
    monkeypatch.setenv("LEGERE_SVG_MAX_SEGUNDOS", "abc")
    lim = _calco.limites_del_entorno()
    assert lim.max_contornos >= 0 and lim.max_segundos >= 0


def test_variable_de_tope_se_respeta(monkeypatch):
    monkeypatch.setenv("LEGERE_SVG_MAX_CONTORNOS", "7")
    assert _calco.limites_del_entorno().max_contornos == 7


def test_imagen_vacia_o_de_un_color_no_revienta(tmp_path):
    for img in (np.zeros((50, 50, 3), np.uint8), np.full((50, 50, 3), 255, np.uint8)):
        pag = Pagina(0, 50, 50, [], Transformacion(), diagnostico={"dpi_efectivo": 100.0})
        doc = Documento(paginas=[pag], ruta="x", version_pipeline="t")
        ruta = svg(doc, tmp_path / "v.svg", {0: img}, modo="calco")[0]
        ET.parse(ruta)


# ---------------------------------------------------------------- CLI

class _LegereFalso:
    def __init__(self):
        self.llamadas = []

    def svg(self, ruta, salida, **kw):
        self.llamadas.append((ruta, salida, kw))
        pag = Pagina(0, 10, 10, [], Transformacion(), diagnostico={"vectorial": {"avisos": ["demasiado ruido"]}})
        return Documento(paginas=[pag], ruta=ruta, version_pipeline="t",
                         diagnostico={"vectorial_archivos": [salida]})


def test_cli_svg_pasa_las_opciones_e_imprime_avisos(tmp_path, monkeypatch, capsys):
    ent = tmp_path / "f.png"
    cv2.imwrite(str(ent), np.full((20, 20, 3), 255, np.uint8))
    falso = _LegereFalso()
    monkeypatch.setattr(cli, "_crear_legere", lambda args: falso)
    cod = cli.main(["svg", str(ent), "-o", str(tmp_path / "s.svg"), "--modo", "mixto", "--tol", "0.08"])
    assert cod == 0
    kw = falso.llamadas[0][2]
    assert kw["modo"] == "mixto" and kw["tol"] == 0.08 and kw["pdf"] is False
    cap = capsys.readouterr()
    assert "s.svg" in cap.out and "demasiado ruido" in cap.err


@pytest.mark.parametrize("args,frag", [
    (["--tol", "0"], "tol"), (["--tol", "5"], "tol"), (["-o", "x.txt"], ".svg"), (["--pdf", "-o", "x.svg"], ".pdf"),
])
def test_cli_svg_rechaza_usos_invalidos(tmp_path, monkeypatch, capsys, args, frag):
    ent = tmp_path / "f.png"
    cv2.imwrite(str(ent), np.full((20, 20, 3), 255, np.uint8))
    monkeypatch.setattr(cli, "_crear_legere", lambda a: _LegereFalso())
    if "-o" in args:
        args = [a if not a.startswith("x.") else str(tmp_path / a) for a in args]
    cod = cli.main(["svg", str(ent), *args])
    assert cod != 0
    assert frag in capsys.readouterr().err


def test_cli_svg_no_sobrescribe_la_entrada(tmp_path, monkeypatch, capsys):
    ent = tmp_path / "f.png"
    cv2.imwrite(str(ent), np.full((20, 20, 3), 255, np.uint8))
    monkeypatch.setattr(cli, "_crear_legere", lambda a: _LegereFalso())
    assert cli.main(["svg", str(ent), "-o", str(ent)] ) != 0
