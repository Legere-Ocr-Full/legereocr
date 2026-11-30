"""Identificador de fuente (fase 1): con las DejaVu que trae matplotlib, sin descargar nada."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from legereocr.salidas import fuentes_id as FI

mpl = pytest.importorskip("matplotlib")
RAIZ = Path(mpl.get_data_path()) / "fonts" / "ttf"
ARCH = {"DejaVu Sans": "DejaVuSans.ttf", "DejaVu Serif": "DejaVuSerif.ttf", "DejaVu Sans Mono": "DejaVuSansMono.ttf"}
TEXTOS = "acuerdo proyecto resultado analisis informe sistema proceso cantidad periodo entrega revision documento".split()


def _catalogo(tmp_path):
    ent = [dict(familia=f, peso=400, cursiva=False, variable=False, ejes=None, archivo=a, clon_metrico_de=None)
           for f, a in ARCH.items()]
    m = tmp_path / "paquete.json"
    m.write_text(json.dumps({"entradas": ent}), encoding="utf-8")
    return FI.cargar_catalogo(RAIZ, manifiesto=m)


def _pagina(cat, familia):
    cara = cat.caras[cat.por_id[f"{familia}|R"]]
    f = cara.fuente(30)
    im = Image.new("L", (1400, 400), 255)
    d = ImageDraw.Draw(im)
    pal, x, y = [], 20, 60
    for t in TEXTOS * 3:
        w = f.getlength(t)
        if x + w > 1380:
            x, y = 20, y + 55
        d.text((x, y), t, fill=0, font=f, anchor="ls")
        pal.append(FI.Palabra(t, (x - 1, y - 24, x + w + 1, y + 8), 0.97))
        x += w + f.getlength(" ")
    return np.asarray(im), pal


def test_clases_y_estilos(tmp_path):
    cat = _catalogo(tmp_path)
    assert {c.familia: c.clase for c in cat.caras} == {"DejaVu Sans": "sans", "DejaVu Serif": "serif", "DejaVu Sans Mono": "mono"}


@pytest.mark.parametrize("familia", list(ARCH))
def test_identifica_familia(tmp_path, familia):
    cat = _catalogo(tmp_path)
    img, pal = _pagina(cat, familia)
    r = FI.identificar(cat, pal, img)
    assert r["h1"][0][0] == f"{familia}|R"
    assert r["final"][0][0] == f"{familia}|R"


def test_pocas_palabras_no_falla(tmp_path):
    cat = _catalogo(tmp_path)
    img, pal = _pagina(cat, "DejaVu Sans")
    assert FI.identificar(cat, pal[:2], img)["final"] == []


# ---- fase 2b: abstencion (H1), margen y fuente forzada para medir

def _pagina_ocr(cat, familia):
    from types import SimpleNamespace as NS
    img, pal = _pagina(cat, familia)
    ws = [NS(texto=p.texto, caja=p.caja, confianza=p.conf) for p in pal]
    return NS(lineas=[NS(palabras=ws)]), np.stack([img] * 3, axis=-1)


def test_margen_es_la_ventaja_sobre_la_otra_familia(tmp_path):
    cat = _catalogo(tmp_path)
    r = {"h2": [("DejaVu Sans|R", 0.20), ("DejaVu Serif|R", 0.50)]}
    assert FI._margen(cat, r, "DejaVu Sans") == pytest.approx(0.30)
    assert FI._margen(cat, r, "DejaVu Serif") == pytest.approx(-0.30)
    assert FI._margen(cat, {"h2": []}, "DejaVu Sans") is None


def test_abstencion_por_margen_y_por_categoria(tmp_path, monkeypatch):
    cat = _catalogo(tmp_path)
    pagina, bgr = _pagina_ocr(cat, "DejaVu Sans")
    monkeypatch.setattr(FI, "AJUSTES", {})
    fu = FI.identificar_pagina(pagina, bgr, cat=cat)
    assert fu is not None and fu.familia == "DejaVu Sans"          # sin abstencion: como la fase 2
    monkeypatch.setattr(FI, "AJUSTES", {"abst": 0.0})
    fu = FI.identificar_pagina(pagina, bgr, cat=cat)
    assert fu is not None and fu.margen is not None and fu.margen > 0
    monkeypatch.setattr(FI, "AJUSTES", {"abst": 99.0})              # margen insuficiente: se abstiene
    assert FI.identificar_pagina(pagina, bgr, cat=cat) is None
    monkeypatch.setattr(FI, "AJUSTES", {"abst": 0.0})
    monkeypatch.setattr(FI, "EXCLUIDAS", frozenset({"DejaVu Sans"}))   # categoria de exhibicion: se abstiene
    assert FI.identificar_pagina(pagina, bgr, cat=cat) is None


def test_fuente_forzada_solo_para_medir(tmp_path, monkeypatch):
    cat = _catalogo(tmp_path)
    pagina, bgr = _pagina_ocr(cat, "DejaVu Sans")
    monkeypatch.setattr(FI, "FORZADA", "DejaVu Serif")
    assert FI.identificar_pagina(pagina, bgr, cat=cat).clase == "serif"
    monkeypatch.setattr(FI, "FORZADA", "No existe")
    assert FI.identificar_pagina(pagina, bgr, cat=cat) is None


def test_excluidas_no_incluye_clones_metricos():
    assert not ({"Arimo", "Tinos", "Carlito", "Caladea", "Selawik", "Liberation Sans", "Cousine"} & FI.EXCLUIDAS)
    assert {"Bebas Neue", "Anton"} <= FI.EXCLUIDAS
