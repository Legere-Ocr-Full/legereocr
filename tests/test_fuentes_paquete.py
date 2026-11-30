"""Paquete de fuentes a demanda (fase 2): manifiesto, descarga verificada, identidad sin paquete y nombre en el Word."""
import hashlib
import io
import json
import tarfile
from importlib import resources

import numpy as np
import pytest

from legereocr.motores import descarga as D
from legereocr.salidas import fuentes_id as FI
from legereocr.salidas import maqueta as M


def _manifiesto():
    return json.loads(resources.files("legereocr").joinpath("recursos/fuentes_manifiesto.json").read_text(encoding="utf-8"))


def test_manifiesto_completo_y_fijado():
    es = _manifiesto()["entradas"]
    assert len(es) == 645 and len({e["archivo"] for e in es}) == 645
    for e in es:
        assert e["url"].startswith("https://") and len(e["sha256"]) == 64 and e["licencia"] and not e["archivo"].startswith(("/", ".."))
        if e.get("miembro"):
            assert len(e["sha256_archivo"]) == 64
    nucleo = [e for e in es if e["nucleo"]]
    assert 70 <= len(nucleo) <= 90 and sum(e["bytes"] for e in nucleo) < 30 << 20


def test_grupos_en_la_linea_de_comandos():
    assert set(D.GRUPOS_FUENTES) == {"fuentes_nucleo", "fuentes"}


def test_descarga_rechaza_sha_distinto(tmp_path, monkeypatch):
    def falsa(url, tmp, maximo=None):
        tmp.write_bytes(b"otra cosa")
        return hashlib.sha256(b"otra cosa").hexdigest()
    monkeypatch.setattr(D, "_descargar_url", falsa)
    r = D.descargar_fuentes("fuentes_nucleo", tmp_path, reintentos=1)
    assert r["descargados"] == 0 and len(r["errores"]) == 79
    assert not any(p.is_file() for p in tmp_path.rglob("*"))          # nada a medio publicar (ni parciales)


def test_extraccion_rechaza_zip_slip(tmp_path):
    t = tmp_path / "a.tar"
    with tarfile.open(t, "w") as tf:
        b = b"x"
        i = tarfile.TarInfo("../fuera.ttf"); i.size = 1
        tf.addfile(i, io.BytesIO(b))
    with pytest.raises(D.ErrorDescarga):
        D._extraer_miembro(t, "../fuera.ttf")
    assert not D._miembro_seguro("/abs.ttf") and not D._miembro_seguro("C:/x.ttf") and D._miembro_seguro("dir/ok.ttf")


def test_sin_paquete_todo_igual(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_FUENTES_DIR", str(tmp_path / "no_existe"))
    FI._CATALOGOS.clear()
    assert FI.catalogo_instalado() is None
    assert M._identificar_fuente(object(), np.zeros((50, 50, 3), np.uint8)) is None
    assert M._FUENTE_PAGINA.get() is None
    assert M._ancho_arial("Hola mundo", False) == M._ancho_arial("Hola mundo", False, False, False, False) > 0
    FI._CATALOGOS.clear()


def test_fuente_nombre_comercial_y_alternativa():
    n = len(FI.CARACTERES)
    def cara(fam, est, clon, clase, a):
        c = FI.Cara(fam, est, "x", None, clase, clon); c.adv = np.full(n, a, np.float32); c.lsb = c.rsb = np.zeros(n, np.float32)
        return c
    cat = FI.Catalogo([cara("Carlito", "R", "Calibri", "sans", 500), cara("Carlito", "B", "Calibri", "sans", 520),
                       cara("Roboto", "R", None, "sans", 560), cara("Tinos", "R", "Times New Roman", "serif", 450)])
    c = FI._fuente_de(cat, "Carlito", "sans", 0.0)
    assert c.nombre_word == "Calibri" and c.alternativa is None
    assert abs(c.ancho_em("abcd", False) - 2.0) < 1e-6 and abs(c.ancho_em("abcd", True) - 2.08) < 1e-6
    assert abs(c.ancho_em("abcd", False, True) - 2.0) < 1e-6          # sin cursiva en el paquete: cae a la regular
    r = FI._fuente_de(cat, "Roboto", "sans", 0.0)
    assert r.nombre_word == "Roboto" and r.alternativa == "Arial"
    assert FI._fuente_de(cat, "Tinos", "serif", 0.0).nombre_word == "Times New Roman"


def test_ancho_usa_la_fuente_de_la_pagina():
    n = len(FI.CARACTERES)
    f = FI.Fuente("X", "sans", "X", "Arial", {"R": np.full(n, 400, np.float32)})
    tok = M._FUENTE_PAGINA.set(f)
    try:
        assert abs(M._ancho_arial("abc", False) - 1.2) < 1e-6
        assert M._ancho_arial("abc", False, mono=True) != 1.2           # un tramo monoespaciado en pagina no mono sigue con Courier
    finally:
        M._FUENTE_PAGINA.reset(tok)


def test_altname_en_la_tabla_de_fuentes(tmp_path):
    import zipfile
    import docx
    from legereocr.salidas import word as W
    d = docx.Document(); ruta = tmp_path / "a.docx"; d.save(str(ruta))
    W._anotar_alternativas(str(ruta), {"Roboto": ("Arial", "sans")})
    x = zipfile.ZipFile(ruta).read("word/fontTable.xml").decode()
    assert '<w:font w:name="Roboto"><w:altName w:val="Arial"/>' in x
    docx.Document(str(ruta))                                            # sigue abriendo


def test_identificacion_es_opt_in(monkeypatch):
    from legereocr.salidas import fuentes_id
    monkeypatch.delenv("LEGERE_FUENTES", raising=False)
    assert not fuentes_id.activo()
    monkeypatch.setenv("LEGERE_FUENTES", "0")
    assert not fuentes_id.activo()
    monkeypatch.setenv("LEGERE_FUENTES", "1")
    assert fuentes_id.activo()
