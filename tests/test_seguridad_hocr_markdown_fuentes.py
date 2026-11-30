"""Auditoría de seguridad: hOCR/ALTO en píxeles del original, Markdown y paquete de fuentes.

Cada prueba de ataque falla con el código anterior y pasa con el arreglo; las de uso legítimo muestran que la salida
normal no cambia. 
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pytest

from legereocr.tipos import Bloque, Documento, Linea, Pagina, Palabra, Transformacion

RAIZ = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ G: hOCR y ALTO en píxeles del original

def _doc_girado(tmp_path, transf: Transformacion, diag: dict | None = None, raras: bool = True):
    import cv2
    img = np.full((800, 1000, 3), 255, np.uint8)
    lineas = []
    for i in range(4):
        y = 40.0 + 60 * i
        cv2.putText(img, "texto de prueba", (40, int(y) + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
        lineas.append(Linea("texto de prueba", (40.0, y, 300.0, y + 30), 0.9,
                            [Palabra("texto", (40.0, y, 120.0, y + 30), 0.9), Palabra("prueba", (200.0, y, 300.0, y + 30), 0.9)]))
    if raras:
        for c in [(math.nan, 5.0, math.inf, 9e9), (-1e308, -1e308, 1e308, 1e308)]:
            lineas.append(Linea("raro", c, 0.9, [Palabra("raro", c, 0.9)]))
    pag = Pagina(0, 1000, 800, lineas, transf)
    pag.diagnostico = dict(diag or {"dpi_efectivo": 300})
    ruta = tmp_path / "o.png"
    cv2.imencode(".png", img)[1].tofile(str(ruta))
    return Documento([pag], str(ruta), "x"), img


def _coordenadas_sanas(s: str, formato: str) -> None:
    ET.fromstring(s.encode("utf-8"))
    if formato == "hocr":
        lienzo = re.search(r"bbox 0 0 (\d+) (\d+)", s)
        ancho, alto = int(lienzo.group(1)), int(lienzo.group(2))
        cajas = [b.split() for b in re.findall(r'bbox ([^;"]+)', s)]
        assert all(re.fullmatch(r"\d+", v) for c in cajas for v in c)
        assert all(int(c[2]) <= ancho and int(c[3]) <= alto for c in cajas)
    else:
        valores = re.findall(r'(?:HPOS|VPOS|WIDTH|HEIGHT)="([^"]*)"', s)
        assert valores and all(re.fullmatch(r"\d+", v) for v in valores)


@pytest.mark.parametrize("formato", ["hocr", "alto"])
@pytest.mark.parametrize("transf", [Transformacion(rotacion=90), Transformacion(rotacion=180), Transformacion(rotacion=270),
                                    Transformacion(deskew_grados=3.0), Transformacion(rotacion=90, deskew_grados=-2.0, escala=1.5)],
                         ids=["r90", "r180", "r270", "deskew", "encadenada"])
def test_g1_caja_no_finita_con_giro_no_tumba_hocr_ni_alto(tmp_path, formato, transf):
    """G-1: con un giro, enderezado o escala (cualquier página no idéntica) las cajas viajan en flotante hasta el mapeo al
    original y una caja NaN llegaba a ``int(math.floor(nan))`` en ``ajustar_linea``: ``ValueError`` y sin hOCR/ALTO."""
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    doc, img = _doc_girado(tmp_path, transf)
    s = (hocr if formato == "hocr" else alto)(doc, imagenes={0: img})
    _coordenadas_sanas(s, formato)
    assert s.count("prueba") >= 4


@pytest.mark.parametrize("formato", ["hocr", "alto"])
@pytest.mark.parametrize("escala,diag", [(1e-320, {"dpi_efectivo": 300}), (1.0, {"dpi_efectivo": 300, "escala_carga": 1e-320}),
                                         (1.0, {"dpi_efectivo": "x", "escala_carga": "y"}), (math.nan, {"dpi_efectivo": math.inf})],
                         ids=["escala_subnormal", "carga_subnormal", "diag_texto", "nan_inf"])
def test_g2_escala_degenerada_no_tumba(tmp_path, formato, escala, diag):
    """G-2: ``1 / 1e-320`` es infinito y ``int(round(inf))`` lanzaba ``OverflowError``, que ``mapa_a_original`` no atrapaba; un
    ``dpi_efectivo`` no numérico tumbaba el hOCR. Ahora el mapeo se da por degenerado y la salida queda en la corregida."""
    from legereocr.salidas.alto import alto
    from legereocr.salidas.hocr import hocr
    doc, img = _doc_girado(tmp_path, Transformacion(rotacion=90, escala=escala), diag, raras=False)
    s = (hocr if formato == "hocr" else alto)(doc, imagenes={0: img})
    _coordenadas_sanas(s, formato)


def test_g_caja_finita_no_cambia():
    from legereocr.salidas.geometria_palabras import _caja_recortada, dpi_de_salida
    assert _caja_recortada((1.5, 2.5, 3.5, 4.5), 10, 10) == (1.5, 2.5, 3.5, 4.5)
    assert _caja_recortada((-3.0, 2.0, 30.0, 4.0), 10, 10) == (0.0, 2.0, 10.0, 4.0)
    assert _caja_recortada((math.nan, 2.0, math.inf, 4.0), 10, 10) == (0.0, 2.0, 0.0, 4.0)
    pag = Pagina(0, 10, 10, [], Transformacion())
    pag.diagnostico = {"dpi_efectivo": 200, "escala_carga": 0.5}
    assert dpi_de_salida(pag, "x.png") == 400 and dpi_de_salida(pag, "x.pdf") == 200


# ------------------------------------------------------------------ M: Markdown

def _md_de(tipo: str, textos: list[str]) -> str:
    from legereocr.salidas.markdown import markdown
    lineas = []
    for i, t in enumerate(textos):
        y = 40.0 + 40 * i
        caja = (40.0, y, 40.0 + 12 * max(len(t), 1), y + 24)
        lineas.append(Linea(t, caja, 0.95, [Palabra(t, caja, 0.95)]))
    pag = Pagina(0, 1000, 800, lineas, Transformacion())
    if tipo == "ticket":
        pag.diagnostico = {"recibo_directo": True}
    else:
        pag.bloques = [Bloque(tipo, (40.0, 40.0, 600.0, 40.0 + 40 * len(lineas)), lineas)]
    return markdown(Documento([pag], "x.png", "x"))


def _estructura(s: str) -> dict:
    mdit = pytest.importorskip("markdown_it")
    md = mdit.MarkdownIt("commonmark")
    cuenta: dict = {}
    for t in md.parse(s):
        if t.type in ("heading_open", "fence", "code_block", "hr"):
            cuenta[t.type] = cuenta.get(t.type, 0) + 1
    return cuenta


@pytest.mark.parametrize("tipo", ["ticket", "campo_formulario"])
@pytest.mark.parametrize("renglon", ["-", "--", "---", "=", "==", "===", "# 12345", "#", "```", "~~~"])
@pytest.mark.parametrize("separadores", ["1", "0"])
def test_m1_renglon_de_signos_no_vuelve_titulo_ni_abre_valla(monkeypatch, tipo, renglon, separadores):
    """M-1: en las filas unidas con salto duro (ticket, formulario) un renglón ``-``/``==`` volvía TÍTULO setext la fila de
    arriba, ``# 12345`` era un título ATX y ```` ``` ```` abría una valla que se tragaba el resto de la página."""
    monkeypatch.setenv("LEGERE_SEPARADORES", separadores)
    s = _md_de(tipo, ["Total a pagar", renglon, "Gracias"])
    assert _estructura(s) == {}
    assert "Total a pagar" in s and "Gracias" in s


@pytest.mark.parametrize("tipo", ["ticket", "campo_formulario"])
def test_m1_separador_largo_sigue_siendo_regla(tipo):
    s = _md_de(tipo, ["Total a pagar", "----------", "Gracias"])
    assert _estructura(s) == {"hr": 1}


def test_m1_texto_corriente_identico():
    from legereocr.salidas.markdown import _texto_md
    for t in ("Total a pagar - 5", "a == b", "#hashtag", "Valor: 1.234,56", "- uno", "1. Objeto", "    ---", ""):
        assert _texto_md(t) == t


def test_m_renglones_de_100000_signos_lineales():
    t0 = time.perf_counter()
    for c in "-=*~`#\\[<":
        for tipo in ("ticket", "campo_formulario", "parrafo"):
            _md_de(tipo, ["Total", c * 100_000, "x" + c * 99_999])
    assert time.perf_counter() - t0 < 20


# ------------------------------------------------------------------ F: paquete de fuentes

def _zip(miembros) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in miembros:
            z.writestr(n, d)
    return b.getvalue()


def _descargar_con(monkeypatch, tmp_path, cuerpo: bytes, entradas: list) -> dict:
    import legereocr.motores.descarga as d

    def falso(url, tmp, maximo):
        Path(tmp).write_bytes(cuerpo)
        return hashlib.sha256(cuerpo).hexdigest()
    monkeypatch.setattr(d, "_manifiesto_fuentes", lambda: {"entradas": entradas})
    monkeypatch.setattr(d, "_descargar_url", falso)
    monkeypatch.setattr(d.time, "sleep", lambda s: None)
    return d.descargar_fuentes("fuentes", tmp_path / "fuentes")


_TTF = b"\x00\x01\x00\x00" + bytes(range(256)) * 8


def _entrada(**k) -> dict:
    return {"familia": "F", "archivo": "a.ttf", "sha256": hashlib.sha256(_TTF).hexdigest(), "url": "https://x/y",
            "bytes": len(_TTF), "nucleo": True, **k}


@pytest.mark.parametrize("archivo", ["../AFUERA.ttf", "a/../../AFUERA.ttf", "absoluta"])
def test_f1_archivo_del_manifiesto_no_sale_de_la_carpeta(monkeypatch, tmp_path, archivo):
    """F2-1: el ``archivo`` del manifiesto se unía a la carpeta sin comprobarlo: ``../AFUERA.ttf`` se escribía fuera.
    La ruta absoluta apunta DENTRO de ``tmp_path``: si el arreglo se pierde, la prueba falla sin escribir en otro lado
    (una ruta UNC haría que Windows buscara el servidor en la red)."""
    if archivo == "absoluta":
        archivo = str(tmp_path / "AFUERA.ttf")
    z = _zip([("f.ttf", _TTF)])
    r = _descargar_con(monkeypatch, tmp_path, z, [_entrada(archivo=archivo, miembro="f.ttf",
                                                           sha256_archivo=hashlib.sha256(z).hexdigest())])
    assert r["errores"] and r["descargados"] == 0
    assert not (tmp_path / "AFUERA.ttf").exists()


@pytest.mark.parametrize("miembro", ["../AFUERA.ttf", "/abs.ttf", "C:x.ttf", "\\\\srv\\x.ttf"])
def test_f_miembro_hostil_y_sha_que_no_casa(monkeypatch, tmp_path, miembro):
    z = _zip([(miembro, _TTF)])
    r = _descargar_con(monkeypatch, tmp_path, z, [_entrada(miembro=miembro, sha256_archivo=hashlib.sha256(z).hexdigest())])
    assert r["errores"] and not (tmp_path / "AFUERA.ttf").exists()
    r = _descargar_con(monkeypatch, tmp_path, b"otra cosa", [_entrada()])
    assert r["errores"] and not any(p.is_file() for p in (tmp_path / "fuentes").rglob("*"))


def test_f_bomba_y_url_http(monkeypatch, tmp_path):
    z = _zip([("f.ttf", b"\x00" * (65 << 20))])
    r = _descargar_con(monkeypatch, tmp_path, z, [_entrada(miembro="f.ttf", sha256_archivo=hashlib.sha256(z).hexdigest())])
    assert "pesa" in next(iter(r["errores"].values()))
    import legereocr.motores.descarga as d
    with pytest.raises(d.ErrorDescarga, match="HTTPS"):
        d._abrir("http://127.0.0.1:9/a.ttf")        # se niega antes de conectar


def test_f_manifiesto_real_intacto():
    import json
    from legereocr.motores.descarga import _miembro_seguro
    man = json.loads((RAIZ / "legereocr" / "recursos" / "fuentes_manifiesto.json").read_text(encoding="utf-8"))
    assert all(_miembro_seguro(e["archivo"]) for e in man["entradas"])


# ------------------------------------------------------------------ P: exportación pública

sys.path.insert(0, str(RAIZ / "scripts" / "publicacion"))
solo_con_exportador = pytest.mark.skipif(
    not (RAIZ / "scripts" / "publicacion" / "exportar.py").exists(),
    reason="prueba el exportador de publicación, que no forma parte del árbol público")


def _git(repo: Path, *args, entrada: bytes | None = None) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, input=entrada,
                          capture_output=True, check=True).stdout.decode().strip()


@pytest.fixture
def repo_canario(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / ".gitignore").write_text("salidas/\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "a.md").write_text("# hola\n", encoding="utf-8")
    (repo / "salidas").mkdir()
    (repo / "salidas" / "real.json").write_text('{"x": 1}\n', encoding="utf-8")
    _git(repo, "add", ".gitignore", "docs/a.md")
    _git(repo, "add", "-f", "salidas/real.json")
    _git(repo, "commit", "-q", "-m", "c")
    man = tmp_path / "manifiesto.txt"
    man.write_text("[publico]\n.gitignore\ndocs/\nsalidas/\n../\n", encoding="utf-8")
    return repo, man


@solo_con_exportador
def test_p1_archivo_forzado_en_ruta_ignorada_bloquea(repo_canario, tmp_path):
    """P-1: un ``git add -f`` dentro de una carpeta del ``.gitignore`` (donde vive la evidencia real) se exportaba sin aviso."""
    import exportar as exp
    repo, man = repo_canario
    inf = exp.exportar("HEAD", tmp_path / "out" / "arbol", repo=repo, manifiesto=man, escanear=True)
    assert [x["ruta"] for x in inf["ignorados"]] == ["salidas/real.json"]
    assert any(h["categoria"] == "ignorado" for h in inf["escaner"]["bloqueantes"])


@solo_con_exportador
def test_p2_arbol_con_puntos_no_escribe_fuera(repo_canario, tmp_path):
    """P-2: ``git mktree`` acepta una entrada ``..``; con una regla que la case, el exportador escribía fuera de ``--destino``."""
    import exportar as exp
    repo, man = repo_canario
    blob = _git(repo, "hash-object", "-w", "--stdin", entrada=b"fuera\n")
    sub = _git(repo, "mktree", entrada=f"100644 blob {blob}\tfuera.txt\n".encode())
    raiz = _git(repo, "mktree", entrada=(_git(repo, "ls-tree", "HEAD") + f"\n040000 tree {sub}\t..\n").encode())
    commit = _git(repo, "commit-tree", raiz, "-p", "HEAD", "-m", "puntos")
    with pytest.raises(SystemExit, match="fuera"):
        exp.exportar(commit, tmp_path / "out" / "arbol", repo=repo, manifiesto=man, escanear=False)
    assert not (tmp_path / "out" / "fuera.txt").exists()


@solo_con_exportador
def test_p2_ruta_segura():
    import exportar as exp
    for mala in ("../x", "a/../b", "./a", "a//b", "C:x", "a:b", "a\\b", "/x", "a/\x01"):
        assert not exp.ruta_segura(mala), mala
    for buena in ("docs/a.md", "googlefonts/ofl/x[wdth,wght].ttf", ".gitignore", "a b/c.md"):
        assert exp.ruta_segura(buena), buena
