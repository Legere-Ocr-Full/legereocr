"""Flujos de estructura inflables (/ObjStm y /XRef): medición acotada ANTES de abrir con pdfium o QPDF.

Antes del arreglo estos PDF se abrían: pdfium y QPDF inflaban el flujo entero (1 MB de archivo -> 2.3 GB solo en
``pikepdf.open``). Generadores sintéticos mínimos; relleno chico y el tope bajado por variable para que corran
rápido.
"""
from __future__ import annotations

import io
import time
import zlib

import pikepdf
import pytest

from legereocr import limites
from legereocr.ingesta import estructura, iterar_paginas
from legereocr.ingesta import pdf

RECT = b"0 0 0 rg 100 100 200 50 re f"
MB = 1 << 20


def _pdf_objstm(relleno_mb: int, variante: str = "flate", n: int = 4) -> bytes:
    """Catálogo, árbol y páginas dentro de un /ObjStm con ``relleno_mb`` de espacios (Flate ~1000:1)."""
    objetos = {1: b"<< /Type /Catalog /Pages 2 0 R >>",
               2: b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (3 + k) for k in range(n))
               + b"] /Count %d >>" % n}
    for k in range(n):
        objetos[3 + k] = b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R >>" % (n + 3)
    cab, cuerpo = [], b""
    for num, d in objetos.items():
        cab.append(b"%d %d" % (num, len(cuerpo)))
        cuerpo += d + b"\n"
    cab = b" ".join(cab) + b"\n"
    co = zlib.compressobj(9)
    comp = co.compress(cab + cuerpo) + b"".join(co.compress(b" " * MB) for _ in range(relleno_mb)) + co.flush()
    filtro, tipo, first = b"/FlateDecode", b"/Type /ObjStm", b"/First"
    if variante == "cadena":
        comp, filtro = zlib.compress(comp, 9), b"[/FlateDecode /FlateDecode]"
    elif variante == "tipo_falso":
        tipo = b"/Type /XObject"
    elif variante == "escapes":
        tipo, first = b"/Ty#70e /Obj#53tm", b"/Fir#73t"
    cont, objs, xr = n + 3, n + 4, n + 5
    sal = bytearray(b"%PDF-1.7\n"); desp = {cont: len(sal)}
    sal += b"%d 0 obj\n<< /Length %d >>\nstream\n%s\nendstream\nendobj\n" % (cont, len(RECT), RECT)
    desp[objs] = len(sal)
    sal += (b"%d 0 obj\n<< %s /N %d %s %d /Filter %s /Length %d >>\nstream\n"
            % (objs, tipo, len(objetos), first, len(cab), filtro, len(comp)) + comp + b"\nendstream\nendobj\n")
    desp[xr] = len(sal)
    filas = [b"\x00\x00\x00\x00\xff\xff"]
    for num in range(1, xr + 1):
        filas.append(b"\x02" + objs.to_bytes(4, "big") + bytes([num - 1]) if num in objetos
                     else b"\x01" + desp[num].to_bytes(4, "big") + b"\x00")
    xref, fx = b"".join(filas), b""
    if variante == "xref_bomba":
        xz = zlib.compressobj(9)
        xref = xz.compress(xref) + b"".join(xz.compress(b"\x00" * MB) for _ in range(relleno_mb)) + xz.flush()
        fx = b"/Filter /FlateDecode "
    sx = desp[xr] + (7 if variante == "sin_xref" else 0)          # startxref roto: reconstrucción
    sal += (b"%d 0 obj\n<< /Type /XRef /Size %d /W [1 4 1] /Root 1 0 R %s/Length %d >>\nstream\n"
            % (xr, xr + 1, fx, len(xref)) + xref + b"\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % sx)
    return bytes(sal)


@pytest.fixture(autouse=True)
def tope_bajo(monkeypatch):
    monkeypatch.setenv(limites.VAR_MAX_ESTRUCTURA, str(8 * MB))
    estructura._CACHE.clear()
    yield
    estructura._CACHE.clear()


def _escribir(tmp_path, datos: bytes, nombre="h.pdf"):
    ruta = tmp_path / nombre
    ruta.write_bytes(datos)
    return ruta


@pytest.mark.parametrize("variante", ["flate", "tipo_falso", "escapes", "xref_bomba", "sin_xref"])
def test_flujo_de_estructura_inflable_se_rechaza_antes_de_abrir(tmp_path, variante):
    ruta = _escribir(tmp_path, _pdf_objstm(24, variante))
    t = time.perf_counter()
    with pytest.raises(limites.SeguridadError, match="estructura"):
        list(iterar_paginas(ruta))
    assert time.perf_counter() - t < 5
    with pytest.raises(limites.SeguridadError):                 # QPDF (medición, firmas): la misma barrera
        pdf._abrir_qpdf(ruta, None, None)


def test_cadena_de_filtros_se_rechaza_sin_inflar(tmp_path):
    ruta = _escribir(tmp_path, _pdf_objstm(24, "cadena"))
    assert ruta.stat().st_size < 4096                           # 24 MB en menos de 4 KB
    with pytest.raises(limites.SeguridadError, match="filtro no admitido"):
        list(iterar_paginas(ruta))


def test_bajo_el_tope_se_abre_igual_y_mide_una_vez(tmp_path, monkeypatch):
    ruta = _escribir(tmp_path, _pdf_objstm(2))                 # 2 MB < 8 MB: un PDF legítimo con /ObjStm
    llamadas = []
    original = estructura.medir
    monkeypatch.setattr(estructura, "medir", lambda *a: llamadas.append(a) or original(*a))
    paginas = list(iterar_paginas(ruta))
    assert len(paginas) == 4 and all(p.imagen is not None for p in paginas)
    assert len(llamadas) == 1                                   # caché por ruta, tamaño y mtime
    assert 2 * MB < estructura.inflado_medido(ruta) < 3 * MB


def test_tope_cero_desactiva(tmp_path, monkeypatch):
    monkeypatch.setenv(limites.VAR_MAX_ESTRUCTURA, "0")
    ruta = _escribir(tmp_path, _pdf_objstm(24))
    assert len(list(iterar_paginas(ruta))) == 4


def test_pdf_con_objstm_de_qpdf_y_cifrado_pasa(tmp_path):
    with pikepdf.new() as doc:
        for _ in range(30):
            doc.add_blank_page(page_size=(612, 792))
        buf = io.BytesIO()
        doc.save(buf, object_stream_mode=pikepdf.ObjectStreamMode.generate,
                 encryption=pikepdf.Encryption(owner="x", user="", R=6))
    ruta = _escribir(tmp_path, buf.getvalue())
    res = estructura.medir(ruta, 8 * MB)
    assert res["flujos"] >= 2 and res["cifrado"] and not res["excede"] and res["error"] is None
    assert res["cifrados_sin_medir"] >= 1                       # /ObjStm cifrado: sin medir (residuo de §4)
    assert len(list(iterar_paginas(ruta))) == 30


def test_tokenizador_sin_retroceso_exponencial_y_presupuesto():
    t = time.perf_counter()
    assert estructura._RE_TOKEN.match(b" " * 200_000, 0) is None
    assert estructura._RE_TOKEN.match(b"%" * 200_000, 0) is None
    res = estructura.medir(b"%PDF-1.7\n" + b"/W (" * 200_000 + b"(" * 500_000, 8 * MB)
    assert time.perf_counter() - t < 5
    assert not res["excede"]


def test_cadena_larga_en_datos_binarios_es_barata():
    datos = b"%PDF-1.7\n/W (" + bytes(range(256)).replace(b")", b"").replace(b"\\", b"") * 80_000 + b"\n"
    t = time.perf_counter()
    estructura.medir(datos, 8 * MB)
    assert time.perf_counter() - t < 1.0                       # antes: un bucle por byte en Python
