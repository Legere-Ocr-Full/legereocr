"""Auditoría de seguridad: fuentes del sistema en PDF/A, texto alternativo del Word y banderas de imagen.

Cada prueba de ataque falla con el código anterior y pasa con el arreglo; las de uso legítimo muestran que la salida
normal no cambia. 
"""

from __future__ import annotations

import io
import struct
import threading
import time
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pikepdf
import pytest
from pikepdf import Array, Dictionary, Name, Pdf

from legereocr.salidas import pdfa_fuentes as pf


# ------------------------------------------------------------------ D4-1 a D4-3: fuentes del sistema en PDF/A

def _ttf_falso(ruta: Path, fs_type: int) -> Path:
    """Un archivo con la cabecera y la tabla OS/2 de un TTF (lo único que lee ``_fs_type``), con el ``fsType`` pedido."""
    os2 = struct.pack(">HhHHH", 4, 500, 400, 5, fs_type) + b"\0" * 86
    cabecera = struct.pack(">IHHHH", 0x00010000, 1, 16, 0, 0)
    registro = struct.pack(">4sIII", b"OS/2", 0, 12 + 16, len(os2))
    ruta.write_bytes(cabecera + registro + os2)
    return ruta


def _pdf_con_fuentes(n: int, nombre: str = "Arial") -> Pdf:
    pdf = Pdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    pdf.pages[0].Resources = Dictionary(Font=Dictionary({
        "/F%d" % i: pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.TrueType, BaseFont=Name("/" + nombre),
                                                 Encoding=Name.WinAnsiEncoding)) for i in range(n)}))
    return pdf


@pytest.fixture
def arial_permitida(tmp_path, monkeypatch):
    """``arial.ttf`` falso con ``fsType`` 8 (edición) y sin fontTools en juego: el archivo va tal cual."""
    carpeta = tmp_path / "fuentes"
    carpeta.mkdir()
    _ttf_falso(carpeta / "arial.ttf", 0x0008)
    monkeypatch.setattr(pf, "_carpetas", lambda: [carpeta])
    monkeypatch.setattr(pf, "_bytes_fuente", lambda ruta, recortar=True: (ruta.read_bytes(), None))
    return carpeta


def test_d4_1_las_fuentes_iguales_comparten_un_solo_fontfile2(arial_permitida):
    """Antes: un ``FontFile2`` por fuente; 20 000 fuentes Arial sin incrustar en 232 KB daban un PDF de 1.1 GB."""
    pdf = _pdf_con_fuentes(300)
    assert pf.preparar_pdfa(pdf)["fuentes"] == 300
    flujos = {f.FontDescriptor.FontFile2.objgen for f in pdf.pages[0].Resources.Font.values()}
    assert len(flujos) == 1
    salida = io.BytesIO()
    pdf.save(salida)
    assert len(salida.getvalue()) < 200_000


def test_d4_1_cada_estilo_lleva_su_archivo(tmp_path, monkeypatch):
    carpeta = tmp_path / "f"
    carpeta.mkdir()
    for nombre in ("arial.ttf", "arialbd.ttf"):
        _ttf_falso(carpeta / nombre, 0)
    monkeypatch.setattr(pf, "_carpetas", lambda: [carpeta])
    monkeypatch.setattr(pf, "_bytes_fuente", lambda ruta, recortar=True: (ruta.read_bytes() + ruta.name.encode(), None))
    pdf = _pdf_con_fuentes(2)
    pdf.pages[0].Resources.Font.F1.BaseFont = Name("/Arial,Bold")
    assert pf.preparar_pdfa(pdf)["fuentes"] == 2
    fuentes = pdf.pages[0].Resources.Font
    assert fuentes.F0.FontDescriptor.FontFile2.read_bytes().endswith(b"\0arial.ttf")
    assert fuentes.F1.FontDescriptor.FontFile2.read_bytes().endswith(b"arialbd.ttf")


def _pdf_cadena(n: int) -> Pdf:
    pdf = Pdf.new()
    actual = Dictionary(Font=Dictionary(F0=pdf.make_indirect(Dictionary(Type=Name.Font, Subtype=Name.TrueType,
                                                                        BaseFont=Name.Arial))))
    for _ in range(n):
        x = pikepdf.Stream(pdf, b"")
        x.Type, x.Subtype, x.BBox, x.Resources = Name.XObject, Name.Form, Array([0, 0, 1, 1]), actual
        actual = Dictionary(XObject=Dictionary(X0=pdf.make_indirect(x)))
    pdf.add_blank_page(page_size=(612, 792))
    pdf.pages[0].Resources = actual
    return pdf


def test_d4_2_cadena_de_formularios_no_agota_la_recursion(arial_permitida):
    """Antes: ``RecursionError`` con 3000 formularios anidados y ``pdf_buscable(pdfa=True)`` fallaba entero."""
    assert pf.preparar_pdfa(_pdf_cadena(3000))["fuentes"] == 1


@pytest.mark.parametrize("recursos", ["font_arreglo", "font_entero", "xobject_arreglo", "recursos_entero", "anotaciones"])
def test_d4_2_recursos_malformados_no_tumban_el_pdfa(arial_permitida, recursos):
    """Antes: ``TypeError``/``AttributeError`` (``items()`` de un arreglo, ``.get`` de un entero)."""
    pdf = Pdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    pg = pdf.pages[0]
    if recursos == "font_arreglo":
        pg.Resources = Dictionary(Font=Array([1, 2]))
    elif recursos == "font_entero":
        pg.Resources = Dictionary(Font=5)
    elif recursos == "xobject_arreglo":
        pg.Resources = Dictionary(XObject=Array([1]))
    elif recursos == "recursos_entero":
        pg.Resources = 7
    else:
        pg.Annots = Array([5, Dictionary(AP=7), Dictionary(AP=Dictionary(N=Name.X)), Dictionary(AP=Dictionary(N=Dictionary(On=3)))])
    assert pf.preparar_pdfa(pdf) == {"interpolate": 0, "fuentes": 0}


def test_d4_2_apariencia_con_estados_tambien_se_recorre(arial_permitida):
    pdf = Pdf.new()
    pdf.add_blank_page(page_size=(612, 792))
    estado = pikepdf.Stream(pdf, b"")
    estado.Resources = Dictionary(Font=Dictionary(F0=pdf.make_indirect(Dictionary(
        Type=Name.Font, Subtype=Name.TrueType, BaseFont=Name.Arial))))
    pdf.pages[0].Annots = Array([pdf.make_indirect(Dictionary(Type=Name.Annot, AP=Dictionary(N=Dictionary(On=pdf.make_indirect(estado)))))])
    assert pf.preparar_pdfa(pdf)["fuentes"] == 1


@pytest.mark.parametrize("fs, esperado", [(0x0000, (True, True)), (0x0004, (True, True)), (0x0008, (True, True)),
                                          (0x0002, (False, False)), (0x0200, (False, False)), (0x0208, (False, False)),
                                          (0x0108, (True, False)), (0x0006, (True, True))])
def test_d4_3_fstype_decide_si_se_incrusta_y_si_se_recorta(tmp_path, fs, esperado):
    assert pf._incrustable(_ttf_falso(tmp_path / "f.ttf", fs)) == esperado


def test_d4_3_fuente_restringida_no_se_incrusta(tmp_path, monkeypatch, caplog):
    """Antes: cualquier archivo con el nombre esperado se incrustaba, aunque su ``fsType`` lo prohibiera."""
    carpeta = tmp_path / "f"
    carpeta.mkdir()
    _ttf_falso(carpeta / "arial.ttf", 0x0002)
    monkeypatch.setattr(pf, "_carpetas", lambda: [carpeta])
    pdf = _pdf_con_fuentes(1)
    with caplog.at_level("WARNING", logger="legereocr.salidas.pdfa_fuentes"):
        assert pf.preparar_pdfa(pdf)["fuentes"] == 0
    assert "/FontDescriptor" not in pdf.pages[0].Resources.Font.F0
    assert "no se incrusta" in caplog.text


def test_d4_3_archivo_enorme_o_ilegible_no_se_lee(tmp_path, monkeypatch):
    ruta = _ttf_falso(tmp_path / "f.ttf", 0)
    monkeypatch.setattr(pf, "_MAX_BYTES_FUENTE", ruta.stat().st_size - 1)
    assert pf._incrustable(ruta) == (False, False)
    (tmp_path / "corto.ttf").write_bytes(b"\0\1")
    assert pf._incrustable(tmp_path / "corto.ttf") == (False, False)


def test_d4_3_las_fuentes_del_sistema_permiten_incrustar():
    """Uso legítimo: las que el módulo busca (Windows o Liberation) permiten incrustar y recortar (``fsType`` 0 u 8)."""
    rutas = [r for fam in pf._ARCHIVOS for est in range(4) if (r := pf._buscar(fam, est)) is not None]
    if not rutas:
        pytest.skip("sin fuentes del sistema en este equipo")
    assert all(pf._incrustable(r) == (True, True) for r in rutas)


# ------------------------------------------------------------------ D4-4: texto alternativo del Word

@pytest.mark.parametrize("alt, esperado", [("a\x00b", "ab"), ("a\x01\x0b\x1fb", "ab"), ("a\ud800b", "ab"),
                                           ("‮abc⁦", "abc"), ("x]]><y&z", "x]]><y&z")])
def test_d4_4_texto_alternativo_saneado(alt, esperado):
    """Antes: ``ValueError`` (controles, NUL) o ``UnicodeEncodeError`` (sustituto suelto) y el Word no se escribía."""
    docx = pytest.importorskip("docx")
    import cv2

    from legereocr.salidas import word

    png = cv2.imencode(".png", np.full((8, 8, 3), 255, np.uint8))[1].tobytes()
    d = docx.Document()
    run = d.add_paragraph().add_run()
    run.add_picture(io.BytesIO(png))
    word._texto_alt(run, NS(figura=NS(alt=alt)))
    salida = io.BytesIO()
    d.save(salida)
    with zipfile.ZipFile(salida) as z:
        assert docx.Document(io.BytesIO(salida.getvalue())) is not None
        xml = z.read("word/document.xml").decode("utf-8")
    assert 'descr="%s"' % esperado.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") in xml


def _documento_manuscrito(texto: str):
    from legereocr.tipos import Documento, Linea, Pagina, Palabra, Transformacion
    img = np.full((1100, 850, 3), 255, np.uint8)
    lineas = []
    for i in range(6):
        y = 100 + 60 * i
        img[y + 5:y + 30, 100:600] = 40
        caja = (100.0, float(y), 600.0, y + 35.0)
        lineas.append(Linea(texto if i == 0 else "renglon %d" % i, caja, 0.35, [Palabra("renglon", caja, 0.35)]))
    return Documento([Pagina(0, 850, 1100, lineas, Transformacion())], "manuscrito.png", "prueba"), {0: img}


def test_d4_4_y_d4_7_word_de_renglones_hostiles_y_memoria_de_la_maqueta(tmp_path):
    """El Word de una página manuscrita cuyo renglón trae NUL se escribe (antes ``ValueError``) y, al terminar, la memoria de
    la maqueta no retiene la página ni su imagen en el hilo (antes, la última página de cada hilo quedaba viva)."""
    pytest.importorskip("docx")
    from legereocr.salidas import maqueta
    from legereocr.salidas.word import documento_a_word

    doc, imagenes = _documento_manuscrito("Total\x00 202600000926 \ud800")
    documento_a_word(doc, tmp_path / "s.docx", imagenes, modelos_dir=tmp_path)
    with zipfile.ZipFile(tmp_path / "s.docx") as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert "Total 202600000926 " in xml
    assert getattr(maqueta._MEMO, "v", None) is None


# ------------------------------------------------------------------ D4-5 y D4-6: bandera JPEG y rec escalonado

class _Corte(Exception):
    pass


def _nucleo_falso(api):
    falso = NS(_asegurar_motores=lambda: (None, None, NS(pagina=lambda im: 0)), _cjk=False, _modelos_dir=None,
               _auto_recibo_directo=False, _sin_pre=False)
    falso._pagina_leida = types.MethodType(api._LegereNucleo._pagina_leida, falso)
    return falso


def test_d4_5_el_hijo_de_tickets_no_le_borra_la_bandera_a_la_pagina(monkeypatch):
    """La ruta directa de tickets lee la página con un hijo en el MISMO hilo; antes el hijo dejaba ``_JPEG_BLOQUES`` en
    ``False`` y, si no se confirmaba, la página bloqueada seguía sin su bandera."""
    from legereocr import api

    def cortar():
        raise _Corte
    monkeypatch.setattr(api, "_pre_activo", cortar)
    img = np.full((80, 80, 3), 255, np.uint8)
    ficha = api._JPEG_BLOQUES.set(True)
    try:
        with pytest.raises(_Corte):
            api._LegereNucleo._pagina_ocr(_nucleo_falso(api), NS(cargar_imagen=lambda: img), {}, None,
                                          _previo=(img, 0, {}, 0.0, {}))
        assert api._JPEG_BLOQUES.get() is True
    finally:
        api._JPEG_BLOQUES.reset(ficha)


def test_d4_5_la_bandera_no_sobrevive_a_la_pagina_en_el_hilo(monkeypatch):
    """Un hilo del pool que lee una página bloqueada vuelve a ``False`` al terminarla (también si falla)."""
    from legereocr import api, pre

    def cortar():
        raise _Corte
    monkeypatch.setattr(api, "_pre_activo", cortar)
    monkeypatch.setattr(api, "giro_verificado_activo", lambda: False)
    monkeypatch.setattr(pre, "diagnosticar", lambda *a, **k: {})
    monkeypatch.setattr(pre.jpeg, "aplicar", lambda im: (im, {"blocosidad": 9.0, "desbloqueada": True}))
    vista: dict = {}
    img = np.full((80, 80, 3), 255, np.uint8)

    def hilo():
        try:
            api._LegereNucleo._pagina_ocr(_nucleo_falso(api), NS(cargar_imagen=lambda: img), {}, None)
        except _Corte:
            vista["durante"] = "corte"
        vista["despues"] = api._JPEG_BLOQUES.get()
    t = threading.Thread(target=hilo)
    t.start()
    t.join(30)
    assert vista == {"durante": "corte", "despues": False}


def test_d4_6_rec_escalonado_se_publica_ya_cargado(monkeypatch, tmp_path):
    """Antes: ``_rec_jpeg`` pasaba a ``False`` ANTES de cargar el modelo y las páginas de otros hilos que llegaban durante la
    carga se quedaban sin lectura escalonada (el resultado dependía del orden de los hilos)."""
    from legereocr import api

    (tmp_path / "rec.onnx").write_bytes(b"x")

    class RecLento:
        def __init__(self, *a, **k):
            time.sleep(0.4)
    monkeypatch.setattr(api, "ruta_modelo", lambda clave, d: tmp_path / "rec.onnx")
    monkeypatch.setattr(api, "nombre_charset", lambda clave: "no.txt")
    monkeypatch.setattr(api, "Reconocedor", RecLento)
    falso = NS(_rec_jpeg=None, _candado_motores=threading.Lock(), _modelos_dir=tmp_path,
               _perfil=NS(rec_modelo="rec_latin"), _permitidos_rec=lambda clave: None,
               _verificar_abierto=lambda: None)
    vistos: list = []

    def pedir():
        vistos.append(api._LegereNucleo._rec_escalonado(falso))
    hilos = [threading.Thread(target=pedir) for _ in range(4)]
    hilos[0].start()
    time.sleep(0.1)
    for h in hilos[1:]:
        h.start()
    for h in hilos:
        h.join(30)
    assert len(vistos) == 4 and all(isinstance(v, RecLento) for v in vistos) and len({id(v) for v in vistos}) == 1


def test_d4_6_tras_cerrar_no_se_carga(monkeypatch, tmp_path):
    from legereocr import api
    monkeypatch.setattr(api, "Reconocedor", lambda *a, **k: pytest.fail("no debe cargarse tras cerrar()"))
    def cerrado():
        raise api.LegereCerradoError("Legere cerrado")
    falso = NS(_rec_jpeg=False, _candado_motores=threading.Lock(), _verificar_abierto=cerrado)
    with pytest.raises(api.LegereCerradoError):      # tras cerrar() la carga perezosa da error de entorno
        api._LegereNucleo._rec_escalonado(falso)


# ------------------------------------------------------------------ D4-8: estado del documento en curso del Word

def test_d4_8_titulos_y_fuentes_del_word_son_del_hilo():
    """Antes: ``_NIVELES_TITULO`` y ``_FUENTES_CON_ALT`` eran ``dict`` del módulo: dos Word a la vez en hilos distintos se
    pisaban los niveles de título (por texto) y los nombres de fuente del otro documento."""
    from legereocr.salidas import word as w
    w._NIVELES_TITULO.clear()
    w._NIVELES_TITULO.update({"titulo del documento a": 1})
    w._FUENTES_CON_ALT["FuenteDeA"] = ("Arial", "sans")
    visto = {}

    def otro():
        visto["nivel"] = w._NIVELES_TITULO.get("titulo del documento a")
        visto["fuentes"] = dict(w._FUENTES_CON_ALT)
        w._NIVELES_TITULO.update({"de b": 2})
    t = threading.Thread(target=otro)
    t.start()
    t.join(10)
    try:
        assert visto == {"nivel": None, "fuentes": {}}
        assert dict(w._FUENTES_CON_ALT) == {"FuenteDeA": ("Arial", "sans")} and "de b" not in w._NIVELES_TITULO
    finally:
        w._NIVELES_TITULO.clear()
        w._FUENTES_CON_ALT.clear()


# ------------------------------------------------------------------ D4-9: desbloqueo JPEG de una imagen enorme

def _bloques(forma, semilla=1):
    rng = np.random.default_rng(semilla)
    hb, wb = -(-forma[0] // 8), -(-forma[1] // 8)
    base = np.kron(rng.integers(150, 175, (hb, wb), dtype=np.uint8), np.ones((8, 8), np.uint8))[:forma[0], :forma[1]]
    return np.ascontiguousarray(np.broadcast_to(base[..., None], forma)) if len(forma) == 3 else base


@pytest.mark.parametrize("forma", [(1203, 917, 3), (1203, 917), (64, 5000, 3), (5000, 70, 3), (13, 900, 3)])
@pytest.mark.parametrize("px", [1, 50_000, 300_000])
def test_d4_9_desbloqueo_por_franjas_da_los_mismos_bytes(monkeypatch, forma, px):
    from legereocr.pre import jpeg
    img = _bloques(forma)
    entera = jpeg._desbloqueo_entero(img, 40.0, 14.0, 12.0, 2)
    assert (entera != img).sum() > 0.2 * img.size
    monkeypatch.setattr(jpeg, "_PX_FRANJA", px)
    por_franjas = jpeg._desbloqueo_por_franjas(img, 40.0, 14.0, 12.0, 2)
    assert por_franjas.dtype == entera.dtype and np.array_equal(por_franjas, entera)


def test_d4_9_sobre_el_tope_de_trabajo_va_por_franjas(monkeypatch):
    from legereocr.pre import foto, jpeg
    img = _bloques((300, 200, 3))
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 100)
    monkeypatch.setattr(jpeg, "_PX_FRANJA", 64 * 200)
    llamadas = []
    original = jpeg._desbloqueo_entero
    monkeypatch.setattr(jpeg, "_desbloqueo_entero", lambda im, *a: llamadas.append(im.shape[0]) or original(im, *a))
    out = jpeg.desbloqueo_borde(img)
    assert max(llamadas) <= 64 + 2 * jpeg._HALO_FRANJA and len(llamadas) == 5
    monkeypatch.setattr(foto, "lado_maximo_pre", lambda: 10_000)
    assert np.array_equal(out, jpeg.desbloqueo_borde(img))
