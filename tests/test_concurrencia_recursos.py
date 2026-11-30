"""Concurrencia y recursos: cierres deterministas, gc en cualquier hilo y cerrar() con páginas en vuelo.

Regresiones de la auditoría de concurrencia del 18-oct-2026 (H1-H8). Sin modelos:
PDFs sintéticos de PIL/pikepdf y motores falsos.
"""

from __future__ import annotations

import gc
import hashlib
import os
import subprocess
import sys
import textwrap
import threading
import time
import weakref
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pikepdf
import pytest
from PIL import Image, ImageDraw

import legereocr.api as api
import legereocr.tablas as mod_tablas
from legereocr import Legere, ingesta
from legereocr.api import LegereCerradoError, ModelosFaltantesError
from legereocr.ingesta import pdf
from legereocr.ingesta.pdf import PaginaCruda
from legereocr.motores.descarga import ruta_modelo
from legereocr.paralelo import PoolPaginas


@contextmanager
def _sin_gc():
    """Sin gc: lo que se cierre, se cierra por conteo de referencias (determinista)."""
    gc.disable()
    try:
        yield
    finally:
        gc.enable()


def _pdf_escaneado(ruta, paginas=4):
    imgs = []
    for k in range(paginas):
        im = Image.new("RGB", (400, 500), "white")
        ImageDraw.Draw(im).text((40, 40), f"Contrato 202600000926 pagina {k}", fill="black")
        imgs.append(im)
    imgs[0].save(ruta, save_all=True, append_images=imgs[1:], resolution=150)
    return ruta


def _pdf_nativo(ruta, paginas=10):
    with pikepdf.new() as doc:
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica))
        for k in range(paginas):
            texto = "".join(f"1 0 0 1 50 {700 - 20 * j} Tm (Renglon {j} de la pagina {k} "
                            f"contrato 202600000926) Tj " for j in range(4))
            pagina = pikepdf.Page(pikepdf.Dictionary(
                Type=pikepdf.Name.Page, MediaBox=[0, 0, 612, 792],
                Resources=pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente)),
                Contents=doc.make_stream(f"BT /F1 11 Tf {texto} ET".encode())))
            doc.pages.append(pagina)
        doc.save(ruta)
    return ruta


def _borrable(ruta) -> bool:
    try:
        os.remove(ruta)
        return True
    except PermissionError:
        return False


# ------------------------------------------------------------- H1: mapear abandonado

def test_mapear_abandonado_no_espera_las_paginas_en_vuelo():
    en_vuelo = threading.Event()

    def lenta(x):
        if x:                                     # la primera sale ya; las demás quedan en vuelo
            en_vuelo.set()
            time.sleep(0.8)
        return x

    gen = PoolPaginas(2, ram_minima_mb=0).mapear(range(6), lenta)
    assert next(gen) == 0
    assert en_vuelo.wait(5)
    t0 = time.monotonic()
    gen.close()                                   # lo que hace el gc al recogerlo
    assert time.monotonic() - t0 < 0.4


def test_mapear_completo_sigue_esperando():
    assert list(PoolPaginas(3, ram_minima_mb=0).mapear(range(7), lambda x: x * 2)) == [
        0, 2, 4, 6, 8, 10, 12]


def test_iterador_en_ciclo_recogido_con_candado_tomado_no_cuelga(tmp_path):
    """El gc recoge un iterar() abandonado en un ciclo mientras este hilo tiene el
    candado de pdfium que la página en vuelo necesita (antes: cuelgue eterno)."""
    script = textwrap.dedent(f"""
        import gc, time, pathlib
        gc.disable()
        from legereocr import Legere
        from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM
        vacio = pathlib.Path({str(tmp_path)!r})
        ocr = Legere(modelos_dir=vacio, workers=2)
        def falso(cruda):
            if cruda == 0:
                return cruda
            time.sleep(0.5)
            with _BLOQUEO_PDFIUM:
                pass
            return cruda
        ocr._procesar_pagina = falso
        def usuario():
            it = ocr._paginas_desde_crudas(iter(range(6)))
            primera = next(it)
            error = ValueError(primera)
            raise error
        try:
            usuario()
        except ValueError:
            pass
        with _BLOQUEO_PDFIUM:
            gc.collect()
        print("SIN CUELGUE")
    """)
    salida = subprocess.run([sys.executable, "-c", script], capture_output=True,
                            text=True, timeout=60)
    assert salida.returncode == 0, salida.stderr[-2000:]
    assert "SIN CUELGUE" in salida.stdout


# ------------------------------------------------- H2: el PDF no queda abierto tras el error

@pytest.mark.parametrize("consumidor", ["analizar", "pdf_transcrito", "presentable"])
def test_pdf_se_puede_borrar_tras_modelos_faltantes(tmp_path, consumidor):
    origen = _pdf_escaneado(tmp_path / "subida.pdf")
    vacio = tmp_path / "modelos"
    vacio.mkdir()
    ocr = Legere(modelos_dir=vacio, workers=2)
    with _sin_gc():
        with pytest.raises(ModelosFaltantesError):
            if consumidor == "analizar":
                ocr.analizar(origen)
            elif consumidor == "pdf_transcrito":
                ocr.pdf_transcrito(origen, tmp_path / "t.pdf")
            else:
                ocr.pdf_buscable(origen, tmp_path / "b.pdf", modo="presentable")
        assert _borrable(origen), "el PDF quedó abierto tras la excepción (WinError 32)"


# --------------------------------------------- H3: ningún PdfDocument cruza un yield

def test_iterador_sin_arrancar_no_retiene_el_pdf(tmp_path):
    origen = _pdf_escaneado(tmp_path / "a.pdf")
    with _sin_gc():
        it = ingesta.iterar_paginas(origen)       # valida eager, pero no deja nada abierto
        assert _borrable(origen)
        del it


def test_pdf_cerrado_entre_paginas(tmp_path):
    origen = _pdf_escaneado(tmp_path / "a.pdf")
    with _sin_gc():
        it = ingesta.iterar_paginas(origen)
        primera = next(it)
        assert primera.imagen_cargada
        assert _borrable(origen)                   # a mitad de la iteración
        it.close()


def test_cerrar_el_generador_no_toca_pdfium(tmp_path):
    """Con el candado de pdfium en otro hilo, cerrar el generador no lo espera (antes:
    el cierre tocaba pdfium; desde el gc lo hacía sin el candado)."""
    origen = _pdf_escaneado(tmp_path / "a.pdf")
    it = ingesta.iterar_paginas(origen)
    next(it)
    tomado, soltar = threading.Event(), threading.Event()

    def otro_hilo():
        with pdf._BLOQUEO_PDFIUM:
            tomado.set()
            soltar.wait(5)

    hilo = threading.Thread(target=otro_hilo, daemon=True)
    hilo.start()
    tomado.wait(5)
    t0 = time.monotonic()
    it.close()
    duracion = time.monotonic() - t0
    soltar.set()
    hilo.join(5)
    assert duracion < 1.0


def test_lotes_nativos_amortizan_las_aperturas(tmp_path, monkeypatch):
    origen = _pdf_nativo(tmp_path / "n.pdf", paginas=12)
    aperturas = []
    original = pdf._abrir

    def contar(*args, **kwargs):
        aperturas.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pdf, "_abrir", contar)
    it = ingesta.iterar_paginas(origen)
    assert len(aperturas) == 1                     # validación eager
    paginas = list(it)
    assert [p.indice for p in paginas] == list(range(12))
    assert all(p.texto_nativo for p in paginas)
    assert len(aperturas) == 1 + 4                 # lotes 1, 2, 4, 5 (documento barato: sin ventana)


def test_lote_se_corta_en_la_pagina_escaneada(tmp_path, monkeypatch):
    origen = _pdf_escaneado(tmp_path / "e.pdf", paginas=3)
    aperturas = []
    original = pdf._abrir
    monkeypatch.setattr(pdf, "_abrir", lambda *a, **k: aperturas.append(1) or original(*a, **k))
    lotes = []
    original_lote = pdf._leer_lote

    def leer(*args):
        lote = original_lote(*args)
        lotes.append(len(lote))
        return lote

    monkeypatch.setattr(pdf, "_leer_lote", leer)
    paginas = list(ingesta.iterar_paginas(origen))
    assert all(p.imagen_cargada for p in paginas)
    assert lotes == [1, 1, 1, 0]   # una imagen renderizada por lote, nunca más
    assert len(aperturas) == 1 + 3                 # documento barato: reabre por lote, sin copia en memoria


# ---------------------------------------- H4: cerrar() con páginas en vuelo

@pytest.fixture
def motores_falsos(tmp_path, monkeypatch):
    for clave in ("det_v6_tiny", "det_mobile", "det_server", "rec_latin", "ori_pagina",
                  "ori_linea", "layout_s", "tabla_slanet"):
        ruta_modelo(clave, tmp_path).touch()       # solo pasan los is_file()
    creados = []

    class Falso:
        def __init__(self, *a, **k):
            creados.append(type(self).__name__)

        def _cerrar(self):
            pass

    for nombre in ("Detector", "Reconocedor", "Orientacion"):
        monkeypatch.setattr(api, nombre, type(nombre, (Falso,), {}))
    return tmp_path, creados


def _cruda():
    return PaginaCruda(indice=0, texto_nativo=None, ancho_pt=100.0, alto_pt=100.0,
                       dpi_efectivo=150, _imagen=np.full((64, 64, 3), 255, np.uint8))


def test_cargas_perezosas_no_resucitan_tras_cerrar(motores_falsos):
    carpeta, creados = motores_falsos
    ocr = Legere(modelos_dir=carpeta)
    ocr._asegurar_motores()
    assert len(creados) == 3
    ocr.cerrar()
    for carga in (ocr._asegurar_motores, ocr._asegurar_detector_escalada, ocr._asegurar_beam,
                  ocr._asegurar_orden_red, ocr._extractor_formulas):
        with pytest.raises(LegereCerradoError):
            carga()
    assert len(creados) == 3                       # nada se reconstruyó
    assert ocr._motores is None and ocr._formulas is None
    assert isinstance(LegereCerradoError("x"), RuntimeError)   # contrato previo intacto


def test_pagina_en_vuelo_tras_cerrar_es_error_de_entorno(motores_falsos, monkeypatch):
    monkeypatch.setenv("LEGERE_BLANCO", "0")      # la página de prueba está en blanco: aquí debe pasar por el OCR
    carpeta, _ = motores_falsos
    ocr = Legere(modelos_dir=carpeta)

    def ocr_que_ve_el_cierre(cruda, base, hotwords=None):
        ocr.cerrar()                               # otro hilo cierra a mitad de página
        raise RuntimeError("Detector cerrado")

    ocr._pagina_ocr = ocr_que_ve_el_cierre
    with pytest.raises(LegereCerradoError, match="en vuelo"):
        list(ocr._paginas_desde_crudas(iter([_cruda()])))


def test_pagina_que_arranca_tras_cerrar_no_carga_modelos(motores_falsos):
    carpeta, creados = motores_falsos
    ocr = Legere(modelos_dir=carpeta)
    ocr.cerrar()
    with pytest.raises(LegereCerradoError):
        ocr._procesar_pagina(_cruda())
    assert creados == []


# ------------------------------------- H5: el caché de extractores de tablas no crece

@pytest.fixture
def extractor_falso(monkeypatch):
    vivos = []

    class ExtractorFalso:
        al_crear = None

        def __init__(self, modelos_dir, perfil):
            self.perfil = perfil
            vivos.append(weakref.ref(self))
            if ExtractorFalso.al_crear is not None:
                ExtractorFalso.al_crear()

        def extraer(self, lineas, imagen, umbral):
            return []

    monkeypatch.setattr(mod_tablas, "ExtractorTablas", ExtractorFalso)
    return ExtractorFalso, vivos


def _con_tablas(ocr):
    ocr._adjuntar_tablas(api._pagina_error(0, ValueError("x"), {}),
                         np.zeros((8, 8, 3), np.uint8))


def test_cerrar_suelta_el_extractor_de_tablas(motores_falsos, extractor_falso):
    carpeta, _ = motores_falsos
    _, vivos = extractor_falso
    antes = len(mod_tablas._extractores)
    for _ in range(3):
        ocr = Legere(modelos_dir=carpeta)
        _con_tablas(ocr)
        assert len(mod_tablas._extractores) == antes + 1
        ocr.cerrar()
        assert len(mod_tablas._extractores) == antes
    gc.collect()
    assert len(vivos) == 3 and all(r() is None for r in vivos)


def test_instancia_sin_cerrar_suelta_el_extractor_al_morir(motores_falsos, extractor_falso):
    carpeta, _ = motores_falsos
    antes = len(mod_tablas._extractores)
    ocr = Legere(modelos_dir=carpeta)
    _con_tablas(ocr)
    assert len(mod_tablas._extractores) == antes + 1
    del ocr
    gc.collect()
    assert len(mod_tablas._extractores) == antes


def test_extractor_recreado_durante_cerrar_no_queda_huerfano(motores_falsos, extractor_falso):
    """Peor orden: cerrar() suelta el caché ANTES de que la página en vuelo publique
    el extractor que estaba creando."""
    carpeta, _ = motores_falsos
    clase, _ = extractor_falso
    antes = len(mod_tablas._extractores)
    ocr = Legere(modelos_dir=carpeta)
    clase.al_crear = ocr.cerrar
    with pytest.raises(LegereCerradoError):
        _con_tablas(ocr)
    assert len(mod_tablas._extractores) == antes


# ------------------------------------------------- H6: cierre de sesiones OpenVINO

def test_openvino_cierre_concurrente_descuenta_una_vez(monkeypatch):
    from legereocr.motores import openvino_motor as ov

    centinela = object()
    monkeypatch.setattr(ov, "_core", centinela)
    monkeypatch.setattr(ov, "_vivas", 2)           # esta sesión + otra viva
    recolecciones = []
    monkeypatch.setattr(gc, "collect", lambda *a: recolecciones.append(1) or 0)
    sesion = object.__new__(ov.SesionOpenVINO)
    sesion._cerrada = False
    sesion._compilado = sesion._modelo = None
    sesion._local = threading.local()
    barrera = threading.Barrier(8)

    def cerrar():
        barrera.wait()
        sesion.cerrar()

    hilos = [threading.Thread(target=cerrar) for _ in range(8)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(5)
    assert ov._vivas == 1 and ov._core is centinela   # la otra sesión conserva su Core
    assert recolecciones == []                       # sin gc.collect() desde __del__/cerrar
    with ov._candado_core:                           # reentrante: un __del__ con el candado tomado
        ov._soltar_core()


# ------------------------- H7: temporal del caché de grafo privado y aleatorio (ni por pid/hilo)

def test_temporal_del_cache_de_grafo_es_privado_y_unico(tmp_path, monkeypatch):
    """ORT escribe el grafo optimizado en una carpeta temporal propia (``mkdtemp``), FUERA de la caché y
    con nombre impredecible; se borra aunque la sesión falle. Dos hilos no comparten temporal."""
    from legereocr.motores import sesiones
    modelo = tmp_path / "m.onnx"
    modelo.write_bytes(b"onnx falso")
    vistos = []

    def abrir(datos, opciones):
        vistos.append(opciones.optimized_model_filepath)
        raise RuntimeError("sin ORT real")

    monkeypatch.setattr(sesiones, "leer_modelo_verificado",
                        lambda r: (b"onnx falso", hashlib.sha256(b"onnx falso").hexdigest()))
    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    cache = tmp_path / "cache"
    hilos = [threading.Thread(target=lambda: pytest.raises(Exception, sesiones.crear_sesion, modelo,
                                                           dir_cache=cache)) for _ in range(2)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(30)
    temporales = [Path(v) for v in vistos if v]
    assert len(temporales) == 2 and temporales[0].parent != temporales[1].parent
    assert all(cache.resolve() not in t.resolve().parents for t in temporales)
    assert not any(t.parent.exists() for t in temporales)       # se borró pese al fallo
    huerfano = cache / "m_0123456789abcdef.ortc.k2j_x9a1.tmp"    # publicación cortada (mkstemp)
    huerfano.write_bytes(b"x")
    os.utime(huerfano, (1, 1))
    sesiones.limpiar_obsoletas(cache, "m", cache / "m_ffff.ortc")
    assert not huerfano.exists()                     # la limpieza reconoce el nombre nuevo


# ------------------------------------------------------ H8: UVDoc se carga una sola vez

def test_uvdoc_se_carga_una_vez_con_dos_hilos(tmp_path, monkeypatch):
    from legereocr.motores import sesiones
    from legereocr.pre import foto

    ruta = tmp_path / "uvdoc.onnx"
    ruta.write_bytes(b"uvdoc falso")
    monkeypatch.setattr(foto, "UVDOC_SHA256", hashlib.sha256(b"uvdoc falso").hexdigest())
    monkeypatch.setattr(foto, "_sesion_uvdoc", {})
    cargas = []

    def abrir(datos, opciones=None):
        cargas.append(1)
        time.sleep(0.3)
        return object()

    monkeypatch.setattr(sesiones, "abrir_sesion_bytes", abrir)
    resultados = []
    hilos = [threading.Thread(target=lambda: resultados.append(foto._sesion(str(ruta))))
             for _ in range(4)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(5)
    assert len(cargas) == 1
    assert len(resultados) == 4 and len({id(r) for r in resultados}) == 1
