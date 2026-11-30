"""Presupuesto de tiempo por documento (``LEGERE_MAX_SEGUNDOS``) y tope de píxeles acumulados
(``LEGERE_MAX_PIXELS_DOC``).

Brechas de la batería contra Paddle (oct-2026): un PDF de 3000 páginas bajo el tope de 5000 se
procesaba hasta que lo mataba el plazo, sin entregar nada; un TIFF de 60 frames de 36 Mpx no tenía
tope acumulado. Documentos sintéticos; el OCR se sustituye por una página falsa (sin modelos).
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pikepdf
import pytest
from PIL import Image

from legereocr import Legere, ingesta, limites
from legereocr.api import _pagina_tiempo_agotado, marca_tiempo_agotado
from legereocr.tipos import Documento, Pagina, Transformacion


@pytest.fixture(autouse=True)
def _sin_camino_rapido_de_blancos(monkeypatch):
    """Los PDF de estas pruebas son páginas en blanco: el presupuesto se mide con el OCR (falso) en vuelo,
    no con el camino rápido de ``LEGERE_BLANCO`` (que ya tiene sus pruebas en ``test_blanco.py``)."""
    monkeypatch.setenv("LEGERE_BLANCO", "0")


def _pdf(ruta, n: int, lado: int = 200):
    with pikepdf.new() as doc:
        for _ in range(n):
            doc.add_blank_page(page_size=(lado, lado))
        doc.save(ruta)
    return ruta


def _ocr_lento(monkeypatch, ocr: Legere, segundos: float, vistas: list | None = None):
    """``_pagina_ocr`` falso que tarda ``segundos`` por página (sin ONNX)."""
    def pagina_ocr(cruda, base, hotwords=None):
        time.sleep(segundos)
        if vistas is not None:
            vistas.append(cruda.indice)
        return Pagina(indice=cruda.indice, ancho=10, alto=10, lineas=[],
                      transformacion=Transformacion(), diagnostico=dict(base)), None
    monkeypatch.setattr(ocr, "_pagina_ocr", pagina_ocr)


@pytest.fixture
def ocr(tmp_path):
    instancia = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=1)
    yield instancia
    instancia.cerrar()


# ------------------------------------------------------------------ PresupuestoTiempo

class _Reloj:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_apagado_devuelve_la_fuente_tal_cual(monkeypatch):
    monkeypatch.delenv(limites.VAR_MAX_SEGUNDOS, raising=False)
    fuente = iter(range(3))
    presupuesto = limites.PresupuestoTiempo()
    assert limites.max_segundos() == limites.MAX_SEGUNDOS_DEFECTO == 0
    assert not presupuesto.activo and presupuesto.filtrar(fuente) is fuente


def test_corta_en_la_primera_pagina_tras_vencer():
    reloj = _Reloj()
    presupuesto = limites.PresupuestoTiempo(10, reloj=reloj)
    crudas = [type("C", (), {"indice": i})() for i in range(6)]
    entregadas = []
    for cruda in presupuesto.filtrar(crudas):
        entregadas.append(cruda.indice)
        reloj.t += 4.0                       # cada página tarda 4 s
    assert entregadas == [0, 1, 2]           # 12 s > 10 s al pedir la cuarta
    assert presupuesto.agotado and presupuesto.omitida == 3
    diag = presupuesto.diagnostico()
    assert diag == {"limite_s": 10, "transcurrido_s": 12.0, "paginas_procesadas": 3, "primera_omitida": 3}
    assert isinstance(presupuesto.error(), limites.TiempoAgotadoError)
    assert isinstance(presupuesto.error(), limites.SeguridadError)


def test_documento_que_acaba_al_vencer_no_sale_parcial():
    reloj = _Reloj()
    presupuesto = limites.PresupuestoTiempo(5, reloj=reloj)
    for cruda in presupuesto.filtrar([type("C", (), {"indice": i})() for i in range(2)]):
        reloj.t += 10.0 if cruda.indice == 1 else 1.0   # vence durante la última: no quedaba ninguna
    assert not presupuesto.agotado and presupuesto.entregadas == 2


def test_vencido_cierra_la_fuente_en_el_acto():
    reloj, cerrada = _Reloj(), []

    def fuente():
        try:
            for i in range(5):
                yield type("C", (), {"indice": i})()
        finally:
            cerrada.append(True)

    presupuesto = limites.PresupuestoTiempo(1, reloj=reloj)
    for _ in presupuesto.filtrar(fuente()):
        reloj.t += 2.0
    assert presupuesto.omitida == 1 and cerrada == [True]


def test_errata_no_enciende_ni_avisa_apagado(monkeypatch, caplog):
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "mucho")
    assert limites.max_segundos() == 0
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "0")
    with caplog.at_level("WARNING", logger="legereocr.limites"):
        assert limites.max_segundos() == 0
    assert "DESACTIVADO" not in caplog.text     # apagado es el default: no hay defensa que se apague


# ------------------------------------------------------------------ fachada

def test_analizar_entrega_parcial_con_error_tipado(tmp_path, monkeypatch, ocr):
    ruta = _pdf(tmp_path / "largo.pdf", 12)
    _ocr_lento(monkeypatch, ocr, 0.25)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    t0 = time.monotonic()
    doc = ocr.analizar(ruta, relaciones=False)
    assert time.monotonic() - t0 < 1 + 2 * 0.25 + 1.0       # presupuesto + página en vuelo + holgura
    *hechas, marca = doc.paginas
    assert [p.indice for p in hechas] == list(range(len(hechas))) and 2 <= len(hechas) < 12
    assert marca.indice == len(hechas)
    assert marca.diagnostico["error"].startswith("TiempoAgotadoError: ")
    assert marca.diagnostico["tiempo_agotado"]["primera_omitida"] == marca.indice
    assert doc.diagnostico["tiempo_agotado"]["paginas_procesadas"] == len(hechas)
    assert doc.diagnostico["error"] == marca.diagnostico["error"]
    assert marca_tiempo_agotado(doc) is not None
    assert all("error" not in p.diagnostico for p in hechas)


def test_sin_presupuesto_el_resultado_no_cambia(tmp_path, monkeypatch, ocr):
    ruta = _pdf(tmp_path / "corto.pdf", 4)
    _ocr_lento(monkeypatch, ocr, 0.0)
    monkeypatch.delenv(limites.VAR_MAX_SEGUNDOS, raising=False)
    doc = ocr.analizar(ruta, relaciones=False)
    assert [p.indice for p in doc.paginas] == [0, 1, 2, 3]
    assert "tiempo_agotado" not in doc.diagnostico and "error" not in doc.diagnostico
    assert marca_tiempo_agotado(doc) is None


def test_iterar_cierra_con_la_marca_y_texto_es_parcial(tmp_path, monkeypatch, ocr):
    ruta = _pdf(tmp_path / "largo.pdf", 10)
    _ocr_lento(monkeypatch, ocr, 0.3)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    paginas = list(ocr.iterar(ruta))
    assert "tiempo_agotado" in paginas[-1].diagnostico and len(paginas) < 11
    assert isinstance(ocr.texto(ruta), str)


def test_pool_concurrente_sin_fugas_y_archivo_liberado(tmp_path, monkeypatch):
    """Con 3 hilos: orden intacto, el exceso acotado a las páginas en vuelo, sin hilos colgados."""
    ruta = _pdf(tmp_path / "largo.pdf", 30)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=3)
    vistas: list[int] = []
    _ocr_lento(monkeypatch, ocr, 0.2, vistas)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    hilos_antes = threading.active_count()
    try:
        doc = ocr.analizar(ruta, relaciones=False)
        *hechas, marca = doc.paginas
        assert [p.indice for p in hechas] == list(range(marca.indice))
        assert sorted(vistas) == list(range(marca.indice))      # nada procesado más allá de la marca
        assert marca.indice < 30
        # la instancia sigue usable tras un corte, y sin presupuesto procesa todo
        monkeypatch.delenv(limites.VAR_MAX_SEGUNDOS)
        _ocr_lento(monkeypatch, ocr, 0.0)
        assert len(ocr.analizar(_pdf(tmp_path / "otro.pdf", 5), relaciones=False).paginas) == 5
    finally:
        ocr.cerrar()
    ruta.unlink()                                                  # Windows: nadie lo tiene abierto
    limite = time.monotonic() + 5
    while threading.active_count() > hilos_antes and time.monotonic() < limite:
        time.sleep(0.05)
    assert threading.active_count() <= hilos_antes


def test_lote_un_reloj_por_archivo(tmp_path, monkeypatch, ocr):
    largo, corto = _pdf(tmp_path / "largo.pdf", 12), _pdf(tmp_path / "corto.pdf", 1)
    _ocr_lento(monkeypatch, ocr, 0.3)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    primero, segundo = ocr.analizar_lote([largo, corto], relaciones=False)
    assert primero.ok and primero.documento.diagnostico["error"].startswith("TiempoAgotadoError")
    assert "tiempo_agotado" in primero.documento.paginas[-1].diagnostico
    assert segundo.ok and len(segundo.documento.paginas) == 1
    assert "tiempo_agotado" not in segundo.documento.diagnostico


def test_anonimizar_no_publica_un_documento_parcial(tmp_path):
    from legereocr.anonimizar import AnonimizacionError, anonimizar

    presupuesto = limites.PresupuestoTiempo(1)
    presupuesto.omitida, presupuesto.entregadas = 1, 1
    pagina = Pagina(indice=0, ancho=10, alto=10, lineas=[], transformacion=Transformacion())
    doc = Documento(paginas=[pagina, _pagina_tiempo_agotado(presupuesto)], ruta="x.pdf",
                    version_pipeline="prueba")
    with pytest.raises(AnonimizacionError, match="parcial"):
        anonimizar(doc, valores=["202600000926"])


def test_servicio_enciende_el_presupuesto_sin_pisar_al_operador(tmp_path, monkeypatch):
    import os

    from legereocr.servicio import trabajador

    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "")
    estado = trabajador.iniciar({"perfil": "minimo", "modelos": str(tmp_path), "precalentar": False,
                                 "plazo": 300})
    estado["cerrar"]()
    assert os.environ[limites.VAR_MAX_SEGUNDOS] == "240"
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "17")
    trabajador.iniciar({"perfil": "minimo", "modelos": str(tmp_path), "precalentar": False,
                        "plazo": 300})["cerrar"]()
    assert os.environ[limites.VAR_MAX_SEGUNDOS] == "17"
    presupuesto = limites.PresupuestoTiempo(1)
    presupuesto.omitida = 0
    assert trabajador._con_parcial({}, [_pagina_tiempo_agotado(presupuesto)]) == {"parcial": True}
    assert trabajador._con_parcial({}, []) == {}


# ------------------------------------------------------------------ LEGERE_MAX_PIXELS_DOC

def _tiff(ruta, frames: int, lado: int = 100):
    imgs = [Image.fromarray(np.full((lado, lado), 200, np.uint8)) for _ in range(frames)]
    imgs[0].save(ruta, save_all=True, append_images=imgs[1:])
    return ruta


def test_tope_de_pixeles_del_documento_tiff_antes_de_decodificar(tmp_path, monkeypatch):
    from legereocr.ingesta import imagenes

    ruta = _tiff(tmp_path / "frames.tif", 3)
    monkeypatch.delenv(limites.VAR_MAX_PIXELES_DOC, raising=False)
    assert limites.max_pixeles_doc() == limites.MAX_PIXELES_DOC_DEFECTO == 0
    assert len(list(ingesta.iterar_paginas(ruta))) == 3           # apagado por defecto
    assert imagenes.pixeles_declarados(ruta, range(3)) == 30_000
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_DOC, "29999")

    def no_decodificar(*_a, **_k):
        raise AssertionError("se decodificó antes de verificar el tope del documento")

    monkeypatch.setattr(imagenes, "leer_frame_y_estado", no_decodificar)
    with pytest.raises(limites.SeguridadError, match="LEGERE_MAX_PIXELS_DOC"):
        list(ingesta.iterar_paginas(ruta))
    monkeypatch.undo()
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_DOC, "30000")
    assert len(list(ingesta.iterar_paginas(ruta))) == 3
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_DOC, "20000")
    assert len(list(ingesta.iterar_paginas(ruta, paginas=slice(0, 2)))) == 2   # solo cuenta lo pedido


def test_tope_de_pixeles_del_documento_pdf_al_abrir(tmp_path, monkeypatch):
    from legereocr.ingesta import pdf

    ruta = _pdf(tmp_path / "paginas.pdf", 3, lado=612)
    por_pagina = 1
    for v in pdf._pixeles_bitmap(612, 612, pdf._calcular_zoom(0, 612, 612)[0]):
        por_pagina *= v
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_DOC, str(3 * por_pagina - 1))
    with pytest.raises(limites.SeguridadError, match="LEGERE_MAX_PIXELS_DOC"):
        ingesta.iterar_paginas(ruta)                                   # eager: al abrir
    assert len(list(ingesta.iterar_paginas(ruta, paginas=slice(0, 2)))) == 2
    monkeypatch.setenv(limites.VAR_MAX_PIXELES_DOC, str(3 * por_pagina))
    assert len(list(ingesta.iterar_paginas(ruta))) == 3


@pytest.mark.parametrize("modo", ["fiel", "presentable"])
def test_pdf_buscable_parcial_conserva_todas_las_paginas_del_origen_en_fiel(tmp_path, monkeypatch, ocr, modo):
    ruta = _pdf(tmp_path / "largo.pdf", 10)
    _ocr_lento(monkeypatch, ocr, 0.3)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    salida = tmp_path / f"salida_{modo}.pdf"
    doc = ocr.pdf_buscable(ruta, salida, modo=modo, indice=False)
    marca = doc.paginas[-1]
    assert doc.diagnostico["tiempo_agotado"]["primera_omitida"] == marca.indice < 10
    with pikepdf.open(salida) as escrito:
        # fiel: el origen entero (texto solo en lo procesado); presentable: hasta la marca, copiada sin texto
        assert len(escrito.pages) == (10 if modo == "fiel" else marca.indice + 1)


def test_excel_parcial_marca_el_documento(tmp_path, monkeypatch, ocr):
    pytest.importorskip("openpyxl")
    ruta = _pdf(tmp_path / "largo.pdf", 10)
    _ocr_lento(monkeypatch, ocr, 0.3)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    doc = ocr.excel(ruta, tmp_path / "salida.xlsx")
    assert "tiempo_agotado" in doc.diagnostico and (tmp_path / "salida.xlsx").exists()


def test_dos_documentos_a_la_vez_con_relojes_independientes(tmp_path, monkeypatch):
    """Misma instancia, dos hilos: el corte de uno no toca al otro (estado por llamada, no por instancia)."""
    largo, corto = _pdf(tmp_path / "largo.pdf", 12), _pdf(tmp_path / "corto.pdf", 2)
    ocr = Legere(perfil="minimo", modelos_dir=tmp_path / "sin_modelos", workers=2)
    _ocr_lento(monkeypatch, ocr, 0.3)
    monkeypatch.setenv(limites.VAR_MAX_SEGUNDOS, "1")
    resultados: dict = {}

    def correr(nombre, ruta, retraso):
        time.sleep(retraso)
        resultados[nombre] = ocr.analizar(ruta, relaciones=False)

    hilos = [threading.Thread(target=correr, args=("largo", largo, 0.0)),
             threading.Thread(target=correr, args=("corto", corto, 0.8))]   # empieza cuando el largo casi vence
    try:
        for hilo in hilos:
            hilo.start()
        for hilo in hilos:
            hilo.join(30)
    finally:
        ocr.cerrar()
    assert "tiempo_agotado" in resultados["largo"].diagnostico
    assert [p.indice for p in resultados["corto"].paginas] == [0, 1]
    assert "tiempo_agotado" not in resultados["corto"].diagnostico
