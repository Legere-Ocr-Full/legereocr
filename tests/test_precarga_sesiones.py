"""Precarga de sesiones en hilos (arranque en frío): disparo, carreras y cierre.

Sin modelos: motores falsos o motores reales con ``crear_sesion`` simulado. Carreras cubiertas:
precarga contra primera inferencia (una sola creación), ``cerrar()`` con cargas en vuelo (sin hilos
vivos ni sesiones resucitadas), precarga después de ``cerrar()`` y varias instancias a la vez.
"""
import logging
import threading
import time

import pikepdf
import pytest
from PIL import Image, ImageDraw

from legereocr import Legere, api
from legereocr.motores import deteccion, orientacion, reconocimiento


class _Motor:
    """Motor falso: cada carga se registra con el hilo que la corrió y puede esperar un evento."""

    def __init__(self, nombres, fallar=(), esperar=None):
        self.llamadas = []
        self.cerrado = False
        for n in nombres:
            setattr(self, n, self._hacer(n, n in fallar, esperar))

    def _hacer(self, nombre, falla, esperar):
        def f():
            if esperar is not None:
                esperar.wait(10)
            self.llamadas.append((nombre, threading.current_thread().name))
            if falla:
                raise RuntimeError("falla simulada")
        return f

    def _cerrar(self):
        self.cerrado = True


def _legere(tmp_path, monkeypatch, fallar=(), esperar=None):
    leg = Legere("equilibrado", modelos_dir=tmp_path, workers=1)
    det = _Motor(["_asegurar_sesion"], fallar, esperar)
    rec = _Motor(["_asegurar_sesion"], (), esperar)
    ori = _Motor(["_asegurar_pagina", "_asegurar_linea"], (), esperar)
    monkeypatch.setattr(leg, "_asegurar_motores", lambda: (det, rec, ori))
    monkeypatch.setattr(leg, "_motores", (det, rec, ori), raising=False)
    return leg, det, rec, ori


def _esperar(leg):
    for h in leg._precarga:
        h.join(5)


def _todas(*motores):
    return [x for m in motores for x in m.llamadas]


def _pdf_nativo(ruta, paginas=2):
    with pikepdf.new() as doc:
        fuente = doc.make_indirect(pikepdf.Dictionary(
            Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica))
        for k in range(paginas):
            texto = "".join(f"1 0 0 1 50 {700 - 20 * j} Tm (Renglon {j} de la pagina {k} "
                            f"contrato 202600000926) Tj " for j in range(4))
            doc.pages.append(pikepdf.Page(pikepdf.Dictionary(
                Type=pikepdf.Name.Page, MediaBox=[0, 0, 612, 792],
                Resources=pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente)),
                Contents=doc.make_stream(f"BT /F1 11 Tf {texto} ET".encode()))))
        doc.save(ruta)
    return ruta


def _imagen(ruta):
    im = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(im).text((40, 40), "Contrato 202600000926", fill="black")
    im.save(ruta)
    return ruta


def _sin_ocr(leg, monkeypatch):
    """La página OCR falla en el acto (error de página capturado): solo interesa el disparo."""
    def pagina_ocr(*a, **k):
        raise ValueError("ocr simulado")
    monkeypatch.setattr(leg, "_pagina_ocr", pagina_ocr)


# --- disparo ---------------------------------------------------------------------------------------------
def test_pdf_100_nativo_no_toca_ningun_onnx(tmp_path, monkeypatch):
    """Contrato del docstring de ``Legere``: la precarga NO se dispara al abrir un PDF nativo."""
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    leg, det, rec, ori = _legere(tmp_path, monkeypatch)
    doc = leg.analizar(_pdf_nativo(tmp_path / "n.pdf"))
    assert [p.origen_texto for p in doc.paginas] == ["nativo", "nativo"]
    assert leg._precarga == [] and _todas(det, rec, ori) == []


def test_primera_pagina_ocr_precarga_las_cuatro_una_vez(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    leg, det, rec, ori = _legere(tmp_path, monkeypatch)
    _sin_ocr(leg, monkeypatch)
    leg.analizar(_imagen(tmp_path / "a.png"))
    leg.analizar(_imagen(tmp_path / "b.png"))
    _esperar(leg)
    assert len(leg._precarga) == 4
    nombres = sorted(n for n, _ in _todas(det, rec, ori))
    assert nombres == ["_asegurar_linea", "_asegurar_pagina", "_asegurar_sesion", "_asegurar_sesion"]
    assert all(h.startswith("legere-precarga-") for _, h in _todas(det, rec, ori))


def test_precarga_se_apaga_por_entorno(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "0")
    leg, det, rec, ori = _legere(tmp_path, monkeypatch)
    _sin_ocr(leg, monkeypatch)
    leg.analizar(_imagen(tmp_path / "a.png"))
    assert leg._precarga == [] and not _todas(det, rec, ori)


def test_fallo_en_una_carga_queda_en_el_log_y_no_rompe(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    leg, det, rec, ori = _legere(tmp_path, monkeypatch, fallar=("_asegurar_sesion",))
    with caplog.at_level(logging.DEBUG, logger="legereocr.api"):
        leg._precargar_sesiones()
        _esperar(leg)
    assert len(rec.llamadas) == 1 and len(ori.llamadas) == 2
    assert any("precarga de det fallida" in r.getMessage() for r in caplog.records)


def test_error_de_motores_se_deja_a_la_pagina(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    leg = Legere("equilibrado", modelos_dir=tmp_path)       # sin modelos: ModelosFaltantesError
    leg._precargar_sesiones()                                 # no lanza aquí
    assert leg._precarga == []


# --- cierre ------------------------------------------------------------------------------------------------
def test_cerrar_espera_las_cargas_en_vuelo_sin_dejar_hilos(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    soltar = threading.Event()
    leg, det, rec, ori = _legere(tmp_path, monkeypatch, esperar=soltar)
    leg._precargar_sesiones()
    cierre = threading.Thread(target=leg.cerrar)
    cierre.start()
    time.sleep(0.2)
    assert cierre.is_alive()                                  # espera: la carga sigue en vuelo
    soltar.set()
    cierre.join(10)
    assert not cierre.is_alive()
    assert not any(h.is_alive() for h in leg._precarga)
    assert det.cerrado and rec.cerrado and ori.cerrado       # se soltó DESPUÉS de las cargas


def test_precarga_no_arranca_despues_de_cerrar(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    leg, det, rec, ori = _legere(tmp_path, monkeypatch)
    leg.cerrar()
    leg._precargar_sesiones()
    assert leg._precarga == [] and not _todas(det, rec, ori)


def test_cerrar_y_precarga_a_la_vez_nunca_dejan_un_hilo_sin_esperar(tmp_path, monkeypatch):
    """Muchas vueltas de la carrera: todo hilo lanzado queda en la foto que ``cerrar`` espera."""
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    for _ in range(50):
        leg, *_m = _legere(tmp_path, monkeypatch)
        barrera = threading.Barrier(2)

        def precargar():
            barrera.wait()
            leg._precargar_sesiones()

        def cerrar():
            barrera.wait()
            leg.cerrar()
        hilos = [threading.Thread(target=precargar), threading.Thread(target=cerrar)]
        for h in hilos:
            h.start()
        for h in hilos:
            h.join(10)
        leg.cerrar()
        assert not any(h.is_alive() for h in leg._precarga)


# --- motores reales: una sola creación y ninguna resurrección ---------------------------------------------
class _SesionFalsa:
    class _E:
        name = "x"
        shape = [1, 3, 48, 320]

    def get_inputs(self):
        return [self._E()]


def _motores_reales(tmp_path, monkeypatch, retraso=0.0):
    creadas = []

    def crear(ruta, perfil=None, **k):
        time.sleep(retraso)
        creadas.append(str(ruta))
        return _SesionFalsa()
    for mod in (deteccion, orientacion, reconocimiento):
        monkeypatch.setattr(mod, "crear_sesion", crear)
    det = deteccion.Detector(tmp_path / "det.onnx")
    ori = orientacion.Orientacion(tmp_path / "op.onnx", tmp_path / "ol.onnx")
    return det, ori, creadas


def test_precarga_contra_primera_inferencia_crea_una_sola_sesion(tmp_path, monkeypatch):
    det, ori, creadas = _motores_reales(tmp_path, monkeypatch, retraso=0.05)
    barrera = threading.Barrier(16)
    vistas = []

    def usar(f):
        barrera.wait()
        vistas.append(f())
    hilos = [threading.Thread(target=usar, args=(f,))
             for f in [det._asegurar_sesion] * 8 + [ori._asegurar_pagina] * 4 + [ori._asegurar_linea] * 4]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(10)
    assert sorted(creadas) == sorted(str(tmp_path / n) for n in ("det.onnx", "op.onnx", "ol.onnx"))
    assert len({id(v) for v in vistas}) == 3


class _CandadoOrdenado:
    """Candado que hace entrar al hilo «tarde» solo DESPUÉS de que el cierre terminó (la ventana real)."""

    def __init__(self, cerrado_evento):
        self._c = threading.Lock()
        self._ev = cerrado_evento

    def __enter__(self):
        if threading.current_thread().name == "tarde":
            self._ev.wait(5)
        self._c.acquire()

    def __exit__(self, *a):
        self._c.release()


@pytest.mark.parametrize("cual", ["det", "ori_pagina", "ori_linea", "rec"])
def test_carga_que_esperaba_el_candado_no_resucita_tras_cerrar(tmp_path, monkeypatch, cual):
    det, ori, creadas = _motores_reales(tmp_path, monkeypatch)
    rec = reconocimiento.Reconocedor(tmp_path / "rec.onnx", tmp_path / "dict.txt")
    motor, carga, atributo = {
        "det": (det, det._asegurar_sesion, "_sesion"),
        "ori_pagina": (ori, ori._asegurar_pagina, "_sesion_pagina"),
        "ori_linea": (ori, ori._asegurar_linea, "_sesion_linea"),
        "rec": (rec, rec._asegurar_sesion, "_sesion"),
    }[cual]
    cerrado = threading.Event()
    motor._candado = _CandadoOrdenado(cerrado)
    errores = []

    def tarde():
        try:
            carga()
        except RuntimeError as exc:
            errores.append(exc)
    hilo = threading.Thread(target=tarde, name="tarde")
    hilo.start()
    time.sleep(0.1)                     # ya pasó el chequeo de fuera y espera el candado
    motor._cerrar()
    cerrado.set()
    hilo.join(5)
    assert getattr(motor, atributo) is None and creadas == []
    assert errores and "cerrad" in str(errores[0]).lower()


def test_varias_instancias_precargan_y_cierran_por_separado(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGERE_PRECARGA", "1")
    a = _legere(tmp_path, monkeypatch)
    b = _legere(tmp_path, monkeypatch)
    for leg, *_ in (a, b):
        leg._precargar_sesiones()
    a[0].cerrar()
    _esperar(b[0])
    assert all(m.cerrado for m in a[1:]) and not any(m.cerrado for m in b[1:])
    assert len(_todas(*b[1:])) == 4
    b[0].cerrar()


# --- cuándo se precarga por defecto -----------------------------------------------------------------------
@pytest.mark.parametrize("entorno,motor,ov_instalado,esperado", [
    (None, "auto", True, False), (None, "openvino", True, False),   # opt-in hasta medirla con el servidor quieto
    (None, "auto", False, False), (None, "ort", True, False),
    ("1", "ort", False, True), ("1", "openvino", True, True), ("0", "auto", True, False),
])
def test_precarga_solo_si_se_pide(monkeypatch, entorno, motor, ov_instalado, esperado):
    from legereocr.motores import openvino_motor
    if entorno is None:
        monkeypatch.delenv("LEGERE_PRECARGA", raising=False)
    else:
        monkeypatch.setenv("LEGERE_PRECARGA", entorno)
    monkeypatch.setattr(openvino_motor, "disponible", lambda: ov_instalado)
    perfil = type("P", (), {"motor": motor})()
    assert api._precarga_pedida(perfil) is esperado
