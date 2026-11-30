"""Frontera Legere ↔ Tesela (``LEGERE_MOTOR=pagina``).

Sin el módulo ni modelos: el chequeo de versión, el reconocimiento del pánico de pyo3, el respaldo de
``_leer_nativa`` con un motor de mentira y la verificación de cada archivo que el motor abre.
Con el módulo y los modelos (``slow``): lo mismo de punta a punta con el motor de verdad.
"""
from __future__ import annotations

import contextvars
import hashlib
import logging
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

from legereocr.motores import extension_nativa, pagina_nativa

PanicException = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})


# --- versión mínima y nombre viejo ---------------------------------------------------------------------------

def _modulo(nombre: str, version=None) -> types.ModuleType:
    m = types.ModuleType(nombre)
    if version is not None:
        m.__version__ = version
    return m


@pytest.mark.parametrize("version", [None, "0.0.0", "basura", "1.2", 7, "0.0.1; rm -rf"])
def test_importar_rechaza_tesela_sin_version_o_vieja(monkeypatch, version):
    monkeypatch.setitem(sys.modules, "tesela", _modulo("tesela", version))
    with pytest.raises(ImportError, match="pide >= 0.0.1"):
        extension_nativa.importar()


@pytest.mark.parametrize("version", ["0.0.1", "0.1.0-dev", "2.0.0+abc"])
def test_importar_acepta_la_version_minima_o_mayor(monkeypatch, version):
    modulo = _modulo("tesela", version)
    monkeypatch.setitem(sys.modules, "tesela", modulo)
    assert extension_nativa.importar() is modulo


def test_el_nombre_antiguo_motor_propio_ya_no_se_importa(monkeypatch):
    monkeypatch.setitem(sys.modules, "tesela", None)
    monkeypatch.setitem(sys.modules, "motor_propio", _modulo("motor_propio", "9.9.9"))
    with pytest.raises(ImportError):
        extension_nativa.importar()


def test_version_de():
    assert extension_nativa.version_de("0.0.1") == (0, 0, 1)
    assert extension_nativa.version_de(" 1.20.3-rc.1 ") == (1, 20, 3)
    assert extension_nativa.version_de("1.2") is None
    assert extension_nativa.version_de(None) is None


# --- el pánico de pyo3 -----------------------------------------------------------------------------------------

def test_es_panico_reconoce_el_de_pyo3_y_nada_mas():
    assert pagina_nativa.es_panico(PanicException("index out of bounds"))
    assert not issubclass(PanicException, Exception)          # por eso ``except Exception`` no lo atrapaba
    assert not pagina_nativa.es_panico(RuntimeError("página: x"))
    assert not pagina_nativa.es_panico(KeyboardInterrupt())
    otro = type("PanicException", (BaseException,), {"__module__": "otro_modulo"})
    assert not pagina_nativa.es_panico(otro())


# --- _leer_nativa con un motor de mentira --------------------------------------------------------

class _Falso:
    """Motor que lanza lo que se le diga (o devuelve un dict vacío) y cuenta las llamadas."""

    def __init__(self, exc: BaseException | None = None):
        self.exc, self.llamadas = exc, 0

    def leer(self, img, limite_det, **kw):
        self.llamadas += 1
        if self.exc is not None:
            raise self.exc
        return {"ok": True}

    def cerrar(self):
        pass


@pytest.fixture
def lg(monkeypatch):
    from legereocr import Legere

    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    instancia = Legere()
    yield instancia
    instancia.cerrar()


def _leer(lg, falso, img=None):
    """``_leer_nativa`` dentro de una página con el motor nativo pedido (``_NATIVA`` = True), como en ``_procesar_pagina``."""
    from legereocr.api import _NATIVA

    lg._pagina_nat = falso
    img = np.zeros((40, 60, 3), np.uint8) if img is None else img

    def dentro():
        _NATIVA.set(True)
        return lg._leer_nativa(falso, img, 0), _NATIVA.get()
    return contextvars.copy_context().run(dentro)


def test_panico_del_motor_cae_a_python_y_apaga_el_motor(lg, caplog):
    falso = _Falso(PanicException("called `Option::unwrap()` on a `None` value"))
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        res, nativa_sigue = _leer(lg, falso)
    assert res is None and nativa_sigue is False
    assert lg._respaldos_nativa == {"panico": 1}
    assert lg._pagina_nat is False                          # el resto de la instancia va por Python
    assert "panico" in caplog.text and "queda apagado" in caplog.text


@pytest.mark.parametrize("exc, motivo", [
    (RuntimeError("página: la página pasa de 4000 líneas (TESELA_MAX_CAJAS): el det dio 5000 cajas"), "pagina"),
    (RuntimeError("página: los recortes de la página pasan de 4 veces sus píxeles (TESELA_MAX_RECORTES)"), "pagina"),
    (ValueError("tamaño de imagen fuera de rango"), "entrada"),
])
def test_una_pagina_que_el_motor_no_lee_cae_a_python_y_el_motor_sigue(lg, caplog, exc, motivo):
    falso = _Falso(exc)
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        res, nativa_sigue = _leer(lg, falso)
    assert res is None and nativa_sigue is False            # esta página ya no vuelve al motor nativo
    assert lg._respaldos_nativa == {motivo: 1}
    assert lg._pagina_nat is falso                          # las demás páginas sí
    assert "camino de siempre" in caplog.text and "queda apagado" not in caplog.text


def test_otro_error_del_motor_lo_apaga(lg):
    res, _ = _leer(lg, _Falso(TypeError("ocr() got an unexpected keyword argument 'estricto'")))
    assert res is None and lg._respaldos_nativa == {"motor": 1} and lg._pagina_nat is False


def test_interrupcion_y_salida_nunca_se_tragan(lg):
    for exc in (KeyboardInterrupt(), SystemExit(3)):
        with pytest.raises(type(exc)):
            _leer(lg, _Falso(exc))
    assert lg._respaldos_nativa == {}


def test_imagen_sobre_el_tope_fijo_del_motor_no_llega_al_motor(lg, monkeypatch):
    monkeypatch.setattr(pagina_nativa, "MAX_PIXELES_LLAMADA", 40 * 60 - 1)
    falso = _Falso()
    res, _ = _leer(lg, falso)
    assert res is None and falso.llamadas == 0 and lg._respaldos_nativa == {"tamano": 1}
    monkeypatch.setattr(pagina_nativa, "MAX_PIXELES_LLAMADA", 40 * 60)
    assert _leer(lg, falso)[0] == {"ok": True}


def test_panico_con_otra_pagina_en_vuelo(lg):
    """Dos hilos: uno en plena lectura y otro que revienta. El primero termina con su resultado, el motor queda apagado
    (sin ``cerrar()`` bajo los pies del que lee) y el contador no pierde cuentas."""
    import threading
    from legereocr.api import _NATIVA

    adentro, soltar = threading.Event(), threading.Event()

    class Mixto(_Falso):
        def leer(self, img, limite_det, **kw):
            self.llamadas += 1
            if kw.get("revienta"):
                raise PanicException("revienta")
            adentro.set()
            soltar.wait(5)
            if self.cerrado:
                raise RuntimeError("cerrado bajo los pies")
            return {"ok": True}

        cerrado = False

        def cerrar(self):
            self.cerrado = True

    motor = Mixto()
    lg._pagina_nat = motor
    resultados = {}

    def pagina(nombre, **kw):
        def dentro():
            _NATIVA.set(True)
            resultados[nombre] = lg._leer_nativa(motor, np.zeros((8, 8, 3), np.uint8), 0, **kw)
        contextvars.copy_context().run(dentro)

    lectora = threading.Thread(target=pagina, args=("lectora",))
    lectora.start()
    assert adentro.wait(5)
    pagina("rota", revienta=True)
    soltar.set()
    lectora.join(5)
    assert resultados == {"lectora": {"ok": True}, "rota": None}
    assert lg._pagina_nat is False and lg._respaldos_nativa == {"panico": 1} and not motor.cerrado


def test_instancia_cerrada_a_mitad_da_el_error_de_siempre(lg):
    from legereocr.api import LegereCerradoError

    falso = _Falso(RuntimeError("PaginaNativa cerrada"))
    lg.cerrar()
    with pytest.raises(LegereCerradoError):
        _leer(lg, falso)


# --- cada archivo que el motor abre, verificado una vez por proceso ---------------------------------------------

@pytest.fixture
def modelos_falsos(tmp_path, monkeypatch):
    """Carpeta con los archivos que abre el motor (bytes sintéticos) y sus SHA-256 «fijados en código» de mentira."""
    from legereocr.motores import descarga

    contenidos = {nombre: f"onnx sintetico {nombre}".encode() * 32
                  for nombre in (*pagina_nativa.NOMBRES.values(), pagina_nativa.UVDOC)}
    for nombre, datos in contenidos.items():
        (tmp_path / nombre).write_bytes(datos)
    fijados = {n.casefold(): frozenset({hashlib.sha256(d).hexdigest()}) for n, d in contenidos.items()}
    monkeypatch.setattr(descarga, "sha256_conocidos_de_archivo", lambda nombre: fijados.get(nombre.casefold()))
    monkeypatch.delenv("LEGERE_VERIFICAR_MODELOS", raising=False)
    return tmp_path


def _asegurar(lg, monkeypatch, carpeta):
    construidos = []

    class Stub:
        def __init__(self, *a, **k):
            construidos.append(a)

        def cerrar(self):
            pass

    monkeypatch.setattr(pagina_nativa, "PaginaNativa", Stub)
    lg._modelos_dir = Path(carpeta)
    lg._pagina_nat = None
    return lg._asegurar_pagina_nativa(), construidos


def test_uvdoc_alterado_deja_fuera_al_motor_nativo(lg, monkeypatch, modelos_falsos, caplog):
    (modelos_falsos / pagina_nativa.UVDOC).write_bytes(b"onnx del atacante " * 64)
    with caplog.at_level(logging.WARNING, logger="legereocr.api"):
        valor, construidos = _asegurar(lg, monkeypatch, modelos_falsos)
    assert valor is None and construidos == [] and lg._pagina_nat is False
    assert "ModeloAlteradoError" in caplog.text and "uvdoc" in caplog.text


@pytest.mark.parametrize("nombre", list(pagina_nativa.NOMBRES.values()))
def test_det_rec_u_ori_alterado_deja_fuera_al_motor_nativo(lg, monkeypatch, modelos_falsos, nombre):
    (modelos_falsos / nombre).write_bytes(b"onnx del atacante " * 64)
    valor, construidos = _asegurar(lg, monkeypatch, modelos_falsos)
    assert valor is None and construidos == []


def test_sin_uvdoc_el_motor_arranca_y_los_hashes_se_calculan_una_vez(lg, monkeypatch, modelos_falsos):
    from legereocr.motores import sesiones

    real, cuenta = hashlib.sha256, []
    monkeypatch.setattr(sesiones.hashlib, "sha256", lambda *a: cuenta.append(1) or real(*a))
    valor, construidos = _asegurar(lg, monkeypatch, modelos_falsos)
    assert valor is not None and len(construidos) == 1
    primera = len(cuenta)
    assert primera >= 4                                     # det, rec, ori y uvdoc
    _asegurar(lg, monkeypatch, modelos_falsos)              # otra instancia del mismo proceso: nada que releer
    assert len(cuenta) == primera
    (modelos_falsos / pagina_nativa.UVDOC).unlink()
    assert _asegurar(lg, monkeypatch, modelos_falsos)[0] is not None      # uvdoc es opcional: el motor lo omite


def test_panico_al_construir_el_motor_cae_a_python(lg, monkeypatch, modelos_falsos):
    class Revienta:
        def __init__(self, *a, **k):
            raise PanicException("thread::scope: no se pudo crear un hilo")

    lg._modelos_dir = modelos_falsos
    monkeypatch.setattr(pagina_nativa, "PaginaNativa", Revienta)
    assert lg._asegurar_pagina_nativa() is None and lg._pagina_nat is False


# --- De punta a punta con el motor de verdad --------------------------------------------------------------------------

HAY_MODULO = extension_nativa.disponible()


def _carpeta_modelos() -> Path:
    return Path(os.environ.get("LEGERE_MODELOS") or Path(__file__).resolve().parents[1] / "modelos")


def _hay_modelos() -> bool:
    return all((_carpeta_modelos() / n).is_file() for n in pagina_nativa.NOMBRES.values())


con_motor = pytest.mark.skipif(not HAY_MODULO or not _hay_modelos(), reason="sin el módulo tesela o sin los modelos")


def _hoja(tmp_path, alto=420, ancho=900) -> str:
    img = np.full((alto, ancho, 3), 255, np.uint8)
    esc = ancho / 900
    for i, t in enumerate(["PRESTACION DE SERVICIOS", "Numero 202600000926 del 2026", "Valor total 1.250.000"]):
        cv2.putText(img, t, (int(30 * esc), int(alto * (0.21 + 0.26 * i))), cv2.FONT_HERSHEY_SIMPLEX, 1.1 * esc,
                    (0, 0, 0), max(2, int(2 * esc)), cv2.LINE_AA)
    ruta = tmp_path / f"hoja_{alto}x{ancho}.png"
    cv2.imwrite(str(ruta), img)
    return str(ruta)


def _leer_con(monkeypatch, ruta, motor, **entorno):
    from legereocr import Legere

    monkeypatch.setenv("LEGERE_MOTOR", motor)
    for k, v in entorno.items():
        monkeypatch.setenv(k, v)
    with Legere() as instancia:
        pagina = instancia.analizar(ruta).paginas[0]
        respaldos = dict(getattr(instancia, "_respaldos_nativa", {}))     # getattr: la misma prueba corre sin el arreglo
        return ([(ln.texto, tuple(round(c) for c in ln.caja)) for ln in pagina.lineas], respaldos,
                type(instancia._pagina_nat).__name__, pagina.diagnostico)


@con_motor
@pytest.mark.slow
def test_la_extension_instalada_pasa_el_chequeo_de_version():
    assert extension_nativa.version_de(extension_nativa.importar().__version__) >= extension_nativa.VERSION_MINIMA


@con_motor
@pytest.mark.slow
@pytest.mark.parametrize("pre", ["0", "1"])
def test_pagina_que_pasa_un_tope_de_tesela_se_lee_por_python(monkeypatch, tmp_path, pre):
    """antes, ``RuntimeError("página: … TESELA_MAX_CAJAS …")`` dejaba la página vacía (``ilegible``)."""
    ruta = _hoja(tmp_path)
    referencia, *_ = _leer_con(monkeypatch, ruta, "ort", LEGERE_PAGINA_PRE=pre)
    lineas, respaldos, motor, _ = _leer_con(monkeypatch, ruta, "pagina", LEGERE_PAGINA_PRE=pre, TESELA_MAX_CAJAS="1")
    assert len(referencia) == 3 and lineas == referencia
    assert respaldos == {"pagina": 1}                         # un solo intento nativo: el escalón 1 no lo repite
    assert motor == "PaginaNativa"                            # el motor sigue para las páginas siguientes


@con_motor
@pytest.mark.slow
def test_panico_nativo_no_tumba_el_documento(monkeypatch, tmp_path):
    """antes, el ``PanicException`` (``BaseException``) se saltaba los ``except Exception`` y tumbaba ``analizar``."""
    ruta = _hoja(tmp_path)
    referencia, *_ = _leer_con(monkeypatch, ruta, "ort")

    def revienta(self, *a, **k):
        raise PanicException("index out of bounds: the len is 3 but the index is 7")
    monkeypatch.setattr(pagina_nativa.PaginaNativa, "leer", revienta)
    lineas, respaldos, motor, _ = _leer_con(monkeypatch, ruta, "pagina")
    assert lineas == referencia and respaldos == {"panico": 1} and motor == "bool"


@con_motor
@pytest.mark.slow
def test_hilos_fuera_de_rango_del_motor_caen_a_python(monkeypatch, tmp_path):
    """Antes, ``LEGERE_PROPIO_TRABAJADORES`` > 64 daba ``ValueError`` al construir ``tesela.Pagina``, fuera del ``except``
    de ``_asegurar_pagina_nativa``: cada página salía ``ilegible``."""
    ruta = _hoja(tmp_path)
    referencia, *_ = _leer_con(monkeypatch, ruta, "ort")
    lineas, respaldos, motor, _ = _leer_con(monkeypatch, ruta, "pagina", LEGERE_PROPIO_TRABAJADORES="65")
    assert lineas == referencia and respaldos == {} and motor == "bool"


@con_motor
@pytest.mark.slow
def test_pre_nativo_no_reduce_lo_que_python_no_reduce(monkeypatch, tmp_path):
    """con ``LEGERE_MAX_LADO_IMG`` > 3200 el pre nativo reducía la página a 3200 de lado y las cajas quedaban
    en otra escala (un 11 % corridas en 3600 px) sin que la ``Transformacion`` lo dijera."""
    ruta = _hoja(tmp_path, alto=2600, ancho=3600)
    entorno = {"LEGERE_MAX_LADO_IMG": "4000", "LEGERE_PAGINA_PRE": "1"}
    referencia, *_ = _leer_con(monkeypatch, ruta, "ort", **entorno)
    lineas, respaldos, _, diag = _leer_con(monkeypatch, ruta, "pagina", **entorno)
    assert len(referencia) == 3 and lineas == referencia and respaldos == {}
    assert not diag.get("pre_nativo")


@con_motor
@pytest.mark.slow
def test_pdf_de_hoja_grande_con_valores_por_defecto(monkeypatch, tmp_path):
    """Sin tocar ``LEGERE_MAX_LADO_IMG``: un PDF se rinde con piso de 150 DPI, así que una hoja de 30x20 pulgadas
    llega al escalón 2 con 4500 px de lado; el pre nativo la reducía a 3200 y las cajas quedaban en esa escala."""
    from PIL import Image

    png = _hoja(tmp_path, alto=3000, ancho=4500)
    ruta = tmp_path / "hoja_grande.pdf"
    with Image.open(png) as img:
        img.convert("RGB").save(ruta, resolution=150)
    monkeypatch.delenv("LEGERE_MAX_LADO_IMG", raising=False)
    referencia, *_ = _leer_con(monkeypatch, str(ruta), "ort", LEGERE_PAGINA_PRE="1")
    lineas, respaldos, _, diag = _leer_con(monkeypatch, str(ruta), "pagina", LEGERE_PAGINA_PRE="1")
    assert len(referencia) == 3 and lineas == referencia and respaldos == {}
    assert not diag.get("pre_nativo")
