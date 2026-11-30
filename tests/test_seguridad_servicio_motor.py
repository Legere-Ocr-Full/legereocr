"""Seguridad: el servicio (HTTP y MCP) con ``LEGERE_MOTOR=pagina`` frente a un cliente remoto.

Las rápidas usan los trabajadores falsos de ``servicio_falsos`` (procesos reales, sin modelos); las lentas, el trabajador
real con el motor nativo de ``tesela``.
"""

from __future__ import annotations

import io
import json

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from tests import servicio_falsos as falsos  # noqa: E402
from tests.test_servicio import Servidor  # noqa: E402


def _pid(s: Servidor, orden: str) -> int:
    st, _, r = s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo(orden))
    assert st == 200, r
    return json.loads(r)["pid"]


def _reciclados(s: Servidor) -> int:
    for linea in s.pedir("GET", "/metricas")[2].decode().splitlines():
        if 'evento="reciclados_total"' in linea:
            return int(linea.rsplit(" ", 1)[1])
    return 0


# ----------------------------------------------------------------- el motor apagado no queda pegado

@pytest.mark.parametrize("motivo", ["panico", "motor"])
def test_motor_nativo_apagado_recicla_el_trabajador(tmp_path, motivo):
    """Antes: tras el pánico de UN cliente, el trabajador seguía con el motor apagado y los trabajos siguientes de todos
    los clientes iban por el camino de Python hasta ``reciclar_trabajos`` (200). Ahora el trabajo se entrega y el
    proceso se recicla: el siguiente cliente encuentra un motor nuevo."""
    s = Servidor(tmp_path, trabajadores=1, plazo=60, reciclar_trabajos=0, reciclar_mb=0, tasa=0)
    try:
        p1 = _pid(s, "ECO")
        p2 = _pid(s, f"RESPALDO_NATIVO:{motivo}")    # el trabajo hostil se entrega (200) en el mismo proceso
        p3 = _pid(s, "ECO")
        assert p1 == p2 != p3
        assert _reciclados(s) == 1
        assert _pid(s, "ECO") == p3                  # el proceso nuevo no arrastra el respaldo: no se recicla otra vez
    finally:
        s.cerrar()


@pytest.mark.parametrize("motivo", ["pagina", "entrada", "tamano"])
def test_respaldo_de_una_pagina_no_recicla(tmp_path, motivo):
    """Un tope de Tesela, una forma rechazada o una página sobre el tope fijo dejan el motor encendido: no se recicla
    (un documento así no debe costarle a nadie el arranque de un proceso)."""
    s = Servidor(tmp_path, trabajadores=1, plazo=60, reciclar_trabajos=0, reciclar_mb=0, tasa=0)
    try:
        p1 = _pid(s, f"RESPALDO_NATIVO:{motivo}")
        assert _pid(s, "ECO") == p1 and _reciclados(s) == 0
    finally:
        s.cerrar()


def test_motor_nativo_apagado_tambien_recicla_si_el_trabajo_falla(tmp_path):
    from legereocr.servicio.trabajador import motor_nativo_apagado

    assert motor_nativo_apagado({"legere": falsos.LegereFalso()}) is False
    legere = falsos.LegereFalso()
    legere._respaldos_nativa["panico"] = 1
    assert motor_nativo_apagado({"legere": legere}) is True
    assert motor_nativo_apagado({}) is False and motor_nativo_apagado(None) is False


# ----------------------------------------------------------------- de punta a punta con el motor de verdad (lentas)

def _png(ancho: int) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (ancho, 700), "white")
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        fuente = ImageFont.load_default()
    for i, texto in enumerate(("Contrato de prestación de servicios 202600000926",
                               "El contratista entrega los bienes en el plazo pactado",
                               "Las partes firman en señal de aceptación")):
        dibujo.text((60, 80 + i * 90), texto, fill="black", font=fuente)
    salida = io.BytesIO()
    img.save(salida, format="PNG", dpi=(300, 300))
    return salida.getvalue()


def _leidas_por_el_motor(datos: bytes) -> list[bool]:
    return ["nativa" in (p.get("diagnostico") or {}).get("tiempos_ms", {}) for p in json.loads(datos)["paginas"]]


@pytest.mark.slow
def test_panico_de_un_cliente_no_deja_el_motor_apagado_para_los_demas(tmp_path, monkeypatch):
    pytest.importorskip("tesela")
    from legereocr.motores.pagina_nativa import disponible

    if not disponible():
        pytest.skip("sin la extensión tesela")
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    s = Servidor(tmp_path, falso=False, iniciador=f"{falsos.__name__}:iniciar_motor_con_panico",
                 trabajadores=1, plazo=120, tasa=0, precalentar=True)
    try:
        normal, hostil = _png(1240), _png(falsos.ANCHO_PANICO)
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", normal, timeout=180)
        assert st == 200 and _leidas_por_el_motor(r) == [True], r[:300]
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", hostil, timeout=180)
        assert st == 200 and _leidas_por_el_motor(r) == [False]      # su página, por Python
        assert b"index out of bounds" not in r and b"Panic" not in r
        for _ in range(2):    # antes: [False] hasta que el trabajador se reciclara por número (200 trabajos)
            st, _, r = s.pedir("POST", "/v1/sincrono/ocr", normal, timeout=180)
            assert st == 200 and _leidas_por_el_motor(r) == [True]
        assert _reciclados(s) == 1
    finally:
        s.cerrar()


# ----------------------------------------------------------------- la llamada que no cabe bajo el tope no aborta

class _NativoFalso:
    """``tesela.Pagina`` falso: cuenta llamadas y, si se le da un evento, espera dentro de la llamada (otra en vuelo)."""

    def __init__(self, esperar=None):
        import threading

        self.llamadas, self.esperar, self.dentro = 0, esperar, threading.Event()

    def ocr(self, img, **kw):
        self.llamadas += 1
        self.dentro.set()
        if self.esperar is not None:
            self.esperar.wait(30)
        return {"ok": True}


def _pagina_nativa(monkeypatch, tope_mib: int, privada_mib: int, nativo):
    import threading

    from legereocr.motores import pagina_nativa as pn

    monkeypatch.setattr(pn, "memoria_privada", lambda: privada_mib << 20)
    pagina = object.__new__(pn.PaginaNativa)          # sin construir el motor de verdad
    pagina._nativo, pagina._hilos, pagina._hilos_pool = nativo, 4, 2
    pagina._candado, pagina._en_vuelo, pagina._cerrado = threading.Lock(), 0, False
    pagina._libre = threading.Condition(pagina._candado)
    pagina._topes = [("job", tope_mib << 20, pn._uso_job)] if tope_mib else []
    pagina._reservado, pagina._vivas, pagina._cancelacion, pagina._liberar_memoria = 0, set(), None, None
    return pagina


def _img(mpx: float):
    import numpy as np

    lado = int((mpx * 1e6) ** 0.5)
    return np.zeros((lado, lado, 3), np.uint8)


def test_llamada_que_no_cabe_bajo_el_tope_no_llega_al_motor(monkeypatch):
    """Antes: la llamada iba al motor, que reserva con ``Vec`` infalible y ABORTABA el proceso al pasar el tope (medido
    en el servicio: 500 ``trabajador_caido`` con un PDF de 5 MB). Ahora no llega: ``SinMemoria`` y la página va por
    Python."""
    from legereocr.motores import pagina_nativa as pn

    nativo = _NativoFalso()
    pagina = _pagina_nativa(monkeypatch, tope_mib=1536, privada_mib=500, nativo=nativo)
    with pytest.raises(pn.SinMemoria):
        pagina.leer(_img(100), 0)              # 360 MiB + 8 B/px x 100 Mpx: no cabe en el 90 % de 1.5 GiB
    assert nativo.llamadas == 0 and pagina._reservado == 0 and pagina._en_vuelo == 0
    assert pagina.leer(_img(1), 0) == {"ok": True} and nativo.llamadas == 1 and pagina._reservado == 0


def _en_hilo(pagina, img):
    """Corre ``pagina.leer`` en un hilo; devuelve (hilo, lista donde queda el resultado o la excepción)."""
    import threading

    salida = []

    def correr():
        try:
            salida.append(pagina.leer(img, 0))
        except BaseException as exc:      # noqa: BLE001 - se revisa en la prueba
            salida.append(exc)

    hilo = threading.Thread(target=correr, daemon=True)
    hilo.start()
    return hilo, salida


def test_la_que_no_cabe_por_las_en_vuelo_espera_y_no_va_por_python(monkeypatch):
    """La reserva cuenta las llamadas en vuelo. Primera versión: la que no cabía por ellas daba ``SinMemoria`` y se iba
    por Python (medido: 1 y 2 de 5 hojas de 124 Mpx con tope 6000 que la base leía sin abortar, pico 4135 MiB). Ahora
    espera a que terminen y la lee el motor."""
    import threading
    import time

    soltar = threading.Event()
    nativo = _NativoFalso(esperar=soltar)
    pagina = _pagina_nativa(monkeypatch, tope_mib=1536, privada_mib=500, nativo=nativo)
    primera, _ = _en_hilo(pagina, _img(60))           # ~820 MiB reservados mientras corre
    assert nativo.dentro.wait(10)
    segunda, salida = _en_hilo(pagina, _img(30))      # sola cabría; con la otra en vuelo, no
    time.sleep(0.3)
    assert segunda.is_alive() and nativo.llamadas == 1 and not salida
    soltar.set()
    primera.join(10)
    segunda.join(10)
    assert salida == [{"ok": True}] and nativo.llamadas == 2
    assert pagina._reservado == 0 and pagina._en_vuelo == 0


def test_la_que_no_cabe_ni_sola_espera_y_da_sin_memoria(monkeypatch):
    import threading

    from legereocr.motores import pagina_nativa as pn

    soltar = threading.Event()
    nativo = _NativoFalso(esperar=soltar)
    pagina = _pagina_nativa(monkeypatch, tope_mib=1536, privada_mib=500, nativo=nativo)
    primera, _ = _en_hilo(pagina, _img(30))
    assert nativo.dentro.wait(10)
    segunda, salida = _en_hilo(pagina, _img(100))     # 1083 MiB + 500: no cabe ni con el proceso solo
    soltar.set()
    primera.join(10)
    segunda.join(10)
    assert len(salida) == 1 and isinstance(salida[0], pn.SinMemoria) and nativo.llamadas == 1
    assert pagina._reservado == 0 and pagina._en_vuelo == 0


def test_cerrar_despierta_a_la_que_espera_memoria(monkeypatch):
    import threading

    soltar = threading.Event()
    nativo = _NativoFalso(esperar=soltar)
    nativo.liberar = lambda: None
    pagina = _pagina_nativa(monkeypatch, tope_mib=1536, privada_mib=500, nativo=nativo)
    primera, _ = _en_hilo(pagina, _img(60))
    assert nativo.dentro.wait(10)
    segunda, salida = _en_hilo(pagina, _img(30))
    pagina.cerrar()
    segunda.join(5)
    try:
        assert not segunda.is_alive() and isinstance(salida[0], RuntimeError) and "cerrada" in str(salida[0])
        assert nativo.llamadas == 1
    finally:
        soltar.set()
        primera.join(10)


def test_sin_tope_de_proceso_no_se_mide_nada(monkeypatch):
    from legereocr.motores import pagina_nativa as pn

    nativo = _NativoFalso()
    pagina = _pagina_nativa(monkeypatch, tope_mib=0, privada_mib=10 ** 6, nativo=nativo)
    monkeypatch.setattr(pn, "memoria_privada", lambda: pytest.fail("sin tope no se mide la memoria"))
    assert pagina.leer(_img(100), 0) == {"ok": True} and pagina._reservado == 0


def test_sin_memoria_cae_a_python_y_el_motor_sigue(monkeypatch):
    import contextvars

    import numpy as np

    from legereocr import Legere
    from legereocr.api import _NATIVA
    from legereocr.motores.pagina_nativa import SinMemoria

    class Falso:
        def leer(self, img, limite_det, **kw):
            raise SinMemoria("no cabe")

        def cerrar(self):
            pass

    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    with Legere() as lg:
        falso = Falso()
        lg._pagina_nat = falso

        def dentro():
            _NATIVA.set(True)
            return lg._leer_nativa(falso, np.zeros((40, 60, 3), np.uint8), 0), _NATIVA.get()
        res, sigue = contextvars.copy_context().run(dentro)
        assert res is None and sigue is False and lg._respaldos_nativa == {"memoria": 1}
        assert lg._pagina_nat is falso                       # no se apaga: las demás páginas siguen en el motor
    from legereocr.servicio.trabajador import motor_nativo_apagado
    assert motor_nativo_apagado({"legere": lg}) is False      # ni recicla el trabajador


@pytest.mark.skipif(__import__("sys").platform != "win32", reason="job object solo en Windows")
def test_tope_del_job_object_se_lee(tmp_path):
    import subprocess
    import sys

    codigo = ("from legereocr.servicio.trabajador import aplicar_tope_memoria as a; "
              "from legereocr.motores.pagina_nativa import tope_memoria_proceso as t; "
              "assert a(1234); print(t() >> 20)")
    salida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, timeout=120)
    assert salida.returncode == 0, salida.stderr[-500:]
    assert int(salida.stdout.strip()) == 1234


def _pdf_hoja(lado: int) -> bytes:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (lado, lado), 255)
    dibujo = ImageDraw.Draw(img)
    try:
        fuente = ImageFont.truetype("arial.ttf", 40)
    except OSError:
        fuente = ImageFont.load_default()
    for i in range(60):               # texto denso, en columnas: con una sola columna el motor cabía en 1500 MB
        for x in range(0, lado - 1500, 1600):
            dibujo.text((60 + x, 60 + i * (lado // 61)), "Contrato de servicios 202600000926", fill=0, font=fuente)
    salida = io.BytesIO()
    img.save(salida, format="PDF", resolution=150)
    return salida.getvalue()


@pytest.mark.slow
@pytest.mark.skipif(__import__("sys").platform != "win32", reason="tope duro por job object solo en Windows")
def test_pagina_enorme_bajo_el_tope_del_trabajador_no_lo_aborta(tmp_path, monkeypatch):
    """Antes: una hoja de 12000x12000 px (PDF de 5 MB, 80 pulgadas a 150 DPI) con el tope del trabajador en 1500 MB
    abortaba el proceso dentro del motor (``memory allocation of … bytes failed``): 500 ``trabajador_caido``. ORT, con
    el mismo tope, la lee. Ahora la página va por Python y el trabajo termina (200)."""
    pytest.importorskip("tesela")
    from legereocr.motores.pagina_nativa import disponible

    if not disponible():
        pytest.skip("sin la extensión tesela")
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    s = Servidor(tmp_path, falso=False, trabajadores=1, plazo=300, tasa=0, tope_mb=1500, reciclar_mb=0,
                 precalentar=True)
    try:
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", _pdf_hoja(12000), cabeceras={"Content-Type": "application/pdf"},
                           timeout=300)
        assert st == 200, r[:300]
        doc = json.loads(r)
        assert len(doc["paginas"]) == 1 and len(doc["paginas"][0]["lineas"]) >= 30
        assert 'evento="muertes_total"' not in s.pedir("GET", "/metricas")[2].decode()
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", _png(1240), timeout=180)
        assert st == 200 and _leidas_por_el_motor(r) == [True]      # el motor sigue para los demás
    finally:
        s.cerrar()
