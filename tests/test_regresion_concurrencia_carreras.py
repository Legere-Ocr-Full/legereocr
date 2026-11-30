"""Concurrencia: reproducciones mínimas de lo confirmado EJECUTANDO."""
from __future__ import annotations

import threading

import pytest

from legereocr import Legere
from legereocr.api import LegereCerradoError


# ----------------------------- C2-1: carga perezosa con atajo fuera del candado vs cerrar()

class _Falso:
    """Recurso cargado de mentira: cerrar() lo suelta sin tocar ONNX."""

    def _cerrar(self):
        pass

    def cerrar(self):
        pass


_CARGAS = [
    ("_formulas", "_extractor_formulas", _Falso()),
    ("_lector_graficos", "_lector_modelo_graficos", _Falso()),
    ("_motores", "_asegurar_motores", (_Falso(), _Falso(), _Falso())),
    ("_det_escalada", "_asegurar_detector_escalada", (_Falso(), None)),
    ("_beam_dec", "_asegurar_beam", _Falso()),
    ("_orden_red", "_asegurar_orden_red", _Falso()),
    ("_rec_jpeg", "_rec_escalonado", _Falso()),
]


def _abrir_ventana(ocr: Legere, atributo: str):
    """Subclase con ``atributo`` como propiedad: la PRIMERA lectura desde el hilo que carga toma el valor y, antes de
    devolverlo, cede a otro hilo que llama ``cerrar()`` completo (la ventana entre el ``is None`` y el ``return``)."""
    en_ventana, cerrado = threading.Event(), threading.Event()
    estado = {"hilo": None, "lecturas": 0}

    def leer(self):
        valor = self.__dict__.get(atributo)
        if threading.get_ident() == estado["hilo"]:
            estado["lecturas"] += 1
            if estado["lecturas"] == 1:
                en_ventana.set()
                assert cerrado.wait(10)
        return valor

    def escribir(self, valor):
        self.__dict__[atributo] = valor

    ocr.__class__ = type("LegereConVentana", (type(ocr),), {atributo: property(leer, escribir)})
    return estado, en_ventana, cerrado


def _correr_en_ventana(ocr, atributo, metodo):
    estado, en_ventana, cerrado = _abrir_ventana(ocr, atributo)
    salida = {}

    def cargar():
        estado["hilo"] = threading.get_ident()
        try:
            salida["valor"] = getattr(ocr, metodo)()
        except BaseException as exc:                    # noqa: BLE001  se inspecciona abajo
            salida["error"] = exc

    hilo = threading.Thread(target=cargar)
    hilo.start()
    assert en_ventana.wait(10)
    ocr.cerrar()                                       # otro hilo cierra justo en la ventana
    cerrado.set()
    hilo.join(10)
    assert not hilo.is_alive()
    return salida


@pytest.mark.parametrize("atributo,metodo,falso", _CARGAS, ids=[c[1] for c in _CARGAS])
def test_carga_perezosa_con_cerrar_en_la_ventana_da_legere_cerrado(tmp_path, atributo, metodo, falso):
    ocr = Legere(modelos_dir=tmp_path)
    setattr(ocr, atributo, falso)                      # ya cargado: el hilo toma el atajo sin candado
    salida = _correr_en_ventana(ocr, atributo, metodo)
    assert "valor" not in salida, f"{metodo} devolvió {salida.get('valor')!r} tras cerrar()"
    assert isinstance(salida["error"], LegereCerradoError), repr(salida["error"])


def test_adjuntar_formulas_con_cerrar_en_la_ventana_no_da_attributeerror(tmp_path):
    """Efecto visible: sin el arreglo, ``analizar(formulas=True)`` cae con ``AttributeError: 'NoneType'``."""
    ocr = Legere(modelos_dir=tmp_path)
    ocr._formulas = _Falso()
    estado, en_ventana, cerrado = _abrir_ventana(ocr, "_formulas")
    salida = {}

    def adjuntar():
        estado["hilo"] = threading.get_ident()
        try:
            ocr._adjuntar_formulas(object(), None)
        except BaseException as exc:                    # noqa: BLE001
            salida["error"] = exc

    hilo = threading.Thread(target=adjuntar)
    hilo.start()
    assert en_ventana.wait(10)
    ocr.cerrar()
    cerrado.set()
    hilo.join(10)
    assert isinstance(salida.get("error"), LegereCerradoError), repr(salida.get("error"))


# ----------------------------- C2-2: verificación del manifiesto (firmado, rutas hostiles, caché de sha)

import json
import os
from types import SimpleNamespace

from legereocr import manifiesto as mf
from legereocr.motores.descarga import ruta_modelo

_CLAVES_MODELO = ("det_v6_tiny", "rec_latin", "ori_pagina", "ori_linea")


def _caso_manifiesto(tmp_path, clave=b"clave-sintetica"):
    modelos = tmp_path / "modelos"
    modelos.mkdir()
    for i, c in enumerate(_CLAVES_MODELO):
        ruta_modelo(c, modelos).write_bytes(bytes([i]) * 4096)
    carpeta = tmp_path / "trabajo"
    carpeta.mkdir()
    (carpeta / "origen.pdf").write_bytes(b"%PDF-1.4 contrato 202600000926\n")
    (carpeta / "salida.txt").write_text("texto 202600000926", encoding="utf-8")
    perfil = SimpleNamespace(det_modelo="det_v6_tiny", rec_modelo="rec_latin")
    m = mf.crear(carpeta / "origen.pdf", [carpeta / "salida.txt"], perfil=perfil, modelos_dir=modelos,
                 base=carpeta, clave=clave)
    destino = mf.escribir(m, carpeta / "salida.txt.manifiesto.json")
    return modelos, carpeta, destino


def test_manifiesto_firmado_detecta_salida_alterada_y_firma_ajena(tmp_path):
    modelos, carpeta, destino = _caso_manifiesto(tmp_path)
    assert mf.verificar(destino, modelos_dir=modelos, clave=b"clave-sintetica").ok
    # firma de OTRO documento pegada en este manifiesto (huella recalculada: no necesita clave)
    otro = mf.crear(carpeta / "salida.txt", [carpeta / "origen.pdf"], base=carpeta, clave=b"clave-sintetica")
    datos = json.loads(destino.read_text(encoding="utf-8"))
    datos["firma"] = otro["firma"]
    destino.write_text(mf.serializar(datos), encoding="utf-8")
    v = mf.verificar(destino, modelos_dir=modelos, clave=b"clave-sintetica")
    assert not v.ok and v.firma == "invalida"
    # salida alterada después de firmar (mismo tamaño)
    destino.write_text(mf.serializar(mf.crear(carpeta / "origen.pdf", [carpeta / "salida.txt"], base=carpeta,
                                              clave=b"clave-sintetica")), encoding="utf-8")
    (carpeta / "salida.txt").write_text("TEXTO 202600000926", encoding="utf-8")
    v = mf.verificar(destino, modelos_dir=modelos, clave=b"clave-sintetica")
    assert not v.ok and any(i["estado"] == "alterado" and i["rol"] == "salida" for i in v.items)


@pytest.mark.parametrize("nombre", ["../fuera.txt", "sub/../../fuera.txt", "C:/Windows/win.ini", "/etc/passwd",
                                    r"\\servidor\c$\x", "salida.txt:oculto", "salida.txt::$DATA", "nul.txt",
                                    "salida.txt.", "c:salida.txt"])
def test_manifiesto_rutas_hostiles_no_se_abren(tmp_path, nombre):
    modelos, carpeta, destino = _caso_manifiesto(tmp_path)
    (tmp_path / "fuera.txt").write_text("x", encoding="utf-8")
    datos = json.loads(destino.read_text(encoding="utf-8"))
    datos["salidas"] = [{"nombre": nombre, "bytes": 1, "sha256": "0" * 64}]
    datos.pop("firma")
    datos["huella"] = mf.huella_de(datos)
    destino.write_text(mf.serializar(datos), encoding="utf-8")
    v = mf.verificar(destino, modelos_dir=modelos)
    assert not v.ok
    assert [i["estado"] for i in v.items if i["rol"] == "salida"] == ["invalido"]


def test_manifiesto_modelo_cambiado_con_mismo_tamano_y_mtime_no_da_ok(tmp_path):
    """El sha de los modelos se cacheaba por (ruta, tamaño, mtime); en el MISMO proceso, un modelo
    reescrito con el mismo tamaño y el mtime restaurado pasaba la verificación como «ok»."""
    modelos, carpeta, destino = _caso_manifiesto(tmp_path)
    assert mf.verificar(destino, modelos_dir=modelos, clave=b"clave-sintetica").ok
    ruta = ruta_modelo("ori_pagina", modelos)
    st = ruta.stat()
    ruta.write_bytes(b"\xff" * st.st_size)                  # mismo tamaño, otro contenido
    os.utime(ruta, ns=(st.st_atime_ns, st.st_mtime_ns))     # mtime restaurado
    assert ruta.stat().st_mtime_ns == st.st_mtime_ns and ruta.stat().st_size == st.st_size
    v = mf.verificar(destino, modelos_dir=modelos, clave=b"clave-sintetica")
    estado = {i["nombre"]: i["estado"] for i in v.items if i["rol"] == "modelo"}
    assert estado["ori_pagina"] == "alterado", estado
    assert not v.ok


# ----------------------------- C2-3: MCP stdio, cola de llamadas sin tope

import io
import time

from legereocr.servicio import mcp_stdio


def _llamadas(n: int, relleno: int = 0) -> bytes:
    return b"".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": "tools/call",
                                "params": {"name": "ocr", "arguments": {"ruta": "a.png", "x": "r" * relleno}}}
                               ).encode() + b"\n" for i in range(n))


def test_mcp_llamadas_pendientes_tienen_tope_y_error_tipado():
    """Antes: cada ``tools/call`` iba al ``ThreadPoolExecutor`` (4 hilos) sin tope: miles de llamadas (de hasta 1 MiB
    cada una) quedaban retenidas en su cola interna sin respuesta hasta agotar la memoria."""
    srv = mcp_stdio.ServidorMcp(gestor=None, raices=[])
    soltar = threading.Event()
    atendidas = []

    def manejar_lento(m):
        assert soltar.wait(30)
        atendidas.append(m["id"])
        return mcp_stdio._ok(m["id"], {})
    srv.manejar = manejar_lento
    n = 1000
    entrada, salida = io.BytesIO(_llamadas(n)), io.BytesIO()
    hilo = threading.Thread(target=srv.atender, args=(entrada, salida))
    hilo.start()
    limite = time.monotonic() + 30
    while entrada.tell() < len(entrada.getvalue()) and time.monotonic() < limite:
        time.sleep(0.01)
    time.sleep(0.1)
    en_cola = srv._hilos._work_queue.qsize()
    ocupado = [json.loads(x) for x in salida.getvalue().splitlines()]
    soltar.set()
    hilo.join(30)
    assert not hilo.is_alive()
    tope = getattr(mcp_stdio, "MAX_PENDIENTES", None)
    assert tope is not None and en_cola <= tope, f"{en_cola} llamadas retenidas sin respuesta"
    assert len(ocupado) == n - tope
    assert {r["error"]["code"] for r in ocupado} == {mcp_stdio.ERROR_OCUPADO}
    respuestas = [json.loads(x) for x in salida.getvalue().splitlines()]
    assert len(respuestas) == n and sorted(r["id"] for r in respuestas) == list(range(n))   # cada id, una respuesta
    assert len(atendidas) == tope
