"""Servicio HTTP con cola: concurrencia, contrapresión, plazo, cancelación, reciclado, apagado,
entrada hostil, token, tasa y cabeceras. Todo en 127.0.0.1, en un puerto que asigna el sistema (bind al 0: sin puertos fijos ni carreras
entre corridas simultáneas).

Las pruebas de cola usan procesadores falsos (``tests/servicio_falsos.py``) en procesos de verdad;
las de entrada hostil usan el procesador real con ``precalentar=False`` (rechazan antes de cargar
modelos). Las que cargan modelos están marcadas ``slow``.
"""

import base64
import hashlib
import http.client
import io
import json
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

pytest.importorskip("starlette")
uvicorn = pytest.importorskip("uvicorn")

from legereocr.servicio.app import crear_app, leer_parametros, opciones_uvicorn, Rechazo  # noqa: E402
from legereocr.servicio.cola import (ColaLlena, Gestor, Trabajo, crear_raiz,  # noqa: E402
                                     limpiar_huerfanas, _proceso_vivo)
from legereocr.servicio.config import ConfigError, Configuracion  # noqa: E402
from legereocr.servicio.trabajador import detectar_extension, error_publico, sanear  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"
TOKEN = "t0k3n-de-prueba-0123456789"


class Servidor:
    """uvicorn real en un hilo, con un Gestor de procesos reales."""

    def __init__(self, tmp: Path, falso: bool = True, procesador: str | None = None, iniciador: str | None = None,
                 **pisar):
        # el socket se abre aquí con puerto 0 y se le entrega a uvicorn ya ligado: el puerto real se
        # conoce antes de arrancar (lo necesita la lista de Host permitidos) y nadie puede ganárselo
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.bind(("127.0.0.1", 0))
        cfg = Configuracion(**{"puerto": self.socket.getsockname()[1], "precalentar": False, "tmp": str(tmp), **pisar})
        cfg.validar()
        self.cfg = cfg
        if procesador or iniciador:
            self.gestor = Gestor(cfg, **{k: v for k, v in (("procesador", procesador), ("iniciador", iniciador)) if v})
        else:
            self.gestor = Gestor(cfg, procesador=PROC, iniciador=INI) if falso else Gestor(cfg)
        self.server = uvicorn.Server(uvicorn.Config(crear_app(cfg, self.gestor, esperar=60),
                                                    **opciones_uvicorn(cfg)))
        self.hilo = threading.Thread(target=self.server.run, kwargs={"sockets": [self.socket]}, daemon=True)
        self.hilo.start()
        limite = time.monotonic() + 90
        while not self.server.started and time.monotonic() < limite:
            time.sleep(0.05)
        assert self.server.started, "uvicorn no arrancó"

    def pedir(self, metodo, ruta, cuerpo=None, cabeceras=None, token=None, timeout=60):
        c = http.client.HTTPConnection("127.0.0.1", self.cfg.puerto, timeout=timeout)
        h = {"Host": f"127.0.0.1:{self.cfg.puerto}"}
        if cuerpo is not None and not any(k.lower() == "content-type" for k in (cabeceras or {})):
            h["Content-Type"] = "application/octet-stream"
        if token:
            h["Authorization"] = f"Bearer {token}"
        h.update(cabeceras or {})
        try:
            c.request(metodo, ruta, body=cuerpo, headers=h)
            r = c.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            c.close()

    def esperar_estado(self, ident, finales=("terminado", "fallido", "cancelado"), plazo=30.0, token=None):
        limite = time.monotonic() + plazo
        while time.monotonic() < limite:
            st, _, cuerpo = self.pedir("GET", f"/v1/trabajos/{ident}", token=token)
            datos = json.loads(cuerpo)
            if datos.get("estado") in finales:
                return datos
            time.sleep(0.05)
        raise AssertionError(f"el trabajo {ident} no terminó: {datos}")

    def cerrar(self):
        self.server.should_exit = True
        self.hilo.join(90)
        self.socket.close()


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("srv"), trabajadores=3, cola=8, plazo=3, reciclar_trabajos=0,
                 max_cuerpo=2 * 2 ** 20, sinc_paginas=5, tasa=0)
    yield s
    s.cerrar()


# ----------------------------------------------------------------- concurrencia

def test_n_clientes_simultaneos_no_mezclan_resultados(srv):
    """16 clientes a la vez en modo síncrono: cada uno recibe el sha256 de SU cuerpo."""
    cuerpos = [falsos.cuerpo(f"ECO-{i}", bytes([i]) * (1000 + 37 * i)) for i in range(16)]

    def uno(c):
        # 16 clientes superan la capacidad (3 trabajadores + cola de 8): en una máquina lenta llegan todos antes de
        # que termine el primero y el 429 dice «reintente», como haría un cliente bien hecho.
        for _ in range(200):
            st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", c)
            if st != 429:
                break
            time.sleep(0.05)
        return st, json.loads(r)

    with ThreadPoolExecutor(16) as ex:
        resultados = list(ex.map(uno, cuerpos))
    for c, (st, datos) in zip(cuerpos, resultados):
        assert st == 200
        assert datos["sha256"] == hashlib.sha256(c).hexdigest()
    assert len({d["pid"] for _, d in resultados}) > 1, "los 3 trabajadores deberían repartirse la carga"


def test_trabajo_asincrono_ciclo_completo(srv):
    st, h, r = srv.pedir("POST", "/v1/trabajos?tipo=markdown&paginas=1-2&nombre=a%00b.pdf", falsos.cuerpo("ECO"))
    assert st == 202 and h["location"].startswith("/v1/trabajos/")
    datos = json.loads(r)
    assert len(datos["id"]) == 32 and datos["nombre"] == "ab.pdf"   # controles fuera; solo etiqueta
    fin = srv.esperar_estado(datos["id"])
    assert fin["estado"] == "terminado" and "dir" not in fin
    st, h, r = srv.pedir("GET", f"/v1/trabajos/{datos['id']}/resultado")
    assert st == 200 and json.loads(r)["params"] == {"paginas": [1, 2]}
    st, _, _ = srv.pedir("DELETE", f"/v1/trabajos/{datos['id']}")
    assert st == 200
    assert srv.pedir("GET", f"/v1/trabajos/{datos['id']}")[0] == 404


# ----------------------------------------------------------------- plazo, cancelación, caídas

def test_plazo_agotado_mata_el_proceso_y_el_siguiente_funciona(srv):
    t0 = time.monotonic()
    st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("DORMIR:30"))
    assert st == 504 and json.loads(r)["error"]["codigo"] == "plazo_agotado"
    assert time.monotonic() - t0 < 10
    st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))
    assert st == 200


def test_cancelar_en_curso_y_en_cola(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, cola=4, plazo=60, tasa=0)
    try:
        ids = [json.loads(s.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("DORMIR:30"))[2])["id"]
               for _ in range(2)]
        s.esperar_estado(ids[0], finales=("en_curso",))
        assert json.loads(s.pedir("GET", f"/v1/trabajos/{ids[1]}")[2])["estado"] == "en_cola"
        t0 = time.monotonic()
        assert json.loads(s.pedir("DELETE", f"/v1/trabajos/{ids[1]}")[2])["estado"] == "cancelado"
        assert json.loads(s.pedir("DELETE", f"/v1/trabajos/{ids[0]}")[2])["estado"] == "cancelando"
        fin = s.esperar_estado(ids[0])
        assert fin["estado"] == "cancelado" and time.monotonic() - t0 < 10
        st, _, r = s.pedir("GET", f"/v1/trabajos/{ids[0]}/resultado")
        assert st == 409 and json.loads(r)["error"]["codigo"] == "cancelado"
        assert s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))[0] == 200
    finally:
        s.cerrar()


def test_caida_del_trabajador_no_tumba_el_servicio(srv):
    st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("MORIR"))
    assert st == 500 and json.loads(r)["error"]["codigo"] == "trabajador_caido"
    assert srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))[0] == 200


def test_errores_sin_trazas_ni_rutas_internas(srv):
    st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("FALLA"))
    assert st == 500 and json.loads(r)["error"] == {"codigo": "interno",
                                                     "mensaje": "error interno al procesar el documento"}
    st, _, r = srv.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("LIMITE"))
    texto = r.decode("utf-8")
    assert st == 422 and "limite_superado" in texto
    assert str(srv.gestor.raiz) not in texto and "\\\\" not in texto and "Traceback" not in texto


# ----------------------------------------------------------------- contrapresión y reciclado

def test_contrapresion_429_exacta_con_clientes_simultaneos(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, cola=2, plazo=60, tasa=0)
    try:
        with ThreadPoolExecutor(12) as ex:
            res = list(ex.map(lambda _: s.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("DORMIR:3")),
                              range(12)))
        estados = sorted(st for st, _, _ in res)
        assert estados.count(202) == 3 and estados.count(429) == 9      # cola 2 + 1 en curso
        rechazado = next(r for r in res if r[0] == 429)
        assert rechazado[1]["retry-after"] == "2"
        assert json.loads(rechazado[2])["error"]["codigo"] == "cola_llena"
        met = s.pedir("GET", "/metricas")[2].decode()
        assert 'evento="rechazos_cola_total"} 9' in met
        for _, _, r in (x for x in res if x[0] == 202):
            s.pedir("DELETE", f"/v1/trabajos/{json.loads(r)['id']}")
    finally:
        s.cerrar()


def test_reciclado_por_numero_y_por_memoria(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, cola=2, plazo=60, reciclar_trabajos=2, reciclar_mb=1500, tasa=0)
    try:
        pid = lambda orden: json.loads(s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo(orden))[2])["pid"]  # noqa: E731
        p1, p2, p3 = pid("ECO"), pid("ECO"), pid("ECO")
        assert p1 == p2 != p3                                   # tras 2 trabajos, proceso nuevo
        p4 = pid("MEMORIA:1700")                                # supera reciclar_mb
        assert p4 == p3 and pid("ECO") != p4
        assert 'evento="reciclados_total"} 2' in s.pedir("GET", "/metricas")[2].decode()
    finally:
        s.cerrar()


@pytest.mark.skipif(sys.platform != "win32", reason="tope duro por job object solo en Windows")
def test_tope_duro_de_memoria_por_trabajador(tmp_path):
    """Una asignación que pasa el tope falla DENTRO del trabajador (507) y el proceso se recicla."""
    s = Servidor(tmp_path, trabajadores=1, plazo=60, tope_mb=2000, reciclar_mb=0, tasa=0)
    try:
        pid = json.loads(s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))[2])["pid"]
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("MEMORIA:4000"))
        assert st == 507 and json.loads(r)["error"]["codigo"] == "memoria"
        assert json.loads(s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))[2])["pid"] != pid
    finally:
        s.cerrar()


def test_admision_atomica_con_50_hilos(tmp_path):
    """Sin procesos: solo el candado de admisión. Nunca más de cola + trabajadores."""
    g = Gestor(Configuracion(cola=5, trabajadores=2, tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    g._admite = True
    aceptados, barrera = [], threading.Barrier(50)

    def uno(i):
        barrera.wait()
        try:
            with g.reservar(1, 10) as r:
                ident, carpeta = g.nueva_carpeta()
                r.confirmar([Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png")])
                aceptados.append(i)
        except ColaLlena:
            pass
    hilos = [threading.Thread(target=uno, args=(i,)) for i in range(50)]
    [h.start() for h in hilos]
    [h.join() for h in hilos]
    assert len(aceptados) == 7 and g.resumen()["en_cola"] == 7 and g.resumen()["reservados"] == 0
    g._cerrado = True
    import shutil
    shutil.rmtree(g.raiz, ignore_errors=True)


def test_cancelar_gana_al_resultado_que_llega_despues(tmp_path):
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    ident, carpeta = g.nueva_carpeta()
    t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png", estado="en_curso")
    g._trabajos[ident] = t
    assert g.cancelar(ident) is t and t.cancelar
    g._terminar(t, "terminado", resultado={"archivo": "x", "paginas": 1})
    assert t.estado == "cancelado" and t.resultado is None
    g._terminar(t, "fallido", error={"codigo": "x"})         # el estado final se escribe una vez
    assert t.estado == "cancelado"
    import shutil
    shutil.rmtree(g.raiz, ignore_errors=True)


def _trabajo_con_restos(g):
    ident, carpeta = g.nueva_carpeta()
    (carpeta / "resultado.json").write_text("{}", encoding="utf-8")
    (carpeta / "temporal.bin").write_bytes(b"x" * 64)
    t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png", estado="en_curso")
    g._trabajos[ident] = t
    return t


def test_estado_final_se_publica_despues_de_limpiar(tmp_path, monkeypatch):
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    t = _trabajo_con_restos(g)
    limpiar = g._limpiar_carpeta
    vistos = []

    def espiar(tr, conservar):
        vistos.append(tr.estado)                              # durante la limpieza aún no es final
        g._terminar(tr, "fallido", error={"codigo": "x"})     # y nadie más puede cerrarlo a la vez
        return limpiar(tr, conservar)

    monkeypatch.setattr(g, "_limpiar_carpeta", espiar)
    g._terminar(t, "terminado", resultado={"archivo": "resultado.json", "paginas": 1})
    assert vistos == ["en_curso"] and t.estado == "terminado"
    assert sorted(p.name for p in t.dir.iterdir()) == ["resultado.json"] and t.bytes == 2
    import shutil
    shutil.rmtree(g.raiz, ignore_errors=True)


def test_cancelar_durante_la_limpieza_no_conserva_el_resultado(tmp_path, monkeypatch):
    g = Gestor(Configuracion(tmp=str(tmp_path)), procesador=PROC, iniciador=INI)
    t = _trabajo_con_restos(g)
    limpiar = g._limpiar_carpeta

    def cancelar_en_medio(tr, conservar):
        if conservar:
            assert g.cancelar(tr.id) is tr and tr.cancelar   # sigue en curso: la petición se registra
        return limpiar(tr, conservar)

    monkeypatch.setattr(g, "_limpiar_carpeta", cancelar_en_medio)
    g._terminar(t, "terminado", resultado={"archivo": "resultado.json", "paginas": 1})
    assert t.estado == "cancelado" and t.resultado is None and t.bytes == 0
    assert not t.dir.exists() or not any(t.dir.iterdir())
    import shutil
    shutil.rmtree(g.raiz, ignore_errors=True)


# ----------------------------------------------------------------- apagado y limpieza

def test_apagado_ordenado_termina_lo_en_curso_cancela_lo_encolado_y_limpia(tmp_path):
    g = Gestor(Configuracion(trabajadores=1, cola=4, tmp=str(tmp_path), precalentar=False),
               procesador=PROC, iniciador=INI)
    assert g.iniciar(esperar=60)
    trabajos = []
    for orden in ("DORMIR:1.5", "ECO", "ECO"):
        with g.reservar(1, 10) as r:
            ident, carpeta = g.nueva_carpeta()
            entrada = carpeta / "entrada.png"
            entrada.write_bytes(falsos.cuerpo(orden))
            t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=entrada)
            r.confirmar([t])
            trabajos.append(t)
    while trabajos[0].estado != "en_curso":
        time.sleep(0.02)
    procesos = [r.proceso for r in g._ranuras]
    g.cerrar(gracia=20)
    assert [t.estado for t in trabajos] == ["terminado", "cancelado", "cancelado"]
    assert not g.raiz.exists()
    assert all(not p.is_alive() for p in procesos if p is not None)
    with pytest.raises(Exception):
        with g.reservar(1, 1):
            pass


def test_apagado_forzado_mata_al_vencer_la_gracia(tmp_path):
    g = Gestor(Configuracion(trabajadores=1, tmp=str(tmp_path), precalentar=False), procesador=PROC, iniciador=INI)
    assert g.iniciar(esperar=60)
    with g.reservar(1, 10) as r:
        ident, carpeta = g.nueva_carpeta()
        (carpeta / "entrada.png").write_bytes(falsos.cuerpo("DORMIR:60"))
        t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "entrada.png")
        r.confirmar([t])
    while t.estado != "en_curso":
        time.sleep(0.02)
    t0 = time.monotonic()
    g.cerrar(gracia=0.5)
    assert t.estado == "cancelado" and time.monotonic() - t0 < 15 and not g.raiz.exists()


def test_limpieza_de_carpetas_huerfanas(tmp_path):
    muerto = subprocess.Popen([sys.executable, "-c", "pass"])
    muerto.wait()
    for nombre, pid in (("legere-servicio-muerto", muerto.pid), ("legere-servicio-vivo", None),
                        ("legere-servicio-sinmarca", "x")):
        d = tmp_path / nombre
        d.mkdir()
        (d / "entrada.pdf").write_bytes(b"%PDF-")
        if pid != "x":
            (d / ".pid").write_text(str(pid or __import__("os").getpid()))
    assert not _proceso_vivo(muerto.pid) and _proceso_vivo(__import__("os").getpid())
    assert limpiar_huerfanas(tmp_path) == 1
    assert not (tmp_path / "legere-servicio-muerto").exists()
    assert (tmp_path / "legere-servicio-vivo").exists() and (tmp_path / "legere-servicio-sinmarca").exists()


# ----------------------------------------------------------------- entrada hostil (HTTP)

def test_cuerpo_demasiado_grande_413_declarado_y_en_streaming(srv):
    grande = falsos.cuerpo("ECO", b"x" * (3 * 2 ** 20))
    st, _, r = srv.pedir("POST", "/v1/trabajos?tipo=ocr", grande)
    assert st == 413 and json.loads(r)["error"]["codigo"] == "cuerpo_demasiado_grande"
    # sin Content-Length (chunked): se corta al pasar el tope mientras llega
    c = http.client.HTTPConnection("127.0.0.1", srv.cfg.puerto, timeout=30)
    c.putrequest("POST", "/v1/trabajos?tipo=ocr")
    c.putheader("Content-Type", "application/octet-stream")
    c.putheader("Transfer-Encoding", "chunked")
    c.endheaders()
    try:
        for i in range(0, len(grande), 65536):
            trozo = grande[i:i + 65536]
            c.send(f"{len(trozo):x}\r\n".encode() + trozo + b"\r\n")
        c.send(b"0\r\n\r\n")
    except OSError:
        pass   # el servidor puede cerrar antes de leer todo
    r = c.getresponse()
    assert r.status == 413
    c.close()
    assert srv.gestor.resumen()["reservados"] == 0


def test_formatos_y_tipos_de_contenido_rechazados(srv):
    assert srv.pedir("POST", "/v1/trabajos?tipo=ocr", b"MZ\x90\x00 ejecutable")[0] == 415
    assert srv.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("ECO"),
                     {"Content-Type": "text/plain"})[0] == 415   # tipo de formulario: CSRF desde navegador
    assert srv.pedir("POST", "/v1/trabajos?tipo=ocr", b"")[0] == 400
    assert srv.pedir("POST", "/v1/trabajos?tipo=rm", falsos.cuerpo("ECO"))[0] == 400
    assert srv.pedir("POST", "/v1/trabajos?tipo=ocr&ruta=C:/x", falsos.cuerpo("ECO"))[0] == 400
    assert srv.pedir("POST", "/v1/trabajos?tipo=pdf&paginas=1", falsos.cuerpo("ECO"))[0] == 400


def test_host_ajeno_rechazado_dns_rebinding(srv):
    st, _, r = srv.pedir("GET", "/salud", cabeceras={"Host": f"atacante.example:{srv.cfg.puerto}"})
    assert st == 421 and json.loads(r)["error"]["codigo"] == "host_no_permitido"


def test_cabeceras_seguras_y_404_json(srv):
    st, h, _ = srv.pedir("GET", "/salud")
    assert st == 200 and h["x-content-type-options"] == "nosniff" and h["cache-control"] == "no-store"
    assert "default-src 'none'" in h["content-security-policy"] and "server" not in h
    st, h, r = srv.pedir("GET", "/../../etc/passwd")
    assert st == 404 and json.loads(r)["error"]["codigo"] == "no_existe" and h["x-frame-options"] == "DENY"
    assert srv.pedir("GET", "/v1/trabajos/" + "0" * 32)[0] == 404


def test_lote_con_base64(srv):
    docs = [{"nombre": f"d{i}.png", "contenido": base64.b64encode(falsos.cuerpo(f"ECO-{i}")).decode()}
            for i in range(3)]
    st, h, r = srv.pedir("POST", "/v1/lotes", json.dumps({"tipo": "ocr", "documentos": docs}).encode(),
                         {"Content-Type": "application/json"})
    assert st == 202
    datos = json.loads(r)
    for t in datos["trabajos"]:
        srv.esperar_estado(t["id"])
    st, _, r = srv.pedir("GET", h["location"])
    lote = json.loads(r)
    assert lote["estado"] == "terminado" and lote["por_estado"] == {"terminado": 3}
    malo = docs + [{"contenido": "!!!no-es-base64"}]
    st, _, _ = srv.pedir("POST", "/v1/lotes", json.dumps({"tipo": "ocr", "documentos": malo}).encode(),
                         {"Content-Type": "application/json"})
    assert st == 400 and srv.gestor.resumen()["reservados"] == 0
    muchos = docs * 10
    st, _, _ = srv.pedir("POST", "/v1/lotes", json.dumps({"tipo": "ocr", "documentos": muchos}).encode(),
                         {"Content-Type": "application/json"})
    assert st == 413


def test_parametros_lista_cerrada():
    assert leer_parametros("ubicar", {"valor": "202600000926", "umbral": "0.9"}) == {
        "valor": "202600000926", "umbral": 0.9}
    for tipo, crudos in (("ocr", {"paginas": "0"}), ("ocr", {"paginas": "3-1"}), ("ubicar", {}),
                         ("ocr", {"valor": "x"}), ("pdf", {"modo": "ejecutar"}), ("ocr", {"tablas": "quizas"})):
        with pytest.raises(Rechazo):
            leer_parametros(tipo, crudos)


def test_firmas_y_saneado():
    assert detectar_extension(b"%PDF-1.7") == ".pdf" and detectar_extension(b"basura%PDF-1.4") == ".pdf"
    assert detectar_extension(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == ".webp"
    assert detectar_extension(b"<svg") is None and detectar_extension(b"PK\x03\x04") is None
    msg = sanear(r"falló C:\Users\x\AppData\Local\Temp\legere-servicio-1\ab\entrada.pdf y /tmp/a/b.pdf")
    assert "Users" not in msg and "/tmp" not in msg
    assert error_publico(MemoryError())["codigo"] == "memoria"


# ----------------------------------------------------------------- token y tasa

def test_config_falla_cerrado():
    with pytest.raises(ConfigError):
        Configuracion(host="0.0.0.0").validar()               # expuesto sin token
    with pytest.raises(ConfigError):
        Configuracion(token="corto").validar()
    Configuracion(host="0.0.0.0", token=TOKEN).validar()
    Configuracion(host="::1").validar()


def test_token_y_limite_de_tasa(tmp_path):
    s = Servidor(tmp_path, trabajadores=1, token=TOKEN, tasa=20)
    try:
        assert s.pedir("GET", "/salud")[0] == 200                       # salud: pública
        assert s.pedir("GET", "/metricas")[0] == 401
        st, h, _ = s.pedir("GET", "/metricas", token=TOKEN[:-1] + "x")
        assert st == 401 and h["www-authenticate"] == "Bearer"
        assert s.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("ECO"), token="x" * 26)[0] == 401
        assert s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"), token=TOKEN)[0] == 200
        codigos = [s.pedir("GET", "/metricas", token=TOKEN)[0] for _ in range(25)]
        assert 429 in codigos and codigos[0] == 200
        assert s.pedir("GET", "/salud")[0] == 200                       # la tasa no bloquea la salud
    finally:
        s.cerrar()


# ----------------------------------------------------------------- procesador real, sin modelos

def _pdf(paginas: int, cifrado: bool = False) -> bytes:
    import pikepdf
    pdf = pikepdf.new()
    for _ in range(paginas):
        pdf.add_blank_page(page_size=(200, 200))
    buf = io.BytesIO()
    pdf.save(buf, encryption=pikepdf.Encryption(owner="o", user="u") if cifrado else False)
    return buf.getvalue()


def _png_bomba() -> bytes:
    """PNG de ~100 B que declara 60000 x 60000 px (3.6 Gpx)."""
    import struct
    import zlib

    def trozo(tipo, datos):
        return struct.pack(">I", len(datos)) + tipo + datos + struct.pack(">I", zlib.crc32(tipo + datos))
    ihdr = struct.pack(">IIBBBBB", 60000, 60000, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", ihdr) + trozo(b"IDAT", zlib.compress(b"\x00" * 64))
            + trozo(b"IEND", b""))


@pytest.fixture(scope="module")
def real(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("real"), falso=False, trabajadores=1, plazo=60, sinc_paginas=3, tasa=0)
    yield s
    s.cerrar()


def test_hostil_bomba_pdf_roto_cifrado_y_paginas(real):
    st, _, r = real.pedir("POST", "/v1/sincrono/ocr", _png_bomba())
    assert st == 422 and json.loads(r)["error"]["codigo"] == "limite_superado"
    st, _, r = real.pedir("POST", "/v1/sincrono/ocr", b"%PDF-1.7\n1 0 obj << /Type /Catalog >>\n%%EOF basura")
    assert st == 422 and json.loads(r)["error"]["codigo"] == "entrada_invalida"
    st, _, r = real.pedir("POST", "/v1/sincrono/texto", _pdf(2, cifrado=True))
    assert st == 422 and json.loads(r)["error"]["codigo"] == "pdf_cifrado"
    st, _, r = real.pedir("POST", "/v1/sincrono/texto", _pdf(6))
    assert st == 413 and json.loads(r)["error"]["codigo"] == "demasiadas_paginas"
    st, _, r = real.pedir("POST", "/v1/sincrono/texto?paginas=9", _pdf(2))
    assert st == 422 and json.loads(r)["error"]["codigo"] == "paginas_invalidas"
    texto = r.decode()
    assert str(real.gestor.raiz) not in texto and "Traceback" not in texto


def test_hostil_bomba_por_la_via_asincrona(real):
    st, _, r = real.pedir("POST", "/v1/trabajos?tipo=ocr", _png_bomba())
    fin = real.esperar_estado(json.loads(r)["id"])
    assert fin["estado"] == "fallido" and fin["error"]["codigo"] == "limite_superado"
    assert real.pedir("GET", f"/v1/trabajos/{fin['id']}/resultado")[0] == 422


# ----------------------------------------------------------------- con modelos (slow)

def _imagen_texto() -> bytes:
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (1400, 500), 255)
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 52)
    except OSError:
        f = ImageFont.load_default()
    d.text((60, 80), "Contrato No. 202600000926", fill=0, font=f)
    d.text((60, 220), "Valor total del servicio", fill=0, font=f)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


@pytest.mark.slow
def test_e2e_ocr_real_sincrono_y_asincrono(tmp_path):
    s = Servidor(tmp_path, falso=False, trabajadores=1, plazo=120, tasa=0)
    try:
        st, h, r = s.pedir("POST", "/v1/sincrono/texto", _imagen_texto(), {"Content-Type": "image/png"})
        assert st == 200 and "202600000926" in r.decode() and h["x-legere-paginas"] == "1"
        st, _, r = s.pedir("POST", "/v1/trabajos?tipo=ocr", _imagen_texto())
        ident = json.loads(r)["id"]
        assert s.esperar_estado(ident, plazo=120)["estado"] == "terminado"
        st, _, r = s.pedir("GET", f"/v1/trabajos/{ident}/resultado")
        texto = r.decode()
        assert st == 200 and "202600000926" in texto and str(s.gestor.raiz) not in texto
        assert json.loads(texto)["ruta"] == "documento.png"
        st, _, r = s.pedir("POST", "/v1/sincrono/ubicar?valor=202600000926", _imagen_texto())
        assert st == 200 and json.loads(r)["estado"] == "exacto"
    finally:
        s.cerrar()
    assert not s.gestor.raiz.exists()
