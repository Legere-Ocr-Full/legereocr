"""Seguridad: cancelar un trabajo en curso sin matar al proceso trabajador.

Antes, cancelar en curso (``DELETE`` o el cliente síncrono que se desconecta) mataba el proceso: cada cancelación
costaba recargar los modelos, un DoS barato (abrir y cerrar conexiones). Ahora la cola avisa al proceso por un canal
propio con el id del trabajo; el proceso cancela el ``limites.CorteTrabajo`` de ESE trabajo (el presupuesto deja de
entregar páginas y las llamadas nativas en vuelo cortan su ``Cancelacion``), responde y sigue vivo. Si no responde en
``gracia_cancelar``, se mata como antes. Carreras cubiertas:

1. aviso tardío del trabajo N contra el trabajo N+1 del mismo proceso;
2. cancelar dos veces, o cancelar y vencer el plazo a la vez: un solo estado final;
3. cancelar en la parte Python (entre páginas) y dentro de la llamada nativa;
4. sin respuesta en la gracia: muere como antes y la ranura arranca otro;
5. el vigía del hijo: canal propio, sale con EOF y no retiene la salida del proceso;
6. tras el corte cooperativo: vuelo en 0, mismo pid y la petición siguiente rápida (lenta, con la extensión).
"""

from __future__ import annotations

import contextvars
import http.client
import json
import multiprocessing as mp
import shutil
import threading
import time

import numpy as np
import pytest

pytest.importorskip("starlette")

from legereocr import limites  # noqa: E402
from legereocr.servicio import cola as modulo_cola  # noqa: E402
from legereocr.servicio.cola import Gestor, Trabajo  # noqa: E402
from legereocr.servicio.config import Configuracion  # noqa: E402
from legereocr.servicio.trabajador import Avisos, escuchar_avisos  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"


# ----------------------------------------------------------------- el corte del trabajo en la biblioteca

def test_corte_trabajo_levanta_las_llamadas_registradas_y_las_que_llegan_tarde():
    corte = limites.CorteTrabajo()
    viva, suelta = falsos.CancelacionFalsa(), falsos.CancelacionFalsa()
    corte.registrar(viva)
    corte.registrar(suelta)
    corte.soltar(suelta)
    corte.cancelar()
    corte.cancelar()                               # idempotente
    assert corte.cancelado and viva.cancelada and not suelta.cancelada
    tarde = falsos.CancelacionFalsa()
    corte.registrar(tarde)                         # el trabajo ya estaba cancelado: sale en su primera mirada
    assert tarde.cancelada

    class _Rota:
        def cancelar(self):
            raise RuntimeError("extensión rota")
    otro = limites.CorteTrabajo()
    otro.registrar(_Rota())
    otro.cancelar()                                # no escapa: quien cancela es el vigía del proceso
    assert otro.cancelado


def test_presupuesto_con_corte_deja_de_entregar_paginas_y_sin_corte_no_cambia():
    sin = limites.PresupuestoTiempo(0)
    fuente = iter(range(5))
    assert not sin.activo and sin.filtrar(fuente) is fuente and sin.restante_corte() is None

    corte = limites.CorteTrabajo()
    with limites.con_corte(corte):
        presupuesto = limites.PresupuestoTiempo(0)
    assert limites.corte_trabajo() is None and presupuesto.corte is corte and presupuesto.activo
    assert presupuesto.restante_corte() is None    # sin reloj: la llamada nativa no lleva plazo
    entregadas = []
    for pagina in presupuesto.filtrar(iter(range(10))):
        entregadas.append(pagina)
        if pagina == 2:
            corte.cancelar()
    assert entregadas == [0, 1, 2] and presupuesto.agotado and presupuesto.omitida == 3
    assert presupuesto.restante_corte() == 0.0
    assert presupuesto.diagnostico()["cancelado"] is True and "cancelado" in str(presupuesto.error())


class _Leer:
    def __init__(self):
        self.kw, self.llamadas = None, 0

    def leer(self, img, limite_det, **kw):
        self.llamadas += 1
        self.kw = kw
        return {"ok": True}


def _leer_nativa(lg, falso, presupuesto):
    from legereocr.api import _NATIVA, _PRESUPUESTO_NATIVA

    def dentro():
        _NATIVA.set(True)
        _PRESUPUESTO_NATIVA.set(presupuesto)
        try:
            return lg._leer_nativa(falso, np.zeros((40, 60, 3), np.uint8), 0)
        except BaseException as exc:      # noqa: BLE001 - se revisa en la prueba
            return exc
    return contextvars.copy_context().run(dentro)


def test_leer_nativa_pasa_el_corte_y_no_llama_al_motor_si_ya_se_cancelo(monkeypatch):
    from legereocr import Legere
    from legereocr.api import _CorteNativo

    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    monkeypatch.delenv("LEGERE_MAX_SEGUNDOS", raising=False)
    corte = limites.CorteTrabajo()
    presupuesto = limites.PresupuestoTiempo(0, corte=corte)
    with Legere() as lg:
        falso = _Leer()
        assert _leer_nativa(lg, falso, presupuesto) == {"ok": True}
        assert falso.kw["corte"] is corte and falso.kw["plazo_ms"] == 0
        corte.cancelar()
        exc = _leer_nativa(lg, falso, presupuesto)
        assert isinstance(exc, _CorteNativo) and exc.marca["cancelado"] is True and falso.llamadas == 1
        sin_corte = _Leer()
        assert _leer_nativa(lg, sin_corte, limites.PresupuestoTiempo(5)) == {"ok": True}
        assert "corte" not in sin_corte.kw         # fuera del servicio la llamada no cambia
        assert lg._respaldos_nativa == {}


def test_cancelar_un_trabajo_corta_solo_sus_llamadas_y_la_instancia_sigue():
    """Dos trabajos con llamadas en vuelo en la misma ``PaginaNativa``: cancelar uno corta su llamada en su siguiente
    renglón (no la del otro) y la instancia NO se cierra (``cerrar`` cortaba todas y la dejaba inservible)."""
    pagina = falsos.pagina_nativa_falsa()
    uno, otro = limites.CorteTrabajo(), limites.CorteTrabajo()
    salidas: dict = {}

    def correr(nombre, corte, plazo_ms):
        try:
            salidas[nombre] = pagina.leer(np.zeros((8, 8, 3), np.uint8), 0, plazo_ms=plazo_ms, corte=corte)
        except RuntimeError as exc:
            salidas[nombre] = exc
    hilos = [threading.Thread(target=correr, args=("uno", uno, 30_000), daemon=True),
             threading.Thread(target=correr, args=("otro", otro, 1_500), daemon=True)]
    for h in hilos:
        h.start()
    limite = time.monotonic() + 10
    while pagina._en_vuelo < 2 and time.monotonic() < limite:
        time.sleep(0.005)
    t0 = time.monotonic()
    uno.cancelar()
    hilos[0].join(5)
    assert not hilos[0].is_alive() and time.monotonic() - t0 < 1.0
    assert "cancelada" in str(salidas["uno"]) and "otro" not in salidas    # el otro trabajo sigue en vuelo
    hilos[1].join(5)
    assert "plazo" in str(salidas["otro"])
    assert pagina._en_vuelo == 0 and pagina._vivas == set() and not pagina._cerrado
    with pytest.raises(RuntimeError, match="plazo"):
        pagina.leer(np.zeros((8, 8, 3), np.uint8), 0, plazo_ms=20, corte=limites.CorteTrabajo())


# ----------------------------------------------------------------- el proceso trabajador: avisos por id y vigía

def test_aviso_tardio_o_de_otro_trabajo_no_corta_el_siguiente():
    """Carrera 1. El aviso de N que llega cuando N ya terminó no corta N+1 (cada trabajo tiene su corte); el que llega
    antes de que el bucle tome N (van por tuberías distintas) lo deja cancelado desde el principio."""
    avisos = Avisos()
    n = avisos.empezar("n")
    avisos.terminar()
    assert avisos.cancelar("n") is False           # tardío
    siguiente = avisos.empezar("n+1")
    assert not siguiente.cancelado and not n.cancelado
    assert avisos.cancelar("n+1") is True and siguiente.cancelado
    avisos.terminar()
    assert avisos.cancelar("adelantado") is False
    assert avisos.empezar("adelantado").cancelado
    avisos.terminar()
    assert not avisos.empezar("otro").cancelado     # el pendiente era de otro id


def test_vigia_lee_su_canal_y_sale_con_eof():
    """Carrera 5. El vigía lee solo su tubería (el bucle no compite por la del trabajo), ignora basura y termina
    cuando el padre cierra el canal."""
    lector, escritor = mp.Pipe(duplex=False)
    avisos = Avisos()
    corte = avisos.empezar("abc")
    hilo = escuchar_avisos(lector, avisos)
    escritor.send_bytes(b"\xff\xfe")               # no es ASCII: se ignora
    escritor.send_bytes(b"otro")
    escritor.send_bytes(b"abc")
    limite = time.monotonic() + 5
    while not corte.cancelado and time.monotonic() < limite:
        time.sleep(0.01)
    assert corte.cancelado and hilo.is_alive() and hilo.daemon
    escritor.close()
    hilo.join(5)
    assert not hilo.is_alive()
    lector.close()


def test_el_proceso_con_vigia_sale_limpio_y_sigue_sin_el_canal(tmp_path):
    """Carrera 5, en un proceso de verdad: un aviso en el canal no le quita mensajes al bucle (el trabajo responde por
    su tubería) y, con el vigía bloqueado en su ``recv``, ``salir`` termina el proceso con código 0 al instante (el
    vigía no retiene la salida: el reciclado no acaba en ``kill``)."""
    ctx = mp.get_context("spawn")
    padre, hijo = ctx.Pipe()
    lector, escritor = ctx.Pipe(duplex=False)
    proceso = ctx.Process(target=modulo_cola._entrada_trabajador,
                          args=(hijo, PROC, INI, {"tmp": str(tmp_path)}, lector), daemon=True)
    proceso.start()
    hijo.close()
    lector.close()
    entrada = tmp_path / "e.png"
    entrada.write_bytes(falsos.cuerpo("ECO"))

    def trabajo(ident):
        padre.send(("trabajo", {"id": ident, "tipo": "ocr", "params": {}, "entrada": str(entrada),
                                "dir": str(tmp_path), "max_paginas": None}))
        return padre.poll(30) and padre.recv()[0]
    try:
        assert padre.poll(90) and padre.recv()[0] == "listo"
        escritor.send_bytes(b"y" * 32)             # aviso de otro trabajo: queda pendiente, no estorba
        assert trabajo("x" * 32) == "resultado"
        t0 = time.monotonic()
        padre.send(("salir",))                     # el vigía sigue bloqueado en su ``recv``
        proceso.join(10)
        assert proceso.exitcode == 0 and time.monotonic() - t0 < 5
    finally:
        if proceso.is_alive():
            proceso.kill()
        padre.close()
        escritor.close()


# ----------------------------------------------------------------- la ranura: gracia, respaldo y un solo final

class _ProcesoVivo:
    exitcode = None

    def __init__(self):
        self.matado = False

    def is_alive(self):
        return not self.matado

    def kill(self):
        self.matado = True

    def join(self, *_):
        pass


@pytest.fixture
def gestor(tmp_path):
    g = Gestor(Configuracion(tmp=str(tmp_path), gracia_cancelar=5), procesador=PROC, iniciador=INI)
    yield g
    shutil.rmtree(g.raiz, ignore_errors=True)


def _en_curso(g: Gestor) -> Trabajo:
    ident, carpeta = g.nueva_carpeta()
    (carpeta / "resultado.json").write_text("{}", encoding="utf-8")
    t = Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "e.png", estado="en_curso")
    g._trabajos[ident] = t
    return t


def _ranura_con_hijo(g: Gestor, responder: bool):
    """La ranura 0 con un «proceso» que es un hilo: lee el trabajo, junta los avisos de su canal y, si ``responder``,
    contesta al primero como un trabajador que cortó a tiempo."""
    r = g._ranuras[0]
    padre, hijo = mp.Pipe()
    lector, escritor = mp.Pipe(duplex=False)
    r.proceso, r.conn, r.avisos = _ProcesoVivo(), padre, escritor
    vistos: dict = {"avisos": []}

    def hijo_falso():
        try:
            vistos["trabajo"] = hijo.recv()
            while True:
                if not lector.poll(10):
                    return
                vistos["avisos"].append(lector.recv_bytes())
                if responder and len(vistos["avisos"]) == 1:
                    hijo.send(("resultado", {"archivo": "resultado.json", "mime": "application/json",
                                             "paginas": 1, "parcial": True}))
        except (EOFError, OSError):
            return
    hilo = threading.Thread(target=hijo_falso, daemon=True)
    hilo.start()
    return r, hilo, vistos, (hijo, lector)


def _cerrar(r, hilo, extremos):
    """EOF al hilo por los extremos del padre (si la ranura no los cerró ya) y después los del «hijo»."""
    for c in (r.avisos, r.conn):
        if c is not None:
            c.close()
    r.avisos = r.conn = r.proceso = None
    hilo.join(5)
    for c in extremos:
        c.close()


def test_ranura_avisa_y_conserva_el_proceso_si_responde_en_la_gracia(gestor):
    """Carreras 2 y 3 en la ranura. Antes: ``t.cancelar`` mataba el proceso en el acto (``muertes_total`` = 1, sin
    aviso). Ahora le manda el id, espera la respuesta, la descarta (409) y el proceso queda."""
    t = _en_curso(gestor)
    gestor.cancelar(t.id)
    r, hilo, vistos, extremos = _ranura_con_hijo(gestor, responder=True)
    proceso, conn = r.proceso, r.conn
    r._ejecutar(t)
    assert t.estado == "cancelado" and t.error["http"] == 409 and t.resultado is None
    assert r.proceso is proceso and not proceso.matado and r.conn is conn
    assert vistos["trabajo"][1]["id"] == t.id and vistos["avisos"] == [t.id.encode("ascii")]
    m = gestor.metricas.contadores
    assert "muertes_total" not in m and m["cancelaciones_cooperativas_total"] == 1
    assert m["trabajos_cancelado_total"] == 1 and not t.dir.exists()     # el resultado se descarta
    _cerrar(r, hilo, extremos)


def test_ranura_mata_si_no_responde_en_la_gracia(gestor):
    """Carrera 4. Una etapa que no mira el corte, una extensión vieja o un cuelgue con el GIL tomado: pasada la gracia
    se mata como antes y la ranura queda sin proceso (su bucle arranca otro)."""
    gestor.cfg.gracia_cancelar = 0.4
    t = _en_curso(gestor)
    gestor.cancelar(t.id)
    r, hilo, vistos, extremos = _ranura_con_hijo(gestor, responder=False)
    proceso = r.proceso
    t0 = time.monotonic()
    r._ejecutar(t)
    espera = time.monotonic() - t0
    assert 0.35 < espera < 3.0, espera
    assert t.estado == "cancelado" and t.error["http"] == 409
    assert proceso.matado and r.proceso is None and r.avisos is None
    assert gestor.metricas.contadores["muertes_total"] == 1
    assert vistos["avisos"] == [t.id.encode("ascii")]
    _cerrar(r, hilo, extremos)


def test_cancelar_y_vencer_el_plazo_a_la_vez_publica_un_solo_final(gestor):
    """Carrera 2. Cancelado con un plazo que vence dentro de la gracia y cancelaciones repetidas desde otro hilo: un
    solo aviso, un solo estado final (``cancelado``, no ``plazo_agotado``) y la espera no pasa del plazo."""
    gestor.cfg.plazo = 0.6
    t = _en_curso(gestor)
    gestor.cancelar(t.id)
    r, hilo, vistos, extremos = _ranura_con_hijo(gestor, responder=False)
    parar = threading.Event()

    def martillo():
        while not parar.is_set():
            gestor.cancelar(t.id, solo_activo=True)
    otro = threading.Thread(target=martillo, daemon=True)
    otro.start()
    t0 = time.monotonic()
    try:
        r._ejecutar(t)
    finally:
        parar.set()
        otro.join(5)
    assert time.monotonic() - t0 < 2.0
    m = gestor.metricas.contadores
    assert t.estado == "cancelado" and t.error["codigo"] == "cancelado"
    assert m["trabajos_cancelado_total"] == 1 and "trabajos_fallido_total" not in m and m["muertes_total"] == 1
    assert vistos["avisos"] == [t.id.encode("ascii")]
    _cerrar(r, hilo, extremos)


def test_sin_gracia_se_mata_al_instante_como_antes(gestor):
    gestor.cfg.gracia_cancelar = 0
    t = _en_curso(gestor)
    gestor.cancelar(t.id)
    r, hilo, vistos, extremos = _ranura_con_hijo(gestor, responder=True)
    t0 = time.monotonic()
    r._ejecutar(t)
    assert time.monotonic() - t0 < 1.0 and t.estado == "cancelado" and r.proceso is None
    assert gestor.metricas.contadores["muertes_total"] == 1 and vistos["avisos"] == []
    _cerrar(r, hilo, extremos)


def test_configuracion_de_la_gracia(monkeypatch):
    monkeypatch.delenv("LEGERE_SERVICIO_GRACIA_CANCELAR", raising=False)
    assert Configuracion.desde_entorno().gracia_cancelar == 5
    monkeypatch.setenv("LEGERE_SERVICIO_GRACIA_CANCELAR", "0")
    assert Configuracion.desde_entorno().gracia_cancelar == 0
    monkeypatch.setenv("LEGERE_SERVICIO_GRACIA_CANCELAR", "-3")
    assert Configuracion.desde_entorno().gracia_cancelar == 5


# ----------------------------------------------------------------- el servicio con procesos de verdad (dobles)

def _servidor(tmp_path, monkeypatch, **pisar):
    from tests.test_servicio import Servidor

    bitacora = tmp_path / "cortes.jsonl"
    monkeypatch.setenv("LEGERE_PRUEBA_CORTES", str(bitacora))
    s = Servidor(tmp_path / "srv", **{"trabajadores": 1, "cola": 4, "plazo": 60, "tasa": 0, **pisar})
    limite = time.monotonic() + 90
    while not s.gestor.pids() and time.monotonic() < limite:
        time.sleep(0.05)
    assert s.gestor.pids(), "el trabajador no arrancó"
    return s, bitacora


def _bitacora(ruta) -> dict:
    if not ruta.exists():
        return {}
    return {d["id"]: d for d in (json.loads(x) for x in ruta.read_text(encoding="utf-8").splitlines() if x.strip())}


def _contador(s, evento: str) -> int:
    for linea in s.pedir("GET", "/metricas")[2].decode().splitlines():
        if f'evento="{evento}"' in linea:
            return int(linea.rsplit(" ", 1)[1])
    return 0


def _encolar(s, orden: str) -> str:
    st, _, r = s.pedir("POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo(orden))
    assert st == 202, r[:200]
    return json.loads(r)["id"]


def _pid_eco(s) -> int:
    st, _, r = s.pedir("POST", "/v1/sincrono/ocr", falsos.cuerpo("ECO"))
    assert st == 200, r[:200]
    return json.loads(r)["pid"]


@pytest.mark.parametrize("orden", ["CORTE:30", "NATIVA:30"])
def test_cancelar_en_curso_corta_y_conserva_el_trabajador(tmp_path, monkeypatch, orden):
    """Carrera 3 de punta a punta: entre páginas (``CORTE``) y dentro de la llamada «nativa» (``NATIVA``, por
    ``PaginaNativa.leer``). Antes: 409 pero proceso muerto (pid nuevo, ``muertes_total`` = 1)."""
    s, bitacora = _servidor(tmp_path, monkeypatch)
    try:
        pid = _pid_eco(s)
        ident = _encolar(s, orden)
        s.esperar_estado(ident, finales=("en_curso",))
        time.sleep(0.3)
        t0 = time.monotonic()
        assert json.loads(s.pedir("DELETE", f"/v1/trabajos/{ident}")[2])["estado"] == "cancelando"
        fin = s.esperar_estado(ident)
        assert fin["estado"] == "cancelado" and time.monotonic() - t0 < 3.0
        st, _, r = s.pedir("GET", f"/v1/trabajos/{ident}/resultado")
        assert st == 409 and json.loads(r)["error"]["codigo"] == "cancelado"
        assert _pid_eco(s) == pid
        assert _contador(s, "muertes_total") == 0 and _contador(s, "cancelaciones_cooperativas_total") == 1
        linea = _bitacora(bitacora)[ident]
        assert linea["pid"] == pid
        if orden.startswith("CORTE"):
            assert linea["cancelado"] is True and linea["paginas"] < 100
        else:
            assert linea["cortada"] == "página: llamada cancelada" and linea["en_vuelo"] == 0 and linea["vivas"] == 0
    finally:
        s.cerrar()


def test_desconexion_del_cliente_sincrono_corta_sin_matar(tmp_path, monkeypatch):
    """El abierto de el cliente síncrono que cierra la conexión cancelaba matando el proceso."""
    s, bitacora = _servidor(tmp_path, monkeypatch)
    try:
        pid = _pid_eco(s)
        c = http.client.HTTPConnection("127.0.0.1", s.cfg.puerto, timeout=30)
        c.request("POST", "/v1/sincrono/ocr", body=falsos.cuerpo("CORTE:30"),
                  headers={"Host": f"127.0.0.1:{s.cfg.puerto}", "Content-Type": "application/octet-stream"})
        limite = time.monotonic() + 30
        while s.gestor.resumen()["en_curso"] != 1 and time.monotonic() < limite:
            time.sleep(0.02)
        assert s.gestor.resumen()["en_curso"] == 1
        c.close()
        limite = time.monotonic() + 10
        while _contador(s, "trabajos_cancelado_total") != 1 and time.monotonic() < limite:
            time.sleep(0.05)
        assert _contador(s, "trabajos_cancelado_total") == 1
        assert _contador(s, "cancelaciones_cooperativas_total") == 1 and _contador(s, "muertes_total") == 0
        assert _pid_eco(s) == pid
        assert [d["cancelado"] for d in _bitacora(bitacora).values()] == [True]
    finally:
        s.cerrar()


def test_sin_respuesta_en_la_gracia_muere_y_la_ranura_arranca_otro(tmp_path, monkeypatch):
    """Carrera 4 con procesos de verdad: ``DORMIR`` no mira el corte (como un cuelgue nativo)."""
    s, _ = _servidor(tmp_path, monkeypatch, gracia_cancelar=1)
    try:
        pid = _pid_eco(s)
        ident = _encolar(s, "DORMIR:30")
        s.esperar_estado(ident, finales=("en_curso",))
        t0 = time.monotonic()
        s.pedir("DELETE", f"/v1/trabajos/{ident}")
        assert s.esperar_estado(ident)["estado"] == "cancelado"
        assert 0.9 < time.monotonic() - t0 < 6.0
        assert _contador(s, "muertes_total") == 1 and _contador(s, "cancelaciones_cooperativas_total") == 0
        assert _pid_eco(s) != pid
    finally:
        s.cerrar()


def test_aviso_tardio_no_corta_el_trabajo_siguiente_del_mismo_proceso(tmp_path, monkeypatch):
    """Carrera 1 con procesos de verdad: el aviso de N llega (por su canal) cuando N ya terminó; N+1, en el mismo
    proceso, corre entero. Con una bandera de proceso (un ``Event`` que queda levantado) N+1 salía cortado."""
    s, bitacora = _servidor(tmp_path, monkeypatch)
    try:
        n = _encolar(s, "CORTE:0.2")
        assert s.esperar_estado(n)["estado"] == "terminado"
        s.gestor._ranuras[0].avisos.send_bytes(n.encode("ascii"))     # el aviso tardío de N
        time.sleep(0.3)
        siguiente = _encolar(s, "CORTE:0.5")
        assert s.esperar_estado(siguiente)["estado"] == "terminado"
        linea, previa = _bitacora(bitacora)[siguiente], _bitacora(bitacora)[n]
        assert linea["cancelado"] is False and linea["paginas"] == 10 and linea["pid"] == previa["pid"]
    finally:
        s.cerrar()


# ----------------------------------------------------------------- con la extensión y los modelos de verdad (lenta)

@pytest.mark.slow
def test_servicio_real_cancelar_dentro_de_la_llamada_nativa_conserva_el_trabajador(tmp_path, monkeypatch):
    """Carreras 3 y 6 con Tesela: una hoja larga leída por el motor nativo se cancela a mitad de su llamada. El trabajo
    queda cancelado (409) en menos de la gracia, el mismo proceso atiende la petición siguiente con el motor (rápida:
    sin recargar modelos), ``muertes_total`` = 0 y el presupuesto en vuelo de Tesela vuelve a 0."""
    from tests.test_seguridad_corte_motor import _hoja, _lineas_jsonl, _png_bytes, _servidor_real, _tesela

    _tesela()
    monkeypatch.setenv("LEGERE_PROPIO_TRABAJADORES", "1")
    s, contadores = _servidor_real(tmp_path, monkeypatch, plazo=120)
    try:
        chica = _png_bytes(_hoja(1240, 1754, 6))
        larga = _png_bytes(_hoja(4960, 7016, 160, columnas=3, fuente=40))
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", chica, timeout=180)
        assert st == 200, r[:300]
        st, _, r = s.pedir("POST", "/v1/trabajos?tipo=ocr", larga, timeout=180)
        assert st == 202, r[:300]
        ident = json.loads(r)["id"]
        s.esperar_estado(ident, finales=("en_curso",), plazo=60)
        time.sleep(1.5)
        t0 = time.monotonic()
        s.pedir("DELETE", f"/v1/trabajos/{ident}")
        assert s.esperar_estado(ident, plazo=60)["estado"] == "cancelado"
        corte = time.monotonic() - t0
        t0 = time.monotonic()
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", chica, timeout=180)
        siguiente = time.monotonic() - t0
        assert st == 200 and "nativa" in json.loads(r)["paginas"][0]["diagnostico"]["tiempos_ms"]
        assert corte < s.cfg.gracia_cancelar and siguiente < 2.0, (corte, siguiente)
        m = {e: _contador(s, e) for e in ("muertes_total", "cancelaciones_cooperativas_total")}
        assert m == {"muertes_total": 0, "cancelaciones_cooperativas_total": 1}, m
        antes, cancelado, despues = _lineas_jsonl(contadores)
        assert antes["pid"] == cancelado["pid"] == despues["pid"]
        assert all(x["vuelo_usado_px"] == 0 and x["vuelo_admitidas"] == 0 for x in (antes, cancelado, despues))
        assert cancelado["respaldos"] == {} and despues["respaldos"] == {}
        # cortada DENTRO de la llamada nativa (su ``Cancelacion``), no antes de llamarla
        assert cancelado["cancelado"] is True and cancelado["marca"]["corte_nativo"] is True, cancelado
        assert cancelado["marca"]["cancelado"] is True and "llamada cancelada" in cancelado["error"], cancelado
    finally:
        s.cerrar()
