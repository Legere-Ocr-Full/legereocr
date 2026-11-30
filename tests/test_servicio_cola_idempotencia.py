"""Cola del servicio: clave de idempotencia y tope de trabajos guardados (oct-2026).

Deterministas: el gestor sin trabajadores (los trabajos quedan en cola hasta que la prueba los termina) y barreras
para forzar el peor orden. Las de HTTP usan uvicorn real con el trabajador falso y dos direcciones de origen
distintas (127.0.0.2 y 127.0.0.3) para dos clientes.
"""

from __future__ import annotations

import http.client
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")

from legereocr.servicio.cola import ClaveReusada, Gestor, Trabajo, _error_valido, _resultado_valido  # noqa: E402
from legereocr.servicio.config import ConfigError, Configuracion  # noqa: E402
from tests import servicio_falsos as falsos  # noqa: E402
from tests.test_servicio import Servidor  # noqa: E402

PROC = f"{falsos.__name__}:procesar"
INI = f"{falsos.__name__}:iniciar"


@pytest.fixture
def hacer_gestor(tmp_path):
    hechos = []

    def hacer(**pisar):
        g = Gestor(Configuracion(tmp=str(tmp_path), **pisar), procesador=PROC, iniciador=INI)
        g._admite = True   # sin ranuras: nada se toma de la cola salvo que la prueba lo haga
        hechos.append(g)
        return g
    yield hacer
    for g in hechos:
        shutil.rmtree(g.raiz, ignore_errors=True)


def _nuevo(g: Gestor, cliente="A", sincrono=False) -> Trabajo:
    ident, carpeta = g.nueva_carpeta()
    return Trabajo(id=ident, tipo="ocr", params={}, dir=carpeta, entrada=carpeta / "entrada.png",
                   cliente=cliente, sincrono=sincrono)


def _encolar(g: Gestor, t: Trabajo, idem=None) -> list[Trabajo]:
    with g.reservar(1, 10) as r:
        return r.confirmar([t], idem)


def _tomar(g: Gestor, t: Trabajo) -> None:
    """Lo que hace una ranura al tomarlo (en_cola -> en_curso)."""
    with g._cond:
        g._cola.remove(t)
        t.estado = "en_curso"


def _terminar(g: Gestor, t: Trabajo) -> None:
    if t.estado == "en_cola":
        _tomar(g, t)
    g._terminar(t, "fallido", error={"codigo": "entrada_invalida", "http": 422, "mensaje": "x"})


def _idem(cliente="A", clave="k1", huella="h1"):
    return (cliente, clave), huella


# ----------------------------------------------------------------- idempotencia (gestor)

def test_reintentos_concurrentes_con_la_misma_clave_crean_un_solo_trabajo(hacer_gestor):
    """16 peticiones con la misma clave terminan de subir a la vez (todas con su reserva tomada) y confirman juntas."""
    g = hacer_gestor()
    n = 16
    barrera = threading.Barrier(n)
    elegidos, errores = [], []

    def una():
        try:
            t = _nuevo(g)
            with g.reservar(1, 10) as r:
                barrera.wait(10)   # nadie confirma hasta que todas tienen reserva: el peor orden posible
                elegidos.append(r.confirmar([t], _idem())[0].id)
        except BaseException as exc:  # noqa: BLE001
            errores.append(exc)

    hilos = [threading.Thread(target=una) for _ in range(n)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join(30)
    assert not errores
    assert len(elegidos) == n and len(set(elegidos)) == 1          # todas reciben EL MISMO trabajo
    assert len(g._trabajos) == 1 and len(g._cola) == 1             # y se creó exactamente uno
    assert g._reservados == 0 and g._bytes_reservados == 0          # las 15 reservas sobrantes se devolvieron
    assert g.metricas.contadores["admitidos_total"] == 1
    assert g.metricas.contadores["reintentos_idempotentes_total"] == n - 1


def test_clave_reusada_con_otra_peticion_da_error_y_no_encola(hacer_gestor):
    g = hacer_gestor()
    primero = _encolar(g, _nuevo(g), _idem(huella="h1"))[0]
    with pytest.raises(ClaveReusada):
        _encolar(g, _nuevo(g), _idem(huella="otra"))
    assert list(g._trabajos) == [primero.id] and g._reservados == 0
    assert g.metricas.contadores["claves_reusadas_total"] == 1


def test_la_clave_no_cruza_clientes(hacer_gestor):
    """A y B usan la misma clave y el mismo cuerpo: cada uno recibe SU trabajo; B con otro cuerpo no recibe 422
    (un 422 le diría que otro cliente usó esa clave)."""
    g = hacer_gestor()
    de_a = _encolar(g, _nuevo(g, "A"), _idem("A"))[0]
    de_b = _encolar(g, _nuevo(g, "B"), _idem("B"))[0]
    assert de_a.id != de_b.id and de_b.cliente == "B"
    otro_b = _encolar(g, _nuevo(g, "B"), _idem("B", clave="k2", huella="distinta"))[0]
    assert otro_b.id not in (de_a.id, de_b.id)
    assert _encolar(g, _nuevo(g, "A"), _idem("A"))[0] is de_a     # A sigue recibiendo el suyo


def test_la_clave_caduca_con_su_trabajo(hacer_gestor):
    g = hacer_gestor(retencion=1)
    t = _encolar(g, _nuevo(g), _idem())[0]
    _terminar(g, t)
    assert _encolar(g, _nuevo(g), _idem())[0] is t                 # terminado y guardado: sigue valiendo
    g.olvidar(t)                                                    # DELETE de un terminado
    assert g.resumen()["claves_idempotencia"] == 0
    nuevo = _encolar(g, _nuevo(g), _idem(huella="ahora-otra"))[0]   # la clave quedó libre: ni 422 ni el viejo
    assert nuevo.id != t.id
    _terminar(g, nuevo)
    with g._cond:   # lo que hace el conserje al vencer la retención
        g._quitar_sin_candado(nuevo)
    assert g.resumen()["claves_idempotencia"] == 0 and not g._idem


def test_clave_de_un_lote_vive_mientras_quede_un_trabajo(hacer_gestor):
    g = hacer_gestor()
    trabajos = [_nuevo(g) for _ in range(3)]
    for t in trabajos:
        t.lote = "L"
    with g.reservar(3, 30) as r:
        r.confirmar(trabajos, _idem())
    for t in trabajos[:2]:
        _terminar(g, t)
        g.olvidar(t)
    assert [t.id for t in _encolar(g, _nuevo(g), _idem())] == [trabajos[2].id]
    _terminar(g, trabajos[2])
    g.olvidar(trabajos[2])
    assert not g._idem and not g._lotes


# ----------------------------------------------------------------- tope de guardados

def test_tope_por_cliente_expulsa_los_terminados_mas_viejos_y_nunca_los_activos(hacer_gestor):
    g = hacer_gestor(max_guardados_cliente=3, max_guardados=100)
    en_cola = [_encolar(g, _nuevo(g))[0] for _ in range(2)]
    en_curso = _encolar(g, _nuevo(g))[0]
    _tomar(g, en_curso)
    terminados = []
    for _ in range(6):
        t = _encolar(g, _nuevo(g))[0]
        _terminar(g, t)
        terminados.append(t)
        assert len(g._finales_cliente["A"]) <= 3
    vivos = set(g._trabajos)
    assert {t.id for t in terminados[-3:]} <= vivos                 # quedan los 3 más nuevos
    assert not {t.id for t in terminados[:3]} & vivos               # salen los 3 más viejos
    assert {t.id for t in en_cola} | {en_curso.id} <= vivos         # lo activo, intacto
    assert all(t.estado == "en_cola" for t in en_cola) and en_curso.estado == "en_curso"
    assert {t.dir for t in terminados[:3]} <= set(g._por_borrar)    # sus carpetas van al conserje
    assert g.metricas.contadores["expulsados_por_tope_total"] == 3


def test_tope_global_con_varios_clientes_y_el_sincrono_no_se_expulsa(hacer_gestor):
    g = hacer_gestor(max_guardados_cliente=50, max_guardados=5)
    sinc = _encolar(g, _nuevo(g, "S", sincrono=True))[0]
    _terminar(g, sinc)                                              # el más viejo de todos, pero síncrono
    activo = _encolar(g, _nuevo(g, "A"))[0]
    for i in range(40):                                             # ráfaga de 8 clientes
        t = _encolar(g, _nuevo(g, f"C{i % 8}"))[0]
        _terminar(g, t)
        assert len(g._finales) <= 5
    assert sinc.id in g._trabajos and activo.id in g._trabajos
    assert len(g._trabajos) == 5 + 1                                # 5 terminados (incluye el síncrono) + el activo
    assert g.metricas.contadores["expulsados_por_tope_total"] == 41 - 5


def test_rafaga_de_un_cliente_queda_acotada_en_cantidad_y_memoria(hacer_gestor):
    """Lo que medía el peor caso (lotes que fallan al instante): con tope, lo guardado no crece con la ráfaga."""
    g = hacer_gestor(max_guardados_cliente=200, max_guardados=1000)
    for _ in range(5000):
        t = _encolar(g, _nuevo(g))[0]
        _terminar(g, t)
    assert len(g._trabajos) == 200 and len(g._finales) == 200
    assert len(g._finales_cliente) == 1 and len(g._finales_cliente["A"]) == 200


def test_resultado_y_error_del_trabajador_acotados():
    """Un trabajador comprometido podía guardar hasta 1 MiB por trabajo en memoria del gestor (claves extra)."""
    grande = "x" * (1 << 20)
    r = _resultado_valido({"archivo": "r.json", "mime": "application/json", "paginas": 1, "segundos": "no",
                           "parcial": 1, "basura": grande})
    assert r == {"archivo": "r.json", "mime": "application/json", "paginas": 1}
    e = _error_valido({"codigo": grande, "mensaje": grande, "http": 422, "basura": grande})
    assert set(e) == {"codigo", "mensaje", "http"} and len(e["codigo"]) == 64 and len(e["mensaje"]) == 500


def test_topes_de_configuracion(monkeypatch):
    monkeypatch.setenv("LEGERE_SERVICIO_MAX_GUARDADOS", "123")
    monkeypatch.setenv("LEGERE_SERVICIO_MAX_GUARDADOS_CLIENTE", "45")
    cfg = Configuracion.desde_entorno()
    assert (cfg.max_guardados, cfg.max_guardados_cliente) == (123, 45)
    with pytest.raises(ConfigError):
        Configuracion(max_guardados=0).validar()


# ----------------------------------------------------------------- HTTP

@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    s = Servidor(tmp_path_factory.mktemp("idem"), trabajadores=1, cola=16, plazo=10, reciclar_trabajos=0,
                 max_cuerpo=2 * 2 ** 20, tasa=0)
    yield s
    s.cerrar()


def _pedir(srv, metodo, ruta, cuerpo=None, clave=None, origen="127.0.0.2", tipo="application/octet-stream"):
    c = http.client.HTTPConnection("127.0.0.1", srv.cfg.puerto, timeout=60, source_address=(origen, 0))
    h = {"Host": f"127.0.0.1:{srv.cfg.puerto}", "Content-Type": tipo}
    if clave is not None:
        h["Idempotency-Key"] = clave
    try:
        c.request(metodo, ruta, body=cuerpo, headers=h)
        r = c.getresponse()
        return r.status, {k.lower(): v for k, v in r.getheaders()}, json.loads(r.read() or b"{}")
    finally:
        c.close()


def test_http_reintento_misma_clave(srv):
    cuerpo = falsos.cuerpo("ECO-idem-1")
    st, h, d = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave="pedido-0001")
    assert st == 202 and "idempotent-replayed" not in h
    st2, h2, d2 = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave='"pedido-0001"')   # con comillas
    assert st2 == 202 and d2["id"] == d["id"] and h2["idempotent-replayed"] == "true"
    assert h2["location"] == f"/v1/trabajos/{d['id']}"
    st, _, e = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("ECO-otro"), clave="pedido-0001")
    assert st == 422 and e["error"]["codigo"] == "clave_reusada"
    st, _, e = _pedir(srv, "POST", "/v1/trabajos?tipo=texto", cuerpo, clave="pedido-0001")    # otros parámetros
    assert st == 422
    for mala in ("", "x" * 256, "a\tb"):
        st, _, e = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave=mala)
        assert st == 400 and e["error"]["codigo"] == "clave_invalida", mala


def test_http_reintentos_simultaneos_crean_un_trabajo(srv):
    antes = srv.gestor.metricas.contadores.get("admitidos_total", 0)
    cuerpo = falsos.cuerpo("ECO-idem-2", b"z" * 200_000)
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda _: _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave="simul-1"),
                          range(8)))
    assert all(st == 202 for st, _, _ in res)
    assert len({d["id"] for _, _, d in res}) == 1
    assert srv.gestor.metricas.contadores["admitidos_total"] - antes == 1
    assert sum("idempotent-replayed" in h for _, h, _ in res) == 7


def test_http_cliente_b_no_obtiene_el_trabajo_de_a(srv):
    cuerpo = falsos.cuerpo("ECO-idem-3")
    _, _, de_a = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave="compartida", origen="127.0.0.2")
    st, h, de_b = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", cuerpo, clave="compartida", origen="127.0.0.3")
    assert st == 202 and de_b["id"] != de_a["id"] and "idempotent-replayed" not in h
    st, _, _ = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("ECO-b"), clave="compartida",
                      origen="127.0.0.3")
    assert st == 422                 # el 422 es de B consigo mismo, no por la clave de A
    st, _, _ = _pedir(srv, "POST", "/v1/trabajos?tipo=ocr", falsos.cuerpo("ECO-c"), clave="compartida",
                      origen="127.0.0.4")
    assert st == 202                 # un tercero con la clave de A y otro cuerpo no recibe 422


def test_http_lote_con_clave(srv):
    import base64
    docs = [{"contenido": base64.b64encode(falsos.cuerpo(f"ECO-lote-{i}")).decode()} for i in range(3)]
    cuerpo = json.dumps({"tipo": "ocr", "documentos": docs}).encode()
    st, _, d = _pedir(srv, "POST", "/v1/lotes", cuerpo, clave="lote-1", tipo="application/json")
    st2, h2, d2 = _pedir(srv, "POST", "/v1/lotes", cuerpo, clave="lote-1", tipo="application/json")
    assert st == st2 == 202 and d2["lote"] == d["lote"] and h2["idempotent-replayed"] == "true"
    assert [t["id"] for t in d2["trabajos"]] == [t["id"] for t in d["trabajos"]]
    otro = json.dumps({"tipo": "ocr", "documentos": docs[:2]}).encode()
    st, _, e = _pedir(srv, "POST", "/v1/lotes", otro, clave="lote-1", tipo="application/json")
    assert st == 422 and e["error"]["codigo"] == "clave_reusada"
