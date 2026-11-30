"""Seguridad: lo que Tesela cerró en su auditoría, visto desde Legere (consumidor).

- el presupuesto del documento corta la llamada nativa en vuelo (``Pagina.ocr(plazo_ms=, cancelar=)``) sin matar
  el proceso; la página sale como marca del resultado parcial y no se relee por Python.
- «sin memoria» de Tesela es el respaldo ``memoria`` (el motor sigue), no ``pagina`` ni ``motor``.
- los topes de memoria de Linux (cgroup v2/v1 y ``RLIMIT_AS``), con archivos simulados.
- ``tesela.Cancelacion`` desde Python (lentas, con la extensión y los modelos).

Las rápidas usan motores falsos; las lentas, la extensión de verdad.
"""

from __future__ import annotations

import contextvars
import threading
import time

import numpy as np
import pytest

from legereocr import limites
from legereocr.motores import pagina_nativa as pn


# ----------------------------------------------------------------- motores falsos

class _Respuesta:
    """``PaginaNativa`` falsa para ``Legere._leer_nativa``: lanza ``exc`` (o devuelve un dict) y anota lo que recibe."""

    def __init__(self, exc: BaseException | None = None):
        self.exc, self.kw, self.llamadas, self.soltadas = exc, None, 0, 0

    def leer(self, img, limite_det, **kw):
        self.llamadas += 1
        self.kw = kw
        if self.exc is not None:
            raise self.exc
        return {"ok": True}

    def soltar_reservas(self):
        self.soltadas += 1

    def cerrar(self):
        pass


def _leer(lg, falso, presupuesto=None):
    """``lg._leer_nativa`` como lo llama una página del pool: con ``_NATIVA`` y el presupuesto del documento."""
    from legereocr.api import _NATIVA, _PRESUPUESTO_NATIVA

    def dentro():
        _NATIVA.set(True)
        if presupuesto is not None:
            _PRESUPUESTO_NATIVA.set(presupuesto)
        try:
            return lg._leer_nativa(falso, np.zeros((40, 60, 3), np.uint8), 0), _NATIVA.get()
        except BaseException as exc:      # noqa: BLE001 - se revisa en la prueba
            return exc, _NATIVA.get()
    return contextvars.copy_context().run(dentro)


@pytest.fixture
def legere(monkeypatch):
    from legereocr import Legere

    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    monkeypatch.delenv("LEGERE_MAX_SEGUNDOS", raising=False)
    with Legere() as lg:
        yield lg


# ----------------------------------------------------------------- el presupuesto corta la llamada nativa

def test_el_plazo_de_la_llamada_sale_del_presupuesto_con_su_gracia(legere):
    """Antes: la llamada nativa no tenía plazo (``LEGERE_MAX_SEGUNDOS`` solo actuaba entre páginas) y el servicio
    mataba el trabajador al vencer su plazo. Ahora cada llamada lleva lo que le queda al presupuesto, más la gracia."""
    falso = _Respuesta()
    _leer(legere, falso)
    assert falso.kw["plazo_ms"] == 0                         # sin presupuesto, sin plazo (la biblioteca de siempre)
    _leer(legere, falso, limites.PresupuestoTiempo(10))
    assert 10_900 <= falso.kw["plazo_ms"] <= 11_000          # 10 s + 10 % de gracia, menos lo transcurrido


def test_llamada_cortada_es_marca_de_parcial_y_no_va_por_python(legere):
    falso = _Respuesta(RuntimeError("página: plazo de la llamada vencido"))
    exc, _ = _leer(legere, falso, limites.PresupuestoTiempo(10))
    from legereocr.api import _CorteNativo

    assert isinstance(exc, _CorteNativo) and isinstance(exc, limites.TiempoAgotadoError)
    assert exc.marca["corte_nativo"] is True and exc.marca["limite_s"] == 10
    assert legere._respaldos_nativa == {}                     # no es un respaldo: la página no se relee
    assert legere._pagina_nat is not False                    # ni apaga el motor


def test_presupuesto_vencido_no_llega_al_motor(legere):
    from legereocr.api import _CorteNativo

    reloj = iter([0.0, 100.0, 100.0, 100.0])
    presupuesto = limites.PresupuestoTiempo(10, reloj=lambda: next(reloj))
    falso = _Respuesta()
    exc, _ = _leer(legere, falso, presupuesto)
    assert isinstance(exc, _CorteNativo) and falso.llamadas == 0


def test_cancelacion_sin_presupuesto_no_es_corte(legere):
    """Sin presupuesto, un «cancelada» solo puede venir de ``cerrar()`` (lo atiende ``_verificar_abierto``); si no, es
    un error de la página como cualquier otro: respaldo ``pagina``."""
    res, _ = _leer(legere, _Respuesta(RuntimeError("página: llamada cancelada")))
    assert res is None and legere._respaldos_nativa == {"pagina": 1}


def test_la_pagina_cortada_sale_con_tiempo_agotado(monkeypatch, tmp_path):
    """De punta a punta por ``analizar``: el presupuesto llega a los hilos del pool (``ThreadPoolExecutor`` no copia el
    contexto) y la página cortada marca el documento como parcial, que el servicio entrega con ``parcial``."""
    from PIL import Image

    from legereocr import Legere
    from legereocr import api
    from legereocr.servicio.trabajador import _con_parcial

    vistos = []

    def pagina_ocr(self, cruda, base, hotwords=None):
        presupuesto = api._PRESUPUESTO_NATIVA.get()
        vistos.append(presupuesto)
        raise api._CorteNativo(presupuesto, "plazo de la llamada vencido")

    ruta = tmp_path / "hoja.png"
    Image.new("RGB", (400, 300), "white").save(ruta)
    monkeypatch.setattr(api.Legere, "_pagina_ocr", pagina_ocr)
    monkeypatch.setattr(api.Legere, "_pagina_en_blanco", lambda self, *a: None)
    monkeypatch.delenv("LEGERE_MOTOR", raising=False)
    monkeypatch.setenv("LEGERE_MAX_SEGUNDOS", "30")
    with Legere() as lg:
        doc = lg.analizar(ruta)
    assert len(vistos) == 1 and vistos[0] is not None and vistos[0].segundos == 30
    marca = doc.paginas[0].diagnostico["tiempo_agotado"]
    assert marca["corte_nativo"] is True and marca["pagina_cortada"] == 0
    assert "TiempoAgotado" in doc.paginas[0].diagnostico["error"] or "_CorteNativo" in doc.paginas[0].diagnostico["error"]
    assert api.marca_tiempo_agotado(doc) is not None
    assert _con_parcial({}, doc.paginas) == {"parcial": True}

    vistos.clear()
    monkeypatch.delenv("LEGERE_MAX_SEGUNDOS")
    with Legere() as lg:
        lg.analizar(ruta)
    assert vistos == [None]                                  # sin presupuesto no hay nada en el contexto


# ----------------------------------------------------------------- «sin memoria» de Tesela es ``memoria``

@pytest.mark.parametrize("exc", [
    RuntimeError("página: línea 3: sin memoria para reservar 52428800 bytes"),
    RuntimeError("página: recorte: sin memoria para reservar 1048576 bytes"),
    RuntimeError("página: sin memoria: el tamaño de la reserva desborda"),
    MemoryError(),
])
def test_sin_memoria_de_tesela_es_respaldo_memoria_y_el_motor_sigue(legere, exc):
    """Antes: «página: … sin memoria …» contaba como ``pagina`` y un ``MemoryError`` como ``motor``, que APAGABA el
    motor y reciclaba el trabajador del servicio por una sola hoja grande. Ahora es ``memoria``: la página va
    por Python, el motor sigue y suelta sus búferes libres antes de que Python la lea."""
    from legereocr.servicio.trabajador import motor_nativo_apagado

    falso = _Respuesta(exc)
    legere._pagina_nat = falso
    res, sigue = _leer(legere, falso)
    assert res is None and sigue is False and legere._respaldos_nativa == {"memoria": 1}
    assert legere._pagina_nat is falso and falso.soltadas == 1
    assert motor_nativo_apagado({"legere": legere}) is False


def test_otros_errores_de_pagina_siguen_siendo_pagina(legere):
    falso = _Respuesta(RuntimeError("página: 900 cajas pasan el tope de 800 (TESELA_MAX_CAJAS)"))
    legere._pagina_nat = falso
    _leer(legere, falso)
    assert legere._respaldos_nativa == {"pagina": 1} and falso.soltadas == 0


def test_clasificadores_del_motor():
    assert pn.es_corte(RuntimeError("página: plazo de la llamada vencido"))
    assert pn.es_corte(RuntimeError("página: llamada cancelada"))
    assert not pn.es_corte(RuntimeError("página: línea 2: llamada cancelada por otra cosa"))
    assert not pn.es_corte(ValueError("página: llamada cancelada"))
    assert pn.es_sin_memoria(RuntimeError("página: línea 0: sin memoria para reservar 8 bytes"))
    assert pn.es_sin_memoria(MemoryError())
    assert not pn.es_sin_memoria(RuntimeError("página: pánico en la página"))
    panico = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})
    assert not pn.es_sin_memoria(panico("sin memoria para reservar 8 bytes"))


# ----------------------------------------------------------------- PaginaNativa: plazo, cancelación y cierre

class _Cancelacion:
    """Como ``tesela.Cancelacion``."""

    def __init__(self):
        self._bandera = threading.Event()

    def cancelar(self):
        self._bandera.set()

    @property
    def cancelada(self):
        return self._bandera.is_set()


class _PaginaFalsa:
    """``tesela.Pagina`` falsa: la llamada dura hasta que se cancela o vence su plazo (como una hoja enorme)."""

    def __init__(self):
        self.kw, self.dentro, self.liberada = None, threading.Event(), 0

    def ocr(self, img, **kw):
        self.kw = kw
        self.dentro.set()
        corte, limite = kw.get("cancelar"), time.monotonic() + (kw.get("plazo_ms") or 30_000) / 1000
        while time.monotonic() < limite:
            if corte is not None and corte.cancelada:
                raise RuntimeError("página: llamada cancelada")
            time.sleep(0.005)
        raise RuntimeError("página: plazo de la llamada vencido")

    def liberar(self):
        self.liberada += 1


def _pagina_nativa(cancelacion=_Cancelacion):
    pagina = object.__new__(pn.PaginaNativa)
    pagina._nativo, pagina._hilos, pagina._hilos_pool = _PaginaFalsa(), 4, 2
    pagina._candado, pagina._en_vuelo, pagina._cerrado = threading.Lock(), 0, False
    pagina._libre = threading.Condition(pagina._candado)
    pagina._topes, pagina._reservado, pagina._vivas = [], 0, set()
    pagina._cancelacion, pagina._liberar_memoria = cancelacion, None
    return pagina


def test_leer_pasa_plazo_y_cancelacion_y_corta_a_tiempo():
    pagina = _pagina_nativa()
    t0 = time.monotonic()
    with pytest.raises(RuntimeError) as info:
        pagina.leer(np.zeros((8, 8, 3), np.uint8), 0, plazo_ms=150)
    assert pn.es_corte(info.value) and time.monotonic() - t0 < 2.0
    assert pagina._nativo.kw["plazo_ms"] == 150 and isinstance(pagina._nativo.kw["cancelar"], _Cancelacion)
    assert pagina._en_vuelo == 0 and pagina._vivas == set()


def test_extension_sin_corte_no_recibe_plazo():
    """Una ``tesela`` anterior a no conoce ``plazo_ms`` ni ``cancelar``: pasarlos sería un ``TypeError`` que
    apagaría el motor. Sin ``Cancelacion`` en el módulo, la llamada va como antes (el respaldo es el plazo duro)."""
    pagina = _pagina_nativa(cancelacion=None)

    def ocr(img, **kw):
        assert "plazo_ms" not in kw and "cancelar" not in kw
        return {"ok": True}
    pagina._nativo.ocr = ocr
    assert pagina.leer(np.zeros((8, 8, 3), np.uint8), 0, plazo_ms=150) == {"ok": True}
    assert not pagina.cortable


def test_cerrar_corta_las_llamadas_en_vuelo():
    """Antes: ``cerrar()`` con una página nativa en vuelo esperaba a que terminara (una hoja enorme: segundos). Ahora
    la cancela: la llamada termina en su siguiente línea."""
    pagina = _pagina_nativa()
    salida = []

    def correr():
        try:
            salida.append(pagina.leer(np.zeros((8, 8, 3), np.uint8), 0))
        except RuntimeError as exc:
            salida.append(exc)
    hilo = threading.Thread(target=correr, daemon=True)
    hilo.start()
    assert pagina._nativo.dentro.wait(10)
    t0 = time.monotonic()
    pagina.cerrar()
    hilo.join(5)
    assert not hilo.is_alive() and time.monotonic() - t0 < 1.0
    assert pn.es_corte(salida[0]) and "cancelada" in str(salida[0])
    assert pagina._nativo.liberada == 1 and pagina._vivas == set()


def test_cerrar_durante_la_espera_de_memoria_no_llama_al_motor():
    """Carrera: una llamada espera memoria y ``cerrar()`` llega mientras tanto; al despertar ya cabe. Antes de
    mover la mirada a ``_cerrado`` al principio de la espera, salía de ``_admitir`` y llamaba al motor YA cerrado, con
    una ``Cancelacion`` que ``cerrar`` nunca vería."""
    pagina = _pagina_nativa()
    lleno = threading.Event()
    lleno.set()
    pagina._topes = [("job", 1 << 30, lambda: (1 << 30) if lleno.is_set() else 0)]
    pagina._en_vuelo = 1                    # otra llamada en vuelo: la nueva espera en vez de ir por Python
    pagina._nativo.ocr = lambda img, **kw: pytest.fail("llamó al motor cerrado")
    salida = []

    def correr():
        try:
            salida.append(pagina.leer(np.zeros((8, 8, 3), np.uint8), 0))
        except RuntimeError as exc:
            salida.append(exc)
    hilo = threading.Thread(target=correr, daemon=True)
    hilo.start()
    time.sleep(0.1)
    lleno.clear()                           # ya cabría...
    pagina.cerrar()                         # ...pero la instancia se cerró antes de que despertara
    hilo.join(5)
    assert not hilo.is_alive() and "cerrada" in str(salida[0])
    assert pagina._reservado == 0 and pagina._vivas == set()


# ----------------------------------------------------------------- topes de Linux (archivos simulados)

def _escribir(base, archivos: dict):
    for ruta, texto in archivos.items():
        destino = base / ruta
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="ascii")


@pytest.fixture
def sin_rlimit(monkeypatch):
    """Un ``resource`` sin ``RLIMIT_AS`` (en Windows el módulo no existe)."""
    import sys
    import types

    falso = types.SimpleNamespace(RLIMIT_AS=9, RLIM_INFINITY=-1, getrlimit=lambda _: (-1, -1))
    monkeypatch.setitem(sys.modules, "resource", falso)
    return falso


def test_cgroup_v2_tope_del_proceso_y_uso_sin_cache_inactiva(tmp_path, sin_rlimit):
    _escribir(tmp_path, {
        "proc/cgroup": "0::/system.slice/legere.service\n",
        "cg/system.slice/legere.service/memory.max": "2147483648\n",
        "cg/system.slice/legere.service/memory.current": "1073741824\n",
        "cg/system.slice/legere.service/memory.stat": "anon 700000000\nfile 373741824\ninactive_file 268435456\n",
        "cg/system.slice/memory.max": "max\n",
    })
    topes = pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup", tmp_path / "proc/status")
    assert [(o, t) for o, t, _ in topes] == [("cgroup", 2 << 30)]
    assert topes[0][2]() == (1 << 30) - (256 << 20)          # lo cargado menos la caché inactiva


def test_cgroup_v2_el_tope_de_un_ancestro_cuenta(tmp_path, sin_rlimit):
    """El hijo sin tope (``max``) dentro de un padre con 1 GiB: el núcleo mata al pasar el del padre."""
    _escribir(tmp_path, {
        "proc/cgroup": "0::/kubepods/pod1/c1\n",
        "cg/kubepods/pod1/c1/memory.max": "max\n",
        "cg/kubepods/pod1/memory.max": "1073741824\n",
        "cg/kubepods/memory.max": "8589934592\n",
        "cg/kubepods/pod1/memory.current": "100\n",
    })
    topes = pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup", tmp_path / "proc/status")
    assert [(o, t) for o, t, _ in topes] == [("cgroup", 1 << 30), ("cgroup", 8 << 30)]
    assert topes[0][2]() == 100                              # sin memory.stat: nada que descontar


def test_cgroup_sin_tope_o_ruta_hostil_no_da_tope(tmp_path, sin_rlimit):
    _escribir(tmp_path, {"proc/cgroup": "0::/\n", "cg/memory.max": "max\n",
                         "otro/memory.max": "1048576\n", "proc/cgroup2": "0::/../otro\n"})
    assert pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup", tmp_path / "proc/status") == []
    assert pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup2", tmp_path / "proc/status") == []
    assert pn._topes_linux(tmp_path / "cg", tmp_path / "no-existe", tmp_path / "proc/status") == []


def test_cgroup_v1_y_su_sin_tope(tmp_path, sin_rlimit):
    _escribir(tmp_path, {
        "proc/cgroup": "12:pids:/docker/abc\n4:memory:/docker/abc\n0::/\n",
        "cg/memory/docker/abc/memory.limit_in_bytes": "536870912\n",
        "cg/memory/docker/abc/memory.usage_in_bytes": "300000000\n",
        "cg/memory/docker/abc/memory.stat": "cache 1\ntotal_inactive_file 100000000\n",
        "cg/memory/memory.limit_in_bytes": "9223372036854771712\n",
    })
    topes = pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup", tmp_path / "proc/status")
    assert [(o, t) for o, t, _ in topes] == [("cgroup_v1", 512 << 20)]
    assert topes[0][2]() == 200_000_000


def test_rlimit_as_mide_el_residente_y_no_la_memoria_virtual(tmp_path, sin_rlimit):
    """``VmSize`` no baja nunca; medida contra ella, tras dos hojas grandes todo iba por Python."""
    _escribir(tmp_path, {"proc/cgroup": "0::/\n",
                         "proc/status": "Name:\tpython\nVmPeak:\t 9 kB\nVmSize:\t 9000000 kB\nVmRSS:\t  2048 kB\n"})
    sin_rlimit.getrlimit = lambda _: (4 << 30, -1)
    topes = pn._topes_linux(tmp_path / "cg", tmp_path / "proc/cgroup", tmp_path / "proc/status")
    assert [(o, t) for o, t, _ in topes] == [("rlimit_as", 4 << 30)] and topes[0][2]() == 2048 * 1024
    pagina = _pagina_nativa()
    pagina._topes = topes
    pagina._nativo.ocr = lambda img, **kw: {"ok": True}
    assert pagina.leer(np.zeros((100, 100, 3), np.uint8), 0) == {"ok": True}


def test_admision_en_linux_con_el_cgroup(tmp_path, sin_rlimit, monkeypatch):
    """La admisión de con el tope del cgroup: antes, en Linux no había tope y la llamada iba al motor (en el
    contenedor, el OOM killer mataba el trabajador: 500). Ahora la que no cabe da ``SinMemoria`` y va por Python."""
    _escribir(tmp_path, {
        "proc/cgroup": "0::/\n", "cg/memory.max": str(2 << 30), "cg/memory.current": str(1 << 30),
        "cg/memory.stat": "inactive_file 0\n",
    })
    monkeypatch.setattr(pn, "RAIZ_CGROUP", tmp_path / "cg")
    monkeypatch.setattr(pn, "PROC_CGROUP", tmp_path / "proc/cgroup")
    monkeypatch.setattr(pn.sys, "platform", "linux")
    assert pn.tope_memoria_proceso() == 2 << 30
    pagina = _pagina_nativa()
    pagina._topes = pn.topes_memoria_proceso()
    pagina._nativo.ocr = lambda img, **kw: {"ok": True}
    with pytest.raises(pn.SinMemoria, match="cgroup"):
        # 360 MiB + 8 B/px x 100 Mpx sobre 1 GiB cargado: pasa el 90 % de 2 GiB (vista sin memoria propia)
        pagina.leer(np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (10_000, 10_000, 3)), 0)
    assert pagina.leer(np.zeros((100, 100, 3), np.uint8), 0) == {"ok": True}


# ----------------------------------------------------------------- con la extensión y los modelos de verdad (lentas)

def _tesela():
    pytest.importorskip("tesela")
    if not pn.disponible():
        pytest.skip("sin la extensión tesela")
    from legereocr.motores import extension_nativa

    modulo = extension_nativa.importar()
    if not hasattr(modulo, "Cancelacion"):
        pytest.skip("la extensión tesela es anterior a (sin Cancelacion)")
    from legereocr.perfiles import resolver_dir_modelos

    modelos = resolver_dir_modelos(None)
    if not all((modelos / n).is_file() for n in pn.NOMBRES.values()):
        pytest.skip("sin los modelos del motor de página")
    return modulo, modelos


def _hoja(ancho: int, alto: int, renglones: int, columnas: int = 1, fuente: int = 30) -> np.ndarray:
    """Hoja sintética BGR con ``renglones`` x ``columnas`` líneas de texto."""
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (ancho, alto), 255)
    dibujo = ImageDraw.Draw(img)
    try:
        letra = ImageFont.truetype("arial.ttf", fuente)
    except OSError:
        letra = ImageFont.load_default()
    paso_y, paso_x = (alto - 80) // renglones, (ancho - 80) // columnas
    for i in range(renglones):
        for j in range(columnas):
            dibujo.text((40 + j * paso_x, 40 + i * paso_y), f"Contrato 202600000926 renglón {i} col {j}", fill=0,
                        font=letra)
    gris = np.asarray(img)
    return np.ascontiguousarray(np.stack([gris] * 3, axis=-1))


def _vuelo_libre(modulo) -> bool:
    c = modulo.contadores()
    return c["vuelo_usado_px"] == 0 and c["vuelo_admitidas"] == 0 and c["vuelo_esperando"] == 0


@pytest.mark.slow
def test_cancelacion_de_tesela_desde_python():
    """``tesela.Cancelacion`` (Tesela) no tenía prueba de Python: estado, cancelación previa, plazo, cancelación
    desde otro hilo a mitad de una página larga; después, el presupuesto en vuelo vuelve a 0 y el motor lee igual."""
    tesela, modelos = _tesela()
    corte = tesela.Cancelacion()
    assert corte.cancelada is False
    corte.cancelar()
    corte.cancelar()                                           # idempotente
    assert corte.cancelada is True

    pagina = tesela.Pagina(str(modelos), hilos=2)
    chica, larga = _hoja(1240, 1754, 12), _hoja(2480, 3508, 70, columnas=2)
    referencia = pagina.ocr(chica, hilos=2)["textos"]
    assert len(referencia) >= 10
    with pytest.raises(RuntimeError, match="^página: llamada cancelada$"):
        pagina.ocr(chica, hilos=2, cancelar=corte)
    with pytest.raises(TypeError):
        pagina.ocr(chica, cancelar=object())

    t0 = time.perf_counter()
    entera = pagina.ocr(larga, hilos=1)
    sin_corte = time.perf_counter() - t0
    assert len(entera["textos"]) >= 100 and sin_corte > 0.6, sin_corte

    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="^página: plazo de la llamada vencido$"):
        pagina.ocr(larga, hilos=1, plazo_ms=150)
    con_plazo = time.perf_counter() - t0

    otro = tesela.Cancelacion()
    temporizador = threading.Timer(0.15, otro.cancelar)
    temporizador.start()
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="^página: llamada cancelada$"):
        pagina.ocr(larga, hilos=1, cancelar=otro)
    cancelada = time.perf_counter() - t0
    temporizador.join()
    assert con_plazo < sin_corte / 2 and cancelada < sin_corte / 2, (sin_corte, con_plazo, cancelada)
    assert _vuelo_libre(tesela)
    assert pagina.ocr(chica, hilos=2)["textos"] == referencia   # el motor sigue igual tras los cortes


@pytest.mark.slow
def test_presupuesto_corta_la_pagina_nativa_en_vuelo(monkeypatch, tmp_path):
    """De punta a punta en la biblioteca: con ``LEGERE_MAX_SEGUNDOS`` la llamada nativa de una hoja larga se corta
    (antes terminaba entera: el presupuesto solo actuaba entre páginas) y el documento sale parcial. El motor sigue
    encendido y el presupuesto en vuelo de Tesela vuelve a 0."""
    tesela, _ = _tesela()
    from PIL import Image

    from legereocr import Legere
    from legereocr.api import marca_tiempo_agotado

    ruta = tmp_path / "larga.png"
    Image.fromarray(_hoja(4960, 7016, 160, columnas=3, fuente=40)[:, :, 0]).save(ruta, dpi=(300, 300))
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    monkeypatch.setenv("LEGERE_WORKERS", "1")
    monkeypatch.setenv("LEGERE_PAGINA_HILOS", "1")
    monkeypatch.delenv("LEGERE_MAX_SEGUNDOS", raising=False)
    with Legere() as lg:
        t0 = time.perf_counter()
        entera = lg.analizar(ruta)
        sin_corte = time.perf_counter() - t0
        assert "nativa" in entera.paginas[0].diagnostico.get("tiempos_ms", {}) and len(entera.paginas[0].lineas) > 300
        monkeypatch.setenv("LEGERE_MAX_SEGUNDOS", "1")
        t0 = time.perf_counter()
        cortada = lg.analizar(ruta)
        con_corte = time.perf_counter() - t0
        marca = cortada.paginas[0].diagnostico.get("tiempo_agotado")
        assert marca and marca["corte_nativo"] is True and not cortada.paginas[0].lineas, cortada.paginas[0].diagnostico
        assert marca_tiempo_agotado(cortada) is not None
        # El presupuesto va en segundos enteros y la hoja entera tarda ~2 s con el motor actual: 1 s es más de la mitad.
        assert con_corte < sin_corte * 0.75, (sin_corte, con_corte)
        assert lg._respaldos_nativa == {} and lg._pagina_nat not in (None, False)
        assert _vuelo_libre(tesela)
        monkeypatch.delenv("LEGERE_MAX_SEGUNDOS")
        assert [ln.texto for ln in lg.analizar(ruta).paginas[0].lineas] == [ln.texto for ln in entera.paginas[0].lineas]


def _servidor_real(tmp_path, monkeypatch, iniciador: str | None = None, **pisar):
    pytest.importorskip("starlette")
    pytest.importorskip("uvicorn")
    from tests import servicio_falsos as falsos
    from tests.test_servicio import Servidor

    contadores = tmp_path / "contadores.jsonl"
    monkeypatch.setenv("LEGERE_MOTOR", "pagina")
    monkeypatch.setenv("LEGERE_PRUEBA_CONTADORES", str(contadores))
    s = Servidor(tmp_path / "srv", falso=False, procesador=f"{falsos.__name__}:procesar_con_contadores",
                 iniciador=iniciador or "legereocr.servicio.trabajador:iniciar", trabajadores=1, tasa=0,
                 precalentar=True, **pisar)
    return s, contadores


def _lineas_jsonl(ruta):
    import json

    return [json.loads(x) for x in ruta.read_text(encoding="utf-8").splitlines() if x.strip()]


def _muertes(s) -> int:
    for linea in s.pedir("GET", "/metricas")[2].decode().splitlines():
        if 'evento="muertes_total"' in linea:
            return int(linea.rsplit(" ", 1)[1])
    return 0


def _png_bytes(bgr: np.ndarray) -> bytes:
    import io

    from PIL import Image

    salida = io.BytesIO()
    Image.fromarray(bgr[:, :, 0]).save(salida, format="PNG", dpi=(300, 300))
    return salida.getvalue()


@pytest.mark.slow
def test_servicio_el_presupuesto_corta_la_llamada_nativa_y_el_trabajador_sigue(tmp_path, monkeypatch):
    """En el servicio. Antes: una página nativa que no terminaba dentro del plazo se llevaba el proceso (504 y
    trabajador nuevo: cargar modelos otra vez). Ahora el presupuesto (80 % del plazo, más la gracia) corta la llamada:
    200 parcial, el mismo proceso atiende el trabajo siguiente, el presupuesto en vuelo de Tesela queda en 0 y la
    memoria vuelve a la de antes."""
    import json

    _tesela()
    monkeypatch.setenv("LEGERE_MAX_SEGUNDOS", "1")
    monkeypatch.setenv("LEGERE_PROPIO_TRABAJADORES", "1")
    s, contadores = _servidor_real(tmp_path, monkeypatch, plazo=120)
    try:
        chica = _png_bytes(_hoja(1240, 1754, 6))
        larga = _png_bytes(_hoja(4960, 7016, 160, columnas=3, fuente=40))
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", chica, timeout=180)
        assert st == 200, r[:300]
        st, cab, r = s.pedir("POST", "/v1/sincrono/ocr", larga, timeout=180)
        assert st == 200 and cab.get("x-legere-parcial") == "1", (st, r[:300])
        diag = json.loads(r)["paginas"][0]["diagnostico"]
        assert diag["tiempo_agotado"]["corte_nativo"] is True and "plazo de la llamada vencido" in diag["error"]
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", chica, timeout=180)
        assert st == 200 and "nativa" in json.loads(r)["paginas"][0]["diagnostico"]["tiempos_ms"]
        assert _muertes(s) == 0
        antes, cortado, despues = _lineas_jsonl(contadores)
        assert antes["pid"] == cortado["pid"] == despues["pid"]
        assert all(x["vuelo_usado_px"] == 0 and x["vuelo_admitidas"] == 0 for x in (antes, cortado, despues))
        assert cortado["respaldos"] == {} and despues["respaldos"] == {}
        assert despues["privada_mb"] < antes["privada_mb"] + 600, (antes, cortado, despues)
    finally:
        s.cerrar()


@pytest.mark.slow
@pytest.mark.skipif(__import__("sys").platform != "win32", reason="tope duro por job object solo en Windows")
def test_servicio_sin_admision_tesela_sin_memoria_no_mata_al_trabajador(tmp_path, monkeypatch):
    """Bajo el tope del job object, con la admisión de Legere APAGADA (lo que no cabe lo decide Tesela). Base de
 (Tesela anterior a): el motor abortaba el proceso (500 ``trabajador_caido``). Con, la reserva que no
    cabe es «sin memoria»: Legere la clasifica ``memoria``, la hoja va por Python y el mismo trabajador sigue."""
    import json

    from tests.test_seguridad_servicio_motor import _pdf_hoja

    _tesela()
    s, contadores = _servidor_real(tmp_path, monkeypatch, iniciador="tests.servicio_falsos:iniciar_sin_admision",
                                   plazo=300, tope_mb=1500, reciclar_mb=0)
    try:
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", _pdf_hoja(12000),
                           cabeceras={"Content-Type": "application/pdf"}, timeout=300)
        assert st == 200, r[:300]
        assert len(json.loads(r)["paginas"][0]["lineas"]) >= 30
        st, _, r = s.pedir("POST", "/v1/sincrono/ocr", _png_bytes(_hoja(1240, 1754, 6)), timeout=180)
        assert st == 200 and "nativa" in json.loads(r)["paginas"][0]["diagnostico"]["tiempos_ms"]
        assert _muertes(s) == 0
        hostil, normal = _lineas_jsonl(contadores)
        assert hostil["pid"] == normal["pid"] and hostil["respaldos"] == {"memoria": 1}
        assert hostil["vuelo_usado_px"] == 0 and normal["vuelo_usado_px"] == 0
    finally:
        s.cerrar()
