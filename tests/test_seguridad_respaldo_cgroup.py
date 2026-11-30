"""el respaldo de Python de ``LEGERE_MOTOR=pagina`` bajo un tope que mata (cgroup).

En un contenedor la reserva que no cabe no falla: el núcleo mata el proceso. Antes, la página que la admisión rechazaba
seguía por Python, que carga ORT junto al motor residente: el OOM killer llegaba por el camino que debía salvarla. Aquí
el cgroup se simula con archivos (``memory.max``, ``memory.current``), sin contenedor."""
from __future__ import annotations

import contextvars
import sys
import threading

import numpy as np
import pytest

from legereocr import api
from legereocr.motores import pagina_nativa as pn
from legereocr.tipos import Transformacion

MIB = 2 ** 20
HOJA = (3200, 3200, 3)       # la página de trabajo más grande que deja LEGERE_MAX_LADO_IMG: 10 Mpx


class _Cgroup:
    """Cgroup de mentira en archivos: ``carga`` escribe ``memory.current``, como si el proceso hubiera crecido."""

    def __init__(self, base, monkeypatch, tope_mib: int, uso_mib: int, v1: bool = False):
        self.raiz = base / "cg"
        (base / "proc").mkdir()
        monkeypatch.setattr(pn.sys, "platform", "linux")
        monkeypatch.setattr(pn, "RAIZ_CGROUP", self.raiz)
        monkeypatch.setattr(pn, "PROC_CGROUP", base / "proc/cgroup")
        if v1:
            self.dir = self.raiz / "memory"
            self.dir.mkdir(parents=True)
            (base / "proc/cgroup").write_text("4:memory:/\n", encoding="ascii")
            self.actual = self.dir / "memory.usage_in_bytes"
            (self.dir / "memory.limit_in_bytes").write_text(str(tope_mib * MIB), encoding="ascii")
            (self.dir / "memory.stat").write_text("total_inactive_file 0\n", encoding="ascii")
        else:
            self.dir = self.raiz
            self.dir.mkdir(parents=True)
            (base / "proc/cgroup").write_text("0::/\n", encoding="ascii")
            self.actual = self.dir / "memory.current"
            (self.dir / "memory.max").write_text(str(tope_mib * MIB), encoding="ascii")
            (self.dir / "memory.stat").write_text("inactive_file 0\n", encoding="ascii")
        self.carga(uso_mib)

    def carga(self, uso_mib: int) -> None:
        self.actual.write_text(str(uso_mib * MIB), encoding="ascii")


@pytest.fixture()
def sin_rlimit(monkeypatch):
    if sys.platform != "win32":
        import resource
        monkeypatch.setattr(resource, "getrlimit", lambda _: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))


class _Motor:
    """``tesela.Pagina`` de mentira: anota las llamadas."""

    def __init__(self):
        self.llamadas = 0

    def ocr(self, img, **kw):
        self.llamadas += 1
        return {"ok": True}


def _nativa(topes=None, liberar=None):
    p = object.__new__(pn.PaginaNativa)
    p._nativo, p._hilos, p._hilos_pool = _Motor(), 4, 2
    p._candado, p._en_vuelo, p._cerrado = threading.Lock(), 0, False
    p._libre = threading.Condition(p._candado)
    p._topes, p._reservado, p._vivas = topes or [], 0, set()
    p._cancelacion, p._liberar_memoria = None, liberar
    return p


def _hoja():
    return np.broadcast_to(np.zeros((1, 1, 3), np.uint8), HOJA)


def _legere():
    lg = api.Legere.__new__(api.Legere)
    lg._cerrado = False
    lg._candado_nativa = threading.Lock()
    lg._respaldos_nativa = {}
    lg._pagina_nat = None
    return lg


# ----------------------------------------------------------------- la compuerta

@pytest.mark.parametrize("v1", [False, True], ids=["v2", "v1"])
def test_respaldo_que_no_cabe_es_error_de_memoria_de_la_pagina(tmp_path, monkeypatch, sin_rlimit, v1):
    """Con 1 GiB y 600 MiB en uso, ORT no cabe (pide 640 MiB + 8 B/px). Antes: ``_leer_nativa`` devolvía None y Python
    cargaba ORT hasta que el OOM killer mataba el proceso (salida 137, ``llena_9000`` en 1536 MiB)."""
    _Cgroup(tmp_path, monkeypatch, 1024, 600, v1=v1)
    p = _nativa(pn.topes_memoria_proceso())
    with pytest.raises(pn.PaginaSinMemoria, match="sin memoria para la página de 3200x3200 px") as info:
        p.admitir_respaldo(*HOJA[:2])
    assert isinstance(info.value, MemoryError)       # el servicio y ``_procesar_pagina`` ya saben qué hacer con ella
    assert (p._en_vuelo, p._reservado) == (0, 0)


def test_respaldo_que_cabe_reserva_y_la_reserva_vuelve(tmp_path, monkeypatch, sin_rlimit):
    _Cgroup(tmp_path, monkeypatch, 3072, 600)
    p = _nativa(pn.topes_memoria_proceso())
    reservado = p.admitir_respaldo(*HOJA[:2])
    assert reservado == pn.memoria_respaldo(*HOJA[:2]) and (p._en_vuelo, p._reservado) == (1, reservado)
    p.soltar_respaldo(reservado)
    assert (p._en_vuelo, p._reservado) == (0, 0)


def test_sin_cgroup_el_respaldo_no_cambia(tmp_path, monkeypatch, sin_rlimit):
    """Windows (``job``), ``RLIMIT_AS`` y sin tope: la reserva que no cabe falla y se atrapa, no hay nada que evitar.
    Esta es la garantía de que allí el camino es el de siempre, aunque el tope esté a punto de pasarse."""
    for topes in ([], [("job", 1 * MIB, lambda: 10 * MIB)], [("rlimit_as", 1 * MIB, lambda: 10 * MIB)]):
        p = _nativa(topes)
        assert p.admitir_respaldo(*HOJA[:2]) == 0 and (p._en_vuelo, p._reservado) == (0, 0)


def test_antes_de_rendirse_suelta_y_vuelve_a_medir(tmp_path, monkeypatch, sin_rlimit):
    """El caso real: en 1536 MiB el nivel 2 de una hoja de 81 Mpx se rechazaba con los pools del motor y las arenas de
    glibc contados como uso (1042 MiB), y esa desviación a Python era la que mataba. Soltados, cabe en el motor."""
    cg = _Cgroup(tmp_path, monkeypatch, 1536, 1042)
    p = _nativa(pn.topes_memoria_proceso(), liberar=lambda: cg.carga(700))
    assert p.leer(_hoja(), 0) == {"ok": True}
    assert p._nativo.llamadas == 1


def test_soltar_no_alcanza_y_sigue_siendo_sin_memoria(tmp_path, monkeypatch, sin_rlimit):
    liberadas = []
    _Cgroup(tmp_path, monkeypatch, 1024, 800)
    p = _nativa(pn.topes_memoria_proceso(), liberar=lambda: liberadas.append(1))
    with pytest.raises(pn.SinMemoria, match="cgroup"):
        p.leer(_hoja(), 0)
    assert liberadas == [1] and p._nativo.llamadas == 0        # una sola vez: no es un bucle


def test_el_job_de_windows_no_suelta_antes_de_rendirse():
    """Windows igual byte a byte: con ``job`` la admisión se rinde como siempre, sin soltar nada."""
    liberadas = []
    p = _nativa([("job", 100 * MIB, lambda: 0)], liberar=lambda: liberadas.append(1))
    with pytest.raises(pn.SinMemoria):
        p.leer(_hoja(), 0)
    assert liberadas == []


def test_dos_paginas_rechazadas_no_ven_el_mismo_hueco(tmp_path, monkeypatch, sin_rlimit):
    """La carrera: dos páginas del pool rechazadas a la vez ven los mismos 1000 MiB libres y cargan ORT juntas. Con la
    reserva, la segunda espera a que la primera termine (y entonces mide de nuevo)."""
    _Cgroup(tmp_path, monkeypatch, 2048, 600)
    p = _nativa(pn.topes_memoria_proceso())
    primera = p.admitir_respaldo(*HOJA[:2])
    orden, entro = [], threading.Event()

    def segunda():
        reservado = p.admitir_respaldo(*HOJA[:2])
        orden.append("segunda")
        entro.set()
        p.soltar_respaldo(reservado)

    hilo = threading.Thread(target=segunda, daemon=True)
    hilo.start()
    assert not entro.wait(0.3)       # no cabe con la primera reservada: espera, no pasa ni falla
    orden.append("primera suelta")
    p.soltar_respaldo(primera)
    assert entro.wait(5)
    hilo.join(5)
    assert orden == ["primera suelta", "segunda"] and (p._en_vuelo, p._reservado) == (0, 0)


def test_cerrar_durante_la_espera_del_respaldo_no_se_queda_colgado(tmp_path, monkeypatch, sin_rlimit):
    _Cgroup(tmp_path, monkeypatch, 2048, 600)
    p = _nativa(pn.topes_memoria_proceso())
    primera = p.admitir_respaldo(*HOJA[:2])
    salida = []

    def segunda():
        try:
            p.admitir_respaldo(*HOJA[:2])
        except BaseException as exc:  # noqa: BLE001
            salida.append(exc)

    hilo = threading.Thread(target=segunda, daemon=True)
    hilo.start()
    with p._candado:
        p._cerrado = True
        p._libre.notify_all()
    hilo.join(5)
    assert not hilo.is_alive() and isinstance(salida[0], RuntimeError)
    p.soltar_respaldo(primera)


# ----------------------------------------------------------------- en ``Legere``

class _NativaFalsa:
    def __init__(self, cabe: bool):
        self.cabe, self.soltadas = cabe, []

    def leer(self, img, limite_det, **kw):
        raise pn.SinMemoria("no cabe")

    def admitir_respaldo(self, alto, ancho):
        if not self.cabe:
            raise pn.PaginaSinMemoria("sin memoria para la página")
        return 700 * MIB

    def soltar_respaldo(self, n):
        self.soltadas.append(n)


def _en_contexto(funcion):
    """Cada página corre con sus ContextVar: las pruebas no dejan estado en el hilo de pytest."""
    return contextvars.copy_context().run(funcion)


def test_leer_nativa_sin_respaldo_posible_no_devuelve_none():
    """``None`` significaría «sigue por Python»: la página sube la excepción, el motor sigue y queda en la cuenta."""
    lg, falsa = _legere(), _NativaFalsa(cabe=False)

    def correr():
        api._NATIVA.set(True)
        with pytest.raises(pn.PaginaSinMemoria):
            lg._leer_nativa(falsa, np.zeros((40, 60, 3), np.uint8), 0)
        return api._NATIVA.get(), api._RESERVA_ORT.get()

    assert _en_contexto(correr) == (True, None)
    assert lg._respaldos_nativa == {"memoria_sin_respaldo": 1}


def test_leer_nativa_con_respaldo_reserva_para_toda_la_pagina():
    lg, falsa = _legere(), _NativaFalsa(cabe=True)

    def correr():
        api._NATIVA.set(True)
        res = lg._leer_nativa(falsa, np.zeros((40, 60, 3), np.uint8), 0)
        return res, api._NATIVA.get(), api._RESERVA_ORT.get()

    assert _en_contexto(correr) == (None, False, (falsa, 700 * MIB))
    assert lg._respaldos_nativa == {"memoria": 1}


def test_sin_admitir_respaldo_el_camino_es_el_de_siempre():
    """Un motor sin la compuerta (las ``PaginaNativa`` falsas de otras pruebas) sigue por Python como antes."""
    class Vieja:
        def leer(self, img, limite_det, **kw):
            raise pn.SinMemoria("no cabe")

    lg = _legere()
    assert _en_contexto(lambda: lg._leer_nativa(Vieja(), np.zeros((40, 60, 3), np.uint8), 0)) is None
    assert lg._respaldos_nativa == {"memoria": 1}


def test_reintento_que_no_cabe_conserva_la_lectura_anterior(monkeypatch):
    """El hallazgo de fondo de la hoja de 81 Mpx se leía bien en el nivel 1 y al proceso lo mataba el nivel 2. El
    reintento que no cabe da una lectura vacía, que pierde contra cualquiera; el texto no se tira."""
    lg = _legere()

    def falla(*_a, **_k):
        raise pn.PaginaSinMemoria("sin memoria para la página")

    monkeypatch.setattr(api.Legere, "_ocr_nucleo", falla, raising=True)
    vacio = lg._ocr_opcional(np.zeros((4, 4, 3), np.uint8), 0)
    assert vacio.sin_memoria and vacio.todas == [] and vacio.n_buenas == 0
    primera = api._IntentoOcr(todas=[], n_dudosas=0, n_volteadas=0, reocr={}, limite_det=0,
                              resumen={"confianza_media": 0.4})
    assert not api._gana_nivel2(vacio, primera)


def test_paso_opcional_de_ort_se_omite_si_no_cabe():
    lg = _legere()
    lg._pagina_nat = _NativaFalsa(cabe=False)
    assert _en_contexto(lambda: lg._cabe_ort(np.zeros((40, 60, 3), np.uint8))) is False
    lg._pagina_nat = _NativaFalsa(cabe=True)
    assert _en_contexto(lambda: lg._cabe_ort(np.zeros((40, 60, 3), np.uint8))) is True
    lg._pagina_nat = None                  # sin motor residente no hay nada que proteger
    assert _en_contexto(lambda: lg._cabe_ort(np.zeros((40, 60, 3), np.uint8))) is True


class _Cruda:
    indice, dpi_efectivo, ancho_pt, alto_pt, escala_carga = 3, 300, 595.0, 842.0, 1.0
    texto_nativo = None

    def liberar_imagen(self):
        pass


@pytest.mark.parametrize("cabe", [True, False], ids=["reservada", "sin_reserva"])
def test_procesar_pagina_error_limpio_y_suelta_la_reserva(monkeypatch, cabe):
    """La página que no cabe sale como página con ``diagnostico["error"]`` (los consumidores ya saben saltarla) y la
    reserva vuelve aunque la lectura reviente: si no, la página siguiente esperaría para siempre."""
    lg = _legere()
    lg._precargar_sesiones = lambda: None
    lg._pagina_en_blanco = lambda *a: None
    falsa = _NativaFalsa(cabe=cabe)

    def pagina_ocr(cruda, base, hotwords):
        if cabe:
            api._RESERVA_ORT.set((falsa, 700 * MIB))
        raise pn.PaginaSinMemoria("sin memoria para la página de 3200x3200 px: la llamada pediría unos 717 MiB")

    lg._pagina_ocr = pagina_ocr
    pagina = _en_contexto(lambda: lg._procesar_pagina(_Cruda()))
    assert pagina.indice == 3 and pagina.lineas == []
    assert pagina.diagnostico["error"].startswith("PaginaSinMemoria: sin memoria para la página de 3200x3200 px")
    assert isinstance(pagina.transformacion, Transformacion)
    assert falsa.soltadas == ([700 * MIB] if cabe else [])


def test_la_relectura_de_la_deconvolucion_no_espera_por_su_propia_reserva(tmp_path, monkeypatch, sin_rlimit):
    """La deconvolución reserva ORT y su relectura va al motor. La reserva cuenta como en vuelo: si no se suelta antes,
    ``_admitir`` espera por sí misma, para siempre. Aquí con un cgroup donde motor y reserva no caben juntos."""
    _Cgroup(tmp_path, monkeypatch, 2048, 700)
    p = _nativa(pn.topes_memoria_proceso())
    lg = _legere()
    lg._pagina_nat = p

    def correr():
        api._NATIVA.set(True)
        assert lg._cabe_ort(np.zeros(HOJA, np.uint8)) and p._reservado
        lg._soltar_ort()
        return p.leer(_hoja(), 0)

    salida = []
    hilo = threading.Thread(target=lambda: salida.append(_en_contexto(correr)), daemon=True)
    hilo.start()
    hilo.join(5)
    assert not hilo.is_alive() and salida == [{"ok": True}] and (p._en_vuelo, p._reservado) == (0, 0)


def test_reserva_no_se_pisa_entre_pasos_de_una_pagina():
    """Dos pasos que piden ORT en la misma página reservan una vez: la segunda vez esperaría por sí misma."""
    lg = _legere()
    llamadas = []

    class Cuenta(_NativaFalsa):
        def admitir_respaldo(self, alto, ancho):
            llamadas.append((alto, ancho))
            return 700 * MIB

    falsa = Cuenta(cabe=True)

    def correr():
        lg._reservar_ort(falsa, 40, 60)
        lg._reservar_ort(falsa, 40, 60)

    _en_contexto(correr)
    assert llamadas == [(40, 60)]


# ----------------------------------------------------------------- la entrada: antes de decodificar o renderizar

def _png(tmp_path, lado=64):
    import cv2
    ruta = tmp_path / "hoja.png"
    assert cv2.imwrite(str(ruta), np.full((lado, lado, 3), 255, np.uint8))
    return ruta


def test_imagen_que_no_cabe_se_rechaza_sin_decodificar(tmp_path, monkeypatch, sin_rlimit):
    """La admisión del motor mira cuando la imagen ya está en memoria: en un cgroup, decodificarla ya puede matar."""
    from legereocr import limites
    from legereocr.ingesta import imagenes

    ruta = _png(tmp_path)
    cg = _Cgroup(tmp_path, monkeypatch, 1024, 922)        # ya pasó del 90 %: ni 12 KiB de matriz caben
    with pytest.raises(limites.MemoriaInsuficienteError, match=r"sin memoria.*\(cgroup\)") as info:
        imagenes.leer_imagen(ruta)
    assert isinstance(info.value, MemoryError) and isinstance(info.value, limites.SeguridadError)
    cg.carga(100)
    assert imagenes.leer_imagen(ruta).shape == (64, 64, 3)


def test_sin_cgroup_la_entrada_no_mira_la_memoria(tmp_path, monkeypatch):
    """En Windows ni se abre la medida: mismo camino, mismos bytes. ``job`` y ``RLIMIT_AS`` tampoco rechazan aquí."""
    from legereocr import limites

    llamadas = []
    monkeypatch.setattr(pn, "topes_memoria_proceso", lambda: llamadas.append(1) or [])
    monkeypatch.setattr(limites.sys, "platform", "win32")
    limites.verificar_memoria(1 << 50)
    assert llamadas == []
    monkeypatch.setattr(limites.sys, "platform", "linux")
    monkeypatch.setattr(pn, "topes_memoria_proceso", lambda: [("rlimit_as", 1, lambda: 10), ("job", 1, lambda: 10)])
    limites.verificar_memoria(1 << 50)


def test_el_servicio_responde_memoria_y_no_limite_superado():
    from legereocr import limites
    from legereocr.servicio.trabajador import error_publico

    assert error_publico(limites.MemoriaInsuficienteError("imagen: sin memoria"))["codigo"] == "memoria"
    assert error_publico(pn.PaginaSinMemoria("sin memoria"))["http"] == 507
    assert error_publico(limites.SeguridadError("bomba"))["codigo"] == "limite_superado"     # lo demás no cambia


def test_la_entrada_estima_el_pico_medido_de_la_imagen(tmp_path, monkeypatch):
    """Medido en contenedor: 6 B/px sobre la base (230 MiB con 40 Mpx, 462 con 81). Con 3, una hoja de 144 Mpx pasaba la
    compuerta en 1 GiB (489 + 412 de 921 MiB) y el núcleo mataba el proceso al llegar a 1313."""
    from legereocr import limites
    from legereocr.ingesta import imagenes

    pedidos = []
    monkeypatch.setattr(limites, "verificar_memoria", lambda necesita, **_: pedidos.append(necesita))
    imagenes.leer_imagen(_png(tmp_path))
    assert pedidos == [6 * 64 * 64]
