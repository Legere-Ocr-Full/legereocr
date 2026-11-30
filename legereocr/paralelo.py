"""Pool de hilos por página (PoolPaginas): mapeo en orden de entrada con backpressure por RAM.

Hilos y no procesos: ``InferenceSession.run()`` libera el GIL y las sesiones
ORT son thread-safe, así que un pool de hilos comparte una sola copia de cada modelo.

Diseño de ``mapear``:

- Ventana deslizante de futures sobre un ``ThreadPoolExecutor``: a lo sumo ``workers``
  trabajos en vuelo, y el iterable de entrada se consume de forma perezosa (importa
  cuando los items son páginas renderizadas lazy: solo se materializan al entrar).
- Resultados SIEMPRE en el orden de entrada.
- El resultado listo se entrega (yield) ANTES de admitir el siguiente trabajo: si la
  RAM escasea, entregar primero permite al consumidor liberar memoria, mientras que
  retener el resultado durante la espera de backpressure la retendría justo cuando
  más falta hace.
- Backpressure: antes de lanzar cada trabajo se sondea ``hardware.ram_disponible_mb``;
  por debajo del mínimo se espera (con aviso) hasta recuperar RAM o agotar el timeout.
  Tras el timeout se continúa igualmente — el backpressure retrasa, nunca descarta ni
  bloquea para siempre (la RAM puede estar consumida por procesos ajenos).
- Excepciones: se capturan POR ITEM y el objeto excepción se produce en su posición;
  el llamador decide qué hacer y el resto de páginas no se pierde.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from legereocr import hardware

_log = logging.getLogger("legereocr.paralelo")

class _HilosCv2:
    """Hilos de OpenCV según las páginas en vuelo: UNA sola página usa ``solo`` hilos; con más, ``cv2.setNumThreads(base)``.

    OpenCV es global del proceso. Con una página suelta los núcleos grandes (warpAffine, resize) no compiten con otros
    workers, así que más hilos bajan el reloj sin quitarle nada a nadie; la salida de cv2 no depende del número de hilos.
    """

    def __init__(self) -> None:
        self._candado = threading.Lock()
        self._en_vuelo = 0

    def entrar(self, solo: int, base: int) -> None:
        with self._candado:
            self._en_vuelo += 1
            _cv2().setNumThreads(solo if self._en_vuelo == 1 else base)

    def salir(self, solo: int, base: int) -> None:
        with self._candado:
            self._en_vuelo -= 1
            _cv2().setNumThreads(solo if self._en_vuelo == 1 else base)


def _cv2():
    import cv2
    return cv2


_HILOS_CV2 = _HilosCv2()
_AGOTADO = object()  # centinela: el iterable de entrada se quedó sin items


class _Hecho:
    """Resultado ya calculado de un item sin plaza en la ventana (marcador), en su posición."""
    __slots__ = ("valor",)

    def __init__(self, valor: Any) -> None:
        self.valor = valor


def _envolver(fn: Callable[[Any], Any], item: Any) -> Any:
    """Ejecuta fn(item) capturando la excepción como valor (Exception, no BaseException:
    KeyboardInterrupt y similares sí deben tumbar el pool)."""
    try:
        return fn(item)
    except Exception as exc:
        return exc


_FRACCION_TOPE_MINIMO = 0.4     # el mínimo de RAM libre nunca pasa de esta fracción del tope que mata


def _tope_que_mata_mb() -> int:
    """Menor tope de memoria del proceso que MATA (cgroup) en MiB; 0 si no hay (host, Windows, ``RLIMIT_AS``)."""
    try:
        from legereocr.motores.pagina_nativa import TOPES_QUE_MATAN, topes_memoria_proceso
        topes = [t for origen, t, _ in topes_memoria_proceso() if origen in TOPES_QUE_MATAN]
    except Exception:                                   # noqa: BLE001 - medir el tope nunca debe tumbar la página
        return 0
    return (min(topes) >> 20) if topes else 0


class PoolPaginas:
    """Pool de hilos para procesar páginas en paralelo conservando el orden de entrada.

    ``ram_minima_mb``: umbral de backpressure (no admitir trabajo nuevo por debajo).
    ``espera_ram_max_s``: tope de espera por RAM antes de continuar igualmente.
    ``intervalo_sondeo_s``: cadencia del sondeo de RAM durante la espera.
    """

    def __init__(self, workers: int, ram_minima_mb: int = 1200,
                 espera_ram_max_s: float = 30.0, intervalo_sondeo_s: float = 0.25):
        if workers < 1:
            raise ValueError(f"workers debe ser >= 1, no {workers!r}")
        self.workers = int(workers)
        self.cv2_hilos_solo = 0     # > 0: hilos de cv2 con UNA sola página en vuelo (ver _HilosCv2)
        self.cv2_hilos_base = 1     # hilos de cv2 con varias páginas en vuelo (el del perfil)
        self.ram_minima_mb = ram_minima_mb
        self.espera_ram_max_s = espera_ram_max_s
        self.intervalo_sondeo_s = intervalo_sondeo_s

    def _esperar_ram(self, en_vuelo: int = 1) -> None:
        """Bloquea mientras la RAM disponible esté bajo el mínimo (con timeout y aviso).

        Bajo un tope que mata, con ``en_vuelo`` == 0 no espera: nadie de este pool va a soltar memoria."""
        minimo = self.ram_minima_mb
        if minimo > 0:
            tope = _tope_que_mata_mb()
            if tope > 0:
                if en_vuelo <= 0:
                    return
                minimo = min(minimo, int(_FRACCION_TOPE_MINIMO * tope))
        disponible = hardware.ram_disponible_mb()
        if disponible >= minimo:
            return
        _log.warning("backpressure: %d MB libres < %d MB; se espera antes de admitir "
                     "más páginas", disponible, minimo)
        inicio = time.monotonic()
        while True:
            time.sleep(self.intervalo_sondeo_s)
            disponible = hardware.ram_disponible_mb()
            if disponible >= minimo:
                _log.info("backpressure: RAM recuperada (%d MB) tras %.1f s",
                          disponible, time.monotonic() - inicio)
                return
            if time.monotonic() - inicio >= self.espera_ram_max_s:
                _log.warning("backpressure: sigue baja (%d MB) tras %.0f s; se continúa "
                             "igualmente", disponible, self.espera_ram_max_s)
                return

    def mapear(self, items: Iterable[Any], fn: Callable[[Any], Any],
               sin_plaza: Callable[[Any], bool] | None = None) -> Iterator[Any]:
        """Aplica ``fn`` a cada item con ``workers`` hilos; produce resultados en orden.

        Si ``fn`` lanza para un item, en su posición se produce el objeto excepción
        (instancia de ``Exception``) en lugar del resultado; las demás posiciones no
        se ven afectadas. Si el ITERABLE de entrada lanza al avanzar, esa excepción
        sí se propaga (es un fallo de la fuente, no de una página).

        ``sin_plaza(item)`` verdadero: el item es un marcador barato (p. ej. el fin de un
        archivo del lote) y ``fn`` corre en el hilo del llamador sin ocupar plaza de la
        ventana. Sin esto, con imágenes sueltas la ventana alternaba página y marcador y
        solo la mitad de los workers trabajaba (2 workers: una página en vuelo).
        """
        iterador = iter(items)
        if self.cv2_hilos_solo > 0:
            solo, base, fn_interna = self.cv2_hilos_solo, self.cv2_hilos_base, fn

            def fn(item):                                   # noqa: F811 - envuelve la función original
                _HILOS_CV2.entrar(solo, base)
                try:
                    return fn_interna(item)
                finally:
                    _HILOS_CV2.salir(solo, base)
        pool = ThreadPoolExecutor(max_workers=self.workers,
                                  thread_name_prefix="legere-pagina")
        esperar = True
        tope_ventana = 2 * self.workers + 2     # cota de marcadores retenidos (lotes de archivos que fallan)
        try:
            ventana: deque[Future | _Hecho] = deque()
            en_vuelo = 0
            agotado = False

            def llenar() -> None:
                nonlocal en_vuelo, agotado
                while not agotado and en_vuelo < self.workers and len(ventana) < tope_ventana:
                    item = next(iterador, _AGOTADO)
                    if item is _AGOTADO:
                        agotado = True
                    elif sin_plaza is not None and sin_plaza(item):
                        ventana.append(_Hecho(_envolver(fn, item)))
                    else:
                        self._esperar_ram(en_vuelo)
                        ventana.append(pool.submit(_envolver, fn, item))
                        en_vuelo += 1

            llenar()
            while ventana:
                cabeza = ventana.popleft()
                if isinstance(cabeza, _Hecho):
                    yield cabeza.valor
                else:
                    resultado = cabeza.result()
                    en_vuelo -= 1
                    yield resultado
                llenar()
        except GeneratorExit:
            # Abandono del generador: su cierre puede llegar desde el gc, en
            # cualquier hilo (también uno de este pool) y con candados tomados
            # que una página en vuelo necesita. Esperarla ahí cuelga el proceso:
            # se cancela lo no iniciado y lo que ya corre termina solo.
            esperar = False
            raise
        finally:
            pool.shutdown(wait=esperar, cancel_futures=True)


# ----------------------------------------------------------------------------------------------------------------
# Tareas de UNA página repartidas entre el hilo que llama y ayudantes (lotes del reconocedor)
# ----------------------------------------------------------------------------------------------------------------
_cerrojo_ayuda = threading.Lock()
_ayudantes_activos = 0
_pool_ayuda: ThreadPoolExecutor | None = None
_MAX_AYUDANTES = 8


def _pool_de_ayuda() -> ThreadPoolExecutor:
    global _pool_ayuda
    with _cerrojo_ayuda:
        if _pool_ayuda is None:
            _pool_ayuda = ThreadPoolExecutor(max_workers=_MAX_AYUDANTES,
                                             thread_name_prefix="legere-ayuda")
        return _pool_ayuda


def ejecutar_con_ayuda(tareas: list[Callable[[], Any]], concurrencia: int) -> list[Any]:
    """Corre ``tareas`` (sin argumentos) con a lo sumo ``concurrencia`` en simultáneo; resultados EN ORDEN.

    El hilo que llama siempre trabaja (progreso garantizado); los ayudantes salen de un pool propio y
    la cota ``concurrencia - 1`` es GLOBAL al proceso: con varias páginas en vuelo las plazas de ayuda se
    reparten (la página que llega tarde se queda sin ayudantes en vez de sobre-suscribir los núcleos).
    Si una tarea lanza, se corta el reparto y se propaga la primera excepción.
    """
    n = len(tareas)
    ayudantes = min(int(concurrencia) - 1, n - 1, _MAX_AYUDANTES)
    if ayudantes <= 0:
        return [t() for t in tareas]
    resultados: list[Any] = [None] * n
    cola = deque(range(n))
    errores: list[BaseException] = []

    def bombear() -> None:
        while True:
            with _cerrojo_ayuda:
                if errores or not cola:
                    return
                i = cola.popleft()
            try:
                resultados[i] = tareas[i]()
            except BaseException as exc:      # se propaga al llamador
                with _cerrojo_ayuda:
                    errores.append(exc)
                return

    def ayudante() -> None:
        global _ayudantes_activos
        with _cerrojo_ayuda:
            if _ayudantes_activos >= int(concurrencia) - 1 or not cola:
                return
            _ayudantes_activos += 1
        try:
            bombear()
        finally:
            with _cerrojo_ayuda:
                _ayudantes_activos -= 1

    pool = _pool_de_ayuda()
    futuros: list = []
    try:
        for _ in range(ayudantes):
            futuros.append(pool.submit(ayudante))
        bombear()
    finally:
        # Un KeyboardInterrupt del hilo que llama FUERA de una tarea (entre los submit y bombear, o en la
        # sección del candado) no se captura en ``bombear``: sin vaciar la cola, el ayudante seguía corriendo
        # todos los lotes de la página después de que la llamada ya había lanzado.
        with _cerrojo_ayuda:
            cola.clear()
        for f in futuros:
            if not f.cancel():
                f.result()
    if errores:
        raise errores[0]
    return resultados
