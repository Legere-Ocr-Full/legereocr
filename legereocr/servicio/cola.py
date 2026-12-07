"""Cola acotada de trabajos y pool de procesos trabajadores.

Carreras que este módulo evita (cada una con su prueba en ``tests/test_servicio.py``):

- **Admisión:** contar y encolar ocurre bajo el mismo candado, con reserva previa a la
  subida: N clientes simultáneos nunca pasan de ``cola + trabajadores`` trabajos activos.
- **Cancelar contra terminar:** el estado final se escribe una sola vez, bajo candado; una
  cancelación pedida antes de que llegue el resultado gana y el resultado se descarta.
- **Plazo y cancelación en curso:** los decide el hilo de la ranura, el único que habla con
  su proceso. El plazo mata el proceso y arranca otro (un hilo no se puede interrumpir; un proceso sí).
  Cancelar en curso primero AVISA al proceso por su canal propio, con el id del trabajo: si responde
  dentro de ``gracia_cancelar`` el trabajo queda ``cancelado`` y el proceso sigue (sin recargar modelos); si no,
  se mata como antes. El aviso lleva el id: uno tardío no corta el trabajo siguiente del mismo proceso.
- **Leer contra caducar:** la descarga abre el resultado ANTES de responder (``app._archivo``): en POSIX el
  descriptor sigue sirviendo aunque se borre y en Windows el borrado falla y el conserje lo reintenta.
- **Reintento con la misma clave:** la clave de idempotencia se busca y se registra en ``_confirmar``, bajo el mismo
  candado que encola: dos reintentos simultáneos crean UN trabajo (el otro recibe ese mismo trabajo).
- **Retención acotada:** al terminar un trabajo se expulsan los terminados más viejos que pasen del tope del cliente
  (``max_guardados_cliente``) y del global (``max_guardados``); nunca uno activo ni uno síncrono.
- **Apagado:** primero se cierra la admisión, luego se cancela lo encolado, se espera lo que
  está en curso (con gracia acotada) y al final se mata lo que quede y se borra la carpeta.
"""

from __future__ import annotations

import io
import logging
import multiprocessing as mp
import os
import pickle
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from legereocr.servicio.config import Configuracion

_log = logging.getLogger("legereocr.servicio")

FINALES = frozenset({"terminado", "fallido", "cancelado"})
PROCESADOR = "legereocr.servicio.trabajador:procesar"
INICIADOR = "legereocr.servicio.trabajador:iniciar"
PREFIJO_RAIZ = "legere-servicio-"


class ColaLlena(Exception):
    """No hay lugar: 429 con Retry-After."""


class ServicioApagandose(Exception):
    """El servicio ya no admite trabajos: 503."""


class AlmacenamientoLleno(Exception):
    """La carpeta temporal llegó a su tope de disco: 507."""


class ClaveReusada(Exception):
    """La clave de idempotencia ya se usó con otra petición (otro cuerpo o parámetros): 422."""


@dataclass
class _Idem:
    huella: str                 # sha256 de la petición (parámetros + cuerpo)
    ids: tuple[str, ...]        # trabajos que creó (varios si fue un lote)


@dataclass
class Trabajo:
    id: str
    tipo: str
    params: dict
    dir: Path
    entrada: Path
    creado: float = field(default_factory=time.time)
    estado: str = "en_cola"
    inicio: float | None = None
    fin: float | None = None
    resultado: dict | None = None
    error: dict | None = None
    cancelar: bool = False
    cerrando: bool = False
    bytes: int = 0
    max_paginas: int | None = None
    lote: str | None = None
    nombre: str | None = None
    sincrono: bool = False
    avisos: list = field(default_factory=list)
    cliente: str | None = None   # IPv4 o /64 de quien lo subió (como el limitador de tasa); nunca sale en ``vista``
    idem: tuple | None = None    # (cliente, sha256 de la Idempotency-Key)

    def vista(self) -> dict:
        """Lo que ve el cliente: sin rutas del servidor."""
        datos = {"id": self.id, "tipo": self.tipo, "estado": self.estado,
                 "creado": round(self.creado, 3)}
        if self.nombre:
            datos["nombre"] = self.nombre
        if self.lote:
            datos["lote"] = self.lote
        if self.inicio:
            datos["inicio"] = round(self.inicio, 3)
        if self.fin:
            datos["fin"] = round(self.fin, 3)
        if self.resultado:
            datos["resultado"] = {k: self.resultado[k] for k in ("mime", "paginas", "segundos", "parcial")
                                  if k in self.resultado}
        if self.error:
            datos["error"] = {k: self.error[k] for k in ("codigo", "mensaje") if k in self.error}
        return datos


def _proceso_vivo(pid: int) -> bool:
    """Sin ``os.kill(pid, 0)``: en Windows esa llamada TERMINA el proceso."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        h = k32.OpenProcess(0x1000, False, pid)   # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return ctypes.get_last_error() == 5   # acceso denegado: existe
        try:
            codigo = wintypes.DWORD()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(codigo))) and codigo.value == 259
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def limpiar_huerfanas(base: Path) -> int:
    """Borra carpetas ``legere-servicio-*`` de servicios muertos (solo con marca ``.pid``)."""
    borradas = 0
    for carpeta in base.glob(PREFIJO_RAIZ + "*"):
        marca = carpeta / ".pid"
        try:
            pid = int(marca.read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
        if not _proceso_vivo(pid):
            shutil.rmtree(carpeta, ignore_errors=True)
            borradas += not carpeta.exists()
    return borradas


def crear_raiz(base: str | None) -> Path:
    base_ruta = Path(base or tempfile.gettempdir())
    base_ruta.mkdir(parents=True, exist_ok=True)
    limpiar_huerfanas(base_ruta)
    raiz = Path(tempfile.mkdtemp(prefix=PREFIJO_RAIZ, dir=base_ruta))   # 0o700 en POSIX
    (raiz / ".pid").write_text(str(os.getpid()), encoding="ascii")
    return raiz


def _borrar(carpeta: Path) -> bool:
    shutil.rmtree(carpeta, ignore_errors=True)
    return not carpeta.exists()


class Metricas:
    def __init__(self):
        self.contadores: dict[str, int] = {}
        self.duraciones: deque[float] = deque(maxlen=2000)
        self.paginas = 0
        # Las ranuras suman sin el candado del gestor (arranques, muertes, reciclados): sin este candado, dos
        # hilos que leen y escriben el mismo contador a la vez pierden una suma. Nunca toma ``Gestor._cond``.
        self._candado = threading.Lock()

    def sumar(self, nombre: str, n: int = 1) -> None:
        with self._candado:
            self.contadores[nombre] = self.contadores.get(nombre, 0) + n


_ERROR_INTERNO = {"codigo": "error_interno", "http": 500, "mensaje": "error interno del servicio"}


# Nombres de dispositivo de Windows: ``carpeta\NUL``, ``carpeta\CON`` o ``carpeta\CONIN$`` abren el DISPOSITIVO, no un
# archivo (medido en Windows Server 2022 con Python 3.12: ``open`` y ``stat`` responden), también con extensión.
_DISPOSITIVOS = frozenset({"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$", "CLOCK$"}
                          | {f"{p}{c}" for p in ("COM", "LPT") for c in "0123456789¹²³"})
_MAX_PAGINAS_RESULTADO = 10 ** 9


def _nombre_simple(nombre) -> bool:
    """¿``nombre`` es un archivo dentro de la carpeta del trabajo? (sin separadores, unidad, flujo alterno, ``..``,
    comillas ni nombre de dispositivo de Windows; sin punto ni espacio final, que Windows quita en silencio)."""
    return (isinstance(nombre, str) and 0 < len(nombre) <= 255 and nombre not in (".", "..")
            and not any(c in nombre for c in '/\\:"') and all(ord(c) >= 32 for c in nombre)
            and nombre[-1] not in ". " and nombre.split(".")[0].rstrip(" ").upper() not in _DISPOSITIVOS)


def _resultado_valido(resultado) -> dict | None:
    """El resultado que manda el proceso trabajador, o ``None`` si no tiene la forma esperada.

    El trabajador analiza documentos hostiles con parsers en C: lo que devuelve se valida en la frontera. Un
    ``archivo`` con ruta (``../x``, ``C:/x``) haría que la descarga sirviera un archivo fuera de la carpeta, y un
    ``paginas`` que no es entero rompía ``_terminar`` a mitad (trabajo en curso para siempre, avisos perdidos).
    """
    if not isinstance(resultado, dict) or not _nombre_simple(resultado.get("archivo")):
        return None
    paginas = resultado.get("paginas", 0)
    if paginas is not None and (isinstance(paginas, bool) or not isinstance(paginas, int)
                                or not 0 <= paginas <= _MAX_PAGINAS_RESULTADO):
        return None     # un entero de miles de dígitos rompía ``str()`` en /metricas para siempre
    mime = resultado.get("mime")
    if mime is not None and not (isinstance(mime, str) and len(mime) <= 255
                                 and all(32 <= ord(c) < 127 for c in mime)):
        return None     # va tal cual a la cabecera Content-Type
    # solo las claves que se usan: con trabajos guardados hasta el tope, 1 MiB extra por trabajo eran GB de memoria
    sano = {k: resultado[k] for k in ("archivo", "mime", "paginas") if k in resultado}
    segundos = resultado.get("segundos")
    if isinstance(segundos, (int, float)) and not isinstance(segundos, bool):
        sano["segundos"] = segundos
    if isinstance(resultado.get("parcial"), bool):
        sano["parcial"] = resultado["parcial"]
    return sano


def _error_valido(error) -> dict:
    """``{codigo, mensaje, http}`` con tipos sanos (la app hace ``int(http)`` y el cliente ve código y mensaje)."""
    if not isinstance(error, dict):
        return dict(_ERROR_INTERNO)
    codigo, mensaje, http = error.get("codigo"), error.get("mensaje"), error.get("http", 500)
    sano = {}   # sin claves extra y con largo acotado: el error se guarda ``retencion`` segundos en memoria
    sano["codigo"] = codigo[:64] if isinstance(codigo, str) else _ERROR_INTERNO["codigo"]
    sano["mensaje"] = mensaje[:500] if isinstance(mensaje, str) else _ERROR_INTERNO["mensaje"]
    sano["http"] = http if isinstance(http, int) and not isinstance(http, bool) and 400 <= http <= 599 else 500
    return sano


# Mensajes del trabajador: a lo sumo 1 MiB y solo tipos básicos. ``Connection.recv`` deserializa con pickle sin
# restricciones (un trabajador comprometido por un parser en C ejecutaría código en el gestor con un ``__reduce__``) y
# reserva lo que el mensaje declare (un "resultado" de GB en el proceso que atiende la red). Los mensajes legítimos
# son tuplas con diccionarios de str/int/float/bool/None de pocos cientos de bytes.
_MAX_MENSAJE = 1 << 20


class _SoloBasicos(pickle.Unpickler):
    def find_class(self, modulo, nombre):
        raise pickle.UnpicklingError("el trabajador mandó un objeto no permitido")


def _recibir(conn):
    """``conn.recv()`` acotado y sin clases. ``OSError`` si el mensaje pasa del tope (la tubería queda inservible y
    el proceso se recicla); ``pickle.UnpicklingError`` (u otra) si no es un mensaje de tipos básicos."""
    return _SoloBasicos(io.BytesIO(conn.recv_bytes(_MAX_MENSAJE))).load()


class Reserva:
    def __init__(self, gestor: "Gestor", n: int, n_bytes: int):
        self.gestor, self.n, self.n_bytes, self.activa = gestor, n, n_bytes, True

    def confirmar(self, trabajos: list[Trabajo], idem: tuple | None = None) -> list[Trabajo]:
        """Encola ``trabajos`` y los devuelve; con ``idem`` = ((cliente, clave), huella) ya registrada con la misma
        huella devuelve los trabajos de entonces SIN encolar nada (el llamador descarta sus carpetas)."""
        return self.gestor._confirmar(self, trabajos, idem)


_LOCK_ENTORNO = threading.Lock()


@contextmanager
def _entorno_hijo():
    """Fija ``OPENBLAS_NUM_THREADS`` (``LEGERE_BLAS_HILOS``, defecto 1) mientras arranca un trabajador.

    La OpenBLAS de numpy reserva ~32 MB de memoria comprometida por hilo del servidor al IMPORTAR numpy (740 MB con 24
    hilos) y Legere casi no la usa (ORT hace lo pesado): sin esto cada trabajador compromete cientos de MB de más. El
    hijo hereda el entorno al arrancar, antes de importar numpy; se restaura al salir para no tocar el del padre. Un
    valor ya puesto por el operador manda.
    """
    with _LOCK_ENTORNO:
        # Se lee DENTRO del candado: fuera, un hilo ve el valor temporal de otro como «del operador», no lo fija y su
        # hijo arranca sin él cuando el otro lo restaura.
        previo = os.environ.get("OPENBLAS_NUM_THREADS")
        if previo is not None and previo.strip():
            yield
            return
        crudo = os.environ.get("LEGERE_BLAS_HILOS", "").strip()
        # isascii: ``isdigit`` acepta «²» (int() lanza) y «٣» (OpenBLAS lo lee con atoi como 0 = todos los hilos)
        os.environ["OPENBLAS_NUM_THREADS"] = crudo if crudo.isascii() and crudo.isdigit() and len(crudo) <= 6 and int(crudo) >= 1 else "1"
        try:
            yield
        finally:
            if previo is None:
                os.environ.pop("OPENBLAS_NUM_THREADS", None)
            else:
                os.environ["OPENBLAS_NUM_THREADS"] = previo


class Ranura:
    """Un hilo + un proceso trabajador. Solo este hilo habla con su proceso."""

    def __init__(self, gestor: "Gestor", indice: int):
        self.gestor, self.indice = gestor, indice
        self.proceso = None
        self.conn = None
        self.avisos = None          # extremo de escritura del canal de cancelaciones
        self.listo = False
        self.hechos = 0
        self.fallos_arranque = 0    # arranques fallidos seguidos (0: arrancó bien o aún no lo intentó)
        self.pid: int | None = None
        self.tmp: Path | None = None    # TEMP privado del proceso actual (dentro de la raíz)
        self.hilo = threading.Thread(target=self._bucle, name=f"legere-ranura-{indice}", daemon=True)

    # -- ciclo de vida del proceso
    def _arrancar(self) -> bool:
        g = self.gestor
        ctx = mp.get_context("spawn")
        # El proceso se MATA al cancelar, al vencer el plazo o al pasar el tope de memoria: sus temporales (imágenes
        # de página desbordadas, carpetas de ORT y de anonimizar) no llegan a borrarse. En un TEMP propio dentro de la
        # raíz se borran al morir el proceso (``_parar``) y, si el servicio muere, con la raíz huérfana.
        self.tmp = Path(tempfile.mkdtemp(prefix=f"tmp-{self.indice}-", dir=g.raiz))
        padre, hijo = ctx.Pipe(duplex=True)
        # las cancelaciones van por otra tubería, que en el hijo lee solo su hilo vigía (el bucle no compite)
        lector_avisos, escritor_avisos = ctx.Pipe(duplex=False)
        opciones = {"perfil": g.cfg.perfil, "modelos": g.cfg.modelos, "precalentar": g.cfg.precalentar,
                    "tope_mb": g.cfg.tope_mb, "division": g.cfg.trabajadores, "plazo": g.cfg.plazo,
                    "tmp": str(self.tmp), "sin_descarga": getattr(g, "_sin_descarga", False)}
        proceso = ctx.Process(target=_entrada_trabajador,
                              args=(hijo, g.procesador, g.iniciador, opciones, lector_avisos),
                              name=f"legere-trabajador-{self.indice}", daemon=True)
        self.proceso, self.conn, self.avisos, self.hechos = proceso, padre, escritor_avisos, 0
        try:
            with _entorno_hijo():
                proceso.start()
        finally:
            hijo.close()
            lector_avisos.close()
        limite = time.monotonic() + g.cfg.plazo_arranque
        while time.monotonic() < limite and not g._forzar:
            try:
                hay = padre.poll(0.2)
            except (EOFError, OSError):     # Windows: poll lanza BrokenPipeError si el hijo ya murió
                break
            if hay:
                try:
                    tipo, info = _recibir(padre)
                    info = info if isinstance(info, dict) else {}
                except Exception:  # noqa: BLE001 - tubería rota o mensaje inválido: no arrancó (antes mataba la ranura)
                    break
                if tipo == "listo":
                    pid = info.get("pid")
                    self.pid, self.listo = (pid if isinstance(pid, int) and not isinstance(pid, bool) else None), True
                    g.metricas.sumar("arranques_total")
                    return True
                _log.error("el trabajador %d no arrancó: %s", self.indice, info.get("mensaje"))
                g.ultimo_error_arranque = _error_valido(info)
                break
            if not proceso.is_alive():
                break
        self._parar(matar=True)
        return False

    def _parar(self, matar: bool = False) -> None:
        self.listo = False
        proceso, conn, avisos = self.proceso, self.conn, self.avisos
        self.proceso = self.conn = self.avisos = None
        try:
            self._parar_proceso(proceso, conn, matar)
        finally:
            if avisos is not None:
                try:
                    avisos.close()      # EOF para el vigía del hijo, si sigue vivo
                except OSError:
                    pass
            tmp, self.tmp = self.tmp, None
            if tmp is not None and (proceso is None or not proceso.is_alive()):
                self.gestor.descartar_carpeta(tmp)   # si Windows aún no soltó un archivo, lo reintenta el conserje

    @staticmethod
    def _parar_proceso(proceso, conn, matar: bool) -> None:
        if proceso is None:
            return
        if not matar and proceso.is_alive():
            try:
                conn.send(("salir",))
            except (OSError, ValueError):
                pass
            proceso.join(10)
        if proceso.is_alive():
            proceso.kill()
            proceso.join(10)
        try:
            conn.close()
        except OSError:
            pass

    # -- bucle principal
    def _bucle(self) -> None:
        g = self.gestor
        espera_fallo = 1.0
        while not g._cerrado:
            if (self.proceso is None or not self.proceso.is_alive()) and not g._forzar:
                if self.proceso is not None:   # murió estando ocioso: no se le culpa al próximo trabajo
                    self._parar(matar=True)
                try:
                    arranco = self._arrancar()
                except Exception as exc:  # noqa: BLE001 - p. ej. OSError al crear el proceso (sin memoria virtual)
                    # Antes mataba el hilo de la ranura: con 1 trabajador lo encolado esperaba para siempre.
                    _log.error("el trabajador %d no pudo crearse (%s)", self.indice, type(exc).__name__)
                    self._parar(matar=True)
                    arranco = False
                if not arranco:
                    # sin trabajador no se acepta trabajo a ciegas: se reintenta con espera creciente
                    self.fallos_arranque += 1
                    g._fallar_si_nadie_arranca()
                    time.sleep(min(espera_fallo, 30.0))
                    espera_fallo *= 2
                    continue
                espera_fallo, self.fallos_arranque = 1.0, 0
            trabajo = g._tomar(self)
            if trabajo is None:
                break
            self._ejecutar_seguro(trabajo)
        self._parar(matar=g._forzar)

    def _ejecutar_seguro(self, t: Trabajo) -> None:
        """``_ejecutar`` sin dejar morir el hilo: si algo inesperado escapa, el trabajo falla (500) y el proceso
        se recicla. Antes la excepción mataba la ranura y el trabajo quedaba ``en_curso`` para siempre (ocupando
        cupo de la cola, el apagado esperando su gracia entera y los avisos del cliente síncrono sin llegar)."""
        try:
            self._ejecutar(t)
        except Exception as exc:  # noqa: BLE001 - la ranura sigue viva pase lo que pase
            _log.error("error interno en la ranura %d (%s): el trabajo falla y el trabajador se reinicia",
                       self.indice, type(exc).__name__)
            try:
                self._parar(matar=True)
            except Exception:  # noqa: BLE001
                self.proceso = self.conn = None
                self.listo = False
            self.gestor._terminar(t, "fallido", error=dict(_ERROR_INTERNO))

    def _ejecutar(self, t: Trabajo) -> None:
        g = self.gestor
        tarea = {"id": t.id, "tipo": t.tipo, "params": t.params, "entrada": str(t.entrada),
                 "dir": str(t.dir), "max_paginas": t.max_paginas}
        try:
            self.conn.send(("trabajo", tarea))
        except (OSError, ValueError):
            g._terminar(t, "fallido", error={"codigo": "trabajador_caido", "http": 500,
                                             "mensaje": "el proceso trabajador no estaba disponible"})
            self._parar(matar=True)
            return
        limite = time.monotonic() + g.cfg.plazo
        fin_gracia = None          # hasta cuándo se espera la respuesta tras avisar la cancelación
        while True:
            try:
                hay = self.conn.poll(0.05)
            except (EOFError, OSError):
                # Windows: si el hijo murió entre dos sondeos, poll lanza BrokenPipeError (WinError 109)
                tipo, datos = "caido", None
                break
            if hay:
                try:
                    tipo, datos = _recibir(self.conn)
                except (EOFError, OSError):
                    tipo, datos = "caido", None
                break
            if g._forzar:
                tipo, datos = "cancelado", None
                break
            if t.cancelar and fin_gracia is None:
                fin_gracia = self._avisar_cancelacion(t, limite)
                if fin_gracia is None:          # sin gracia o sin canal: se mata como antes
                    tipo, datos = "cancelado", None
                    break
            ahora = time.monotonic()
            if fin_gracia is not None and ahora > fin_gracia:
                tipo, datos = "cancelado", None     # no respondió a tiempo: el respaldo es matar
                break
            if ahora > limite:
                tipo, datos = ("cancelado" if t.cancelar else "plazo"), None
                break
            if not self.proceso.is_alive():
                tipo, datos = "caido", None
                break
        self.hechos += 1
        if tipo in ("resultado", "error") and fin_gracia is not None:
            # respondió tras el aviso: el resultado (completo, parcial o el error del corte) se descarta y el
            # proceso sigue. ``_terminar`` publica un solo estado final aunque otra cancelación llegue a la vez.
            g.metricas.sumar("cancelaciones_cooperativas_total")
            g._terminar(t, "cancelado", error={"codigo": "cancelado", "http": 409, "mensaje": "trabajo cancelado"})
        elif tipo == "resultado":
            g._terminar(t, "terminado", resultado=datos)
        elif tipo == "error":
            g._terminar(t, "fallido", error=datos)
        else:
            codigo = self.proceso.exitcode if self.proceso is not None else None
            self._parar(matar=True)   # plazo, cancelación o caída: el proceso no sigue
            g.metricas.sumar("muertes_total")
            if tipo == "cancelado":
                g._terminar(t, "cancelado", error={"codigo": "cancelado", "http": 409,
                                                   "mensaje": "trabajo cancelado"})
            elif tipo == "plazo":
                g._terminar(t, "fallido", error={"codigo": "plazo_agotado", "http": 504,
                                                 "mensaje": f"el trabajo superó {g.cfg.plazo} s"})
            else:
                g._terminar(t, "fallido", error={"codigo": "trabajador_caido", "http": 500,
                                                 "mensaje": f"el proceso trabajador terminó (código {codigo})"})
            return
        datos = datos if isinstance(datos, dict) else {}
        rss = datos.get("rss_mb", 0)
        rss = rss if isinstance(rss, (int, float)) else 0
        if ((g.cfg.reciclar_trabajos and self.hechos >= g.cfg.reciclar_trabajos)
                or (g.cfg.reciclar_mb and rss > g.cfg.reciclar_mb) or datos.get("reciclar")):
            g.metricas.sumar("reciclados_total")
            self._parar()

    def _avisar_cancelacion(self, t: Trabajo, limite: float) -> float | None:
        """Manda el id de ``t`` por el canal de cancelaciones; devuelve hasta cuándo esperar la respuesta (nunca más
        allá del plazo del trabajo) o None si no hay gracia o el canal no sirve (entonces se mata)."""
        gracia = self.gestor.cfg.gracia_cancelar
        if not gracia or gracia <= 0 or self.avisos is None:
            return None
        try:
            self.avisos.send_bytes(t.id.encode("ascii"))
        except (OSError, ValueError):
            return None
        return min(time.monotonic() + gracia, limite)


def _entrada_trabajador(conn, procesador, iniciador, opciones, canal_avisos=None):
    from legereocr.servicio.trabajador import bucle
    bucle(conn, procesador, iniciador, opciones, canal_avisos)


class Gestor:
    """Trabajos, cola acotada, ranuras y conserje (resultados que caducan, disco, huérfanos)."""

    def __init__(self, cfg: Configuracion, procesador: str = PROCESADOR, iniciador: str = INICIADOR):
        self.cfg, self.procesador, self.iniciador = cfg, procesador, iniciador
        self._cond = threading.Condition(threading.Lock())
        self._cola: deque[Trabajo] = deque()
        self._trabajos: dict[str, Trabajo] = {}
        self._lotes: dict[str, list[str]] = {}
        self._idem: dict[tuple, _Idem] = {}
        # terminados en orden de fin: la expulsión por tope saca el primero en O(1) (OrderedDict: un dict común
        # usado como cola FIFO deja huecos al frente y ``next(iter())`` los recorre)
        self._finales: OrderedDict[str, Trabajo] = OrderedDict()
        self._finales_cliente: dict[str | None, OrderedDict[str, Trabajo]] = {}
        self._reservados = 0
        self._bytes_reservados = 0
        self._por_borrar: list[Path] = []
        self._admite = False
        self._cerrado = False
        self._forzar = False
        self.ultimo_error_arranque: dict | None = None
        self.metricas = Metricas()
        self.raiz = crear_raiz(cfg.tmp)
        self._ranuras = [Ranura(self, i) for i in range(cfg.trabajadores)]
        self._conserje = threading.Thread(target=self._bucle_conserje, name="legere-conserje", daemon=True)

    # ------------------------------------------------------------ ciclo de vida
    def _bajar_modelos_una_vez(self) -> None:
        """Primera vez sin modelos: se bajan AQUÍ, antes de arrancar los procesos, para que no descarguen todos a la vez.

        Si falla algo (sin red, espejo caído, sin permiso), los trabajadores arrancan con ``LEGERE_DESCARGA=0``: cada
        trabajador que nace (también el que reemplaza a uno muerto por plazo o memoria) repetiría si no los espejos con
        sus timeouts, y una petición hostil que mata trabajadores los dejaría sin arrancar minutos.
        """
        self._sin_descarga = False
        try:
            from legereocr.motores.descarga import (REGISTRO, asegurar_modelos, asegurar_opcionales_ocr,
                                                    claves_opcionales_ocr, descarga_automatica)
            from legereocr.perfiles import resolver_dir_modelos, resolver_perfil

            if not descarga_automatica():
                return
            carpeta = resolver_dir_modelos(self.cfg.modelos)
            p = resolver_perfil(self.cfg.perfil, modelos_dir=carpeta)
            asegurar_modelos([c for c in (p.det_modelo, p.rec_modelo, "ori_pagina", "ori_linea") if c in REGISTRO],
                             carpeta, para="el servicio")      # un ONNX propio (ruta) no es del registro
            presentes = asegurar_opcionales_ocr(p.rec_modelo, carpeta, para="el servicio")
            if len(presentes) < len(claves_opcionales_ocr(p.rec_modelo)):
                self._sin_descarga = True
                _log.warning("faltan modelos opcionales; los trabajadores no reintentan la descarga")
        except Exception as exc:      # el trabajador repite la comprobación (sin bajar) y reporta el error claro
            self._sin_descarga = True
            _log.warning("no se pudieron preparar los modelos antes de arrancar: %s", exc)

    def iniciar(self, esperar: float = 0.0) -> bool:
        """Arranca ranuras y conserje; con ``esperar`` > 0 espera a que todos estén listos."""
        with self._cond:
            self._admite = True
        if self.iniciador == INICIADOR:
            self._bajar_modelos_una_vez()
        for r in self._ranuras:
            r.hilo.start()
        self._conserje.start()
        limite = time.monotonic() + esperar
        while esperar and time.monotonic() < limite:
            if all(r.listo for r in self._ranuras):
                return True
            time.sleep(0.05)
        return all(r.listo for r in self._ranuras)

    def listos(self) -> int:
        return sum(r.listo for r in self._ranuras)

    def cerrar(self, gracia: float | None = None) -> None:
        """Apagado ordenado: sin admisión, cancela lo encolado, espera lo en curso, limpia."""
        gracia = self.cfg.apagado if gracia is None else gracia
        with self._cond:
            if self._cerrado:
                return
            self._admite = False
            pendientes = list(self._cola)
            self._cola.clear()
        for t in pendientes:
            self._terminar(t, "cancelado", error={"codigo": "apagado", "http": 503,
                                                  "mensaje": "el servicio se está apagando"})
        limite = time.monotonic() + gracia
        while time.monotonic() < limite and self._en_curso():
            time.sleep(0.05)
        with self._cond:
            self._forzar = bool(self._en_curso_sin_candado())
            self._cerrado = True
            self._cond.notify_all()
        for r in self._ranuras:
            if r.hilo.is_alive():
                r.hilo.join(30)
        if self._conserje.is_alive():
            self._conserje.join(5)
        for _ in range(20):   # Windows suelta los archivos un instante después de morir el proceso
            if _borrar(self.raiz):
                break
            time.sleep(0.1)

    # ------------------------------------------------------------ admisión
    def _activos(self) -> int:
        return len(self._cola) + self._en_curso_sin_candado() + self._reservados

    def _en_curso_sin_candado(self) -> int:
        return sum(1 for t in self._trabajos.values() if t.estado == "en_curso")

    def _en_curso(self) -> int:
        with self._cond:
            return self._en_curso_sin_candado()

    def capacidad(self) -> int:
        return self.cfg.cola + len(self._ranuras)

    def _bytes_en_uso(self) -> int:
        return sum(t.bytes for t in self._trabajos.values()) + self._bytes_reservados

    @contextmanager
    def reservar(self, n: int, n_bytes: int):
        """Reserva lugar ANTES de recibir el cuerpo; se libera siempre si no se confirma."""
        with self._cond:
            if not self._admite:
                raise ServicioApagandose()
            if self._activos() + n > self.capacidad():
                self.metricas.sumar("rechazos_cola_total")
                raise ColaLlena()
            if self._bytes_en_uso() + n_bytes > self.cfg.max_disco:
                self._desalojar_sin_candado(n_bytes)
                if self._bytes_en_uso() + n_bytes > self.cfg.max_disco:
                    self.metricas.sumar("rechazos_disco_total")
                    raise AlmacenamientoLleno()
            self._reservados += n
            self._bytes_reservados += n_bytes
        reserva = Reserva(self, n, n_bytes)
        try:
            yield reserva
        finally:
            if reserva.activa:
                with self._cond:
                    self._reservados -= n
                    self._bytes_reservados -= n_bytes
                    reserva.activa = False

    def _confirmar(self, reserva: Reserva, trabajos: list[Trabajo], idem: tuple | None = None) -> list[Trabajo]:
        with self._cond:
            self._reservados -= reserva.n
            self._bytes_reservados -= reserva.n_bytes
            reserva.activa = False
            if not self._admite:
                raise ServicioApagandose()
            if idem is not None:
                clave, huella = idem
                previo = self._idem.get(clave)
                if previo is not None:
                    if previo.huella != huella:
                        self.metricas.sumar("claves_reusadas_total")
                        raise ClaveReusada()
                    existentes = [self._trabajos[i] for i in previo.ids if i in self._trabajos]
                    if existentes:
                        self.metricas.sumar("reintentos_idempotentes_total")
                        return existentes
                self._idem[clave] = _Idem(huella, tuple(t.id for t in trabajos))
                for t in trabajos:
                    t.idem = clave
            for t in trabajos:
                self._trabajos[t.id] = t
                self._cola.append(t)
                if t.lote:
                    self._lotes.setdefault(t.lote, []).append(t.id)
            self.metricas.sumar("admitidos_total", len(trabajos))
            self._cond.notify_all()
            return trabajos

    def nueva_carpeta(self) -> tuple[str, Path]:
        """Id aleatorio de 128 bits (no enumerable) y su carpeta privada dentro de la raíz."""
        ident = secrets.token_hex(16)
        carpeta = self.raiz / ident
        carpeta.mkdir(mode=0o700)
        return ident, carpeta

    def descartar_carpeta(self, carpeta: Path) -> None:
        if not _borrar(carpeta):
            with self._cond:
                self._por_borrar.append(carpeta)

    # ------------------------------------------------------------ ranuras
    def _tomar(self, ranura: Ranura) -> Trabajo | None:
        with self._cond:
            while not self._cola and not self._cerrado:
                self._cond.wait(0.5)
            if self._cerrado:
                return None
            t = self._cola.popleft()
            t.estado, t.inicio = "en_curso", time.time()
            return t

    def _fallar_si_nadie_arranca(self) -> bool:
        """Si ningún trabajador puede arrancar, lo encolado falla en vez de esperar para siempre.

        Solo cuando TODOS fallaron su último arranque: uno que aún arranca (tras cancelar o reciclar) puede tomar lo
        encolado. Antes bastaba con que ninguno estuviera listo, y un fallo pasajero de un trabajador mientras otro
        recargaba modelos hacía fallar con 503 los trabajos en cola de todos los clientes."""
        if any(r.listo or not r.fallos_arranque for r in self._ranuras):
            return False
        with self._cond:
            pendientes = list(self._cola)
            self._cola.clear()
        info = self.ultimo_error_arranque or {}
        for t in pendientes:
            self._terminar(t, "fallido", error={"codigo": info.get("codigo", "trabajador_no_disponible"),
                                                "http": 503, "mensaje": info.get(
                                                    "mensaje", "ningún trabajador pudo arrancar")})
        return bool(pendientes)

    def _terminar(self, t: Trabajo, estado: str, resultado: dict | None = None,
                  error: dict | None = None) -> None:
        with self._cond:
            if t.estado in FINALES or t.cerrando:
                return
            t.cerrando = True
        if estado == "terminado":
            resultado = _resultado_valido(resultado)
            if resultado is None:
                estado, error = "fallido", {"codigo": "resultado_invalido", "http": 500,
                                            "mensaje": "el trabajador devolvió un resultado inválido"}
        else:
            resultado = None
        if error is not None:
            error = _error_valido(error)
        # El estado final se publica DESPUÉS de limpiar: quien lo vea ya ve la carpeta limpia y sus bytes contados
        # (publicándolo antes, un cliente rápido veía los temporales del trabajador y ``bytes_en_uso`` desfasado).
        while True:
            conservar = resultado["archivo"] if estado == "terminado" else None
            try:
                tam = self._limpiar_carpeta(t, conservar)
            except Exception:  # noqa: BLE001
                # Si la limpieza lanza (``exists`` con acceso denegado, p. ej.), el estado se publica igual: antes
                # ``cerrando`` quedaba puesto con el trabajo ``en_curso`` para siempre. La carpeta pasa al conserje
                # y, como el resultado ya no está garantizado, el trabajo falla.
                _log.error("no se pudo limpiar la carpeta de un trabajo; queda para el conserje")
                with self._cond:
                    self._por_borrar.append(t.dir)
                tam = 0
                if estado == "terminado":
                    estado, resultado, error = "fallido", None, dict(_ERROR_INTERNO)
            with self._cond:
                if t.cancelar and estado == "terminado":
                    # Cancelado antes de publicar (también durante la limpieza): tampoco se conserva el resultado.
                    estado, resultado = "cancelado", None
                    error = {"codigo": "cancelado", "http": 409, "mensaje": "trabajo cancelado"}
                    continue
                t.estado, t.fin = estado, time.time()
                t.resultado, t.error, t.bytes = resultado, error, tam
                avisos, t.avisos = t.avisos, []
                self.metricas.sumar(f"trabajos_{estado}_total")
                if self._trabajos.get(t.id) is t:
                    self._finales[t.id] = t
                    self._finales_cliente.setdefault(t.cliente, OrderedDict())[t.id] = t
                    self._acotar_sin_candado(t.cliente)
                if estado == "terminado" and resultado:
                    self.metricas.paginas += int(resultado.get("paginas") or 0)
                    if t.inicio:
                        self.metricas.duraciones.append(t.fin - t.inicio)
                break
        for aviso in avisos:
            try:
                aviso()
            except Exception:  # noqa: BLE001 - un aviso roto no tumba la ranura
                _log.debug("aviso de fin falló", exc_info=True)

    def _limpiar_carpeta(self, t: Trabajo, conservar: str | None) -> int:
        """Deja en la carpeta del trabajo solo su resultado (o nada) y devuelve los bytes que quedan.

        Antes solo se borraba la entrada: un trabajo cancelado, vencido o fallido dejaba su salida a medias y los
        temporales del trabajador hasta ``retencion`` sin contarlos en ``max_disco`` (medido: 15.7 MB en disco con
        53 bytes contados), así que repetirlo llenaba el disco por encima del tope.
        """
        if not conservar:
            self.descartar_carpeta(t.dir)   # el estado y el error siguen en memoria; la carpeta ya no sirve
            return 0
        try:
            sobrantes = [p for p in t.dir.iterdir() if p.name != conservar]
        except OSError:
            sobrantes = []
        for p in sobrantes:
            try:
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            return (t.dir / conservar).stat().st_size
        except OSError:
            return 0

    # ------------------------------------------------------------ API para el servicio
    def obtener(self, ident: str) -> Trabajo | None:
        with self._cond:
            return self._trabajos.get(ident)

    def lote(self, ident: str) -> list[Trabajo] | None:
        with self._cond:
            ids = self._lotes.get(ident)
            return None if ids is None else [self._trabajos[i] for i in ids if i in self._trabajos]

    def al_terminar(self, t: Trabajo, aviso) -> None:
        """Llama ``aviso()`` (fuera del candado) cuando ``t`` llegue a un estado final."""
        with self._cond:
            if t.estado not in FINALES:
                t.avisos.append(aviso)
                return
        aviso()

    def cancelar(self, ident: str, solo_activo: bool = False) -> Trabajo | None:
        """Activo: lo cancela (en cola al instante; en curso, la ranura mata el proceso).
        Terminado: descarta su resultado y su carpeta; con ``solo_activo`` lo deja (alguien lo está leyendo: el MCP,
        cuya cancelación puede llegar cuando el trabajo ya acabó y su hilo aún no lo leyó)."""
        with self._cond:
            t = self._trabajos.get(ident)
            if t is None:
                return None
            if t.estado == "en_cola":
                if t.cerrando or t not in self._cola:
                    # el apagado (o la falta de trabajadores) ya lo sacó de la cola y lo está cerrando; antes
                    # ``_cola.remove`` lanzaba ValueError y el cliente recibía un 500
                    return t
                self._cola.remove(t)
                cancelar_ya = True
            else:
                cancelar_ya = False
                if t.estado == "en_curso":
                    t.cancelar = True
                    return t
                if solo_activo:
                    return t
        if cancelar_ya:
            self._terminar(t, "cancelado", error={"codigo": "cancelado", "http": 409,
                                                  "mensaje": "trabajo cancelado"})
            return t
        self.olvidar(t)
        return t

    def olvidar(self, t: Trabajo) -> None:
        """Quita un trabajo terminado y borra su carpeta (si alguien la descarga, el conserje reintenta)."""
        with self._cond:
            if t.estado not in FINALES:
                return
            self._quitar_sin_candado(t)
        self.descartar_carpeta(t.dir)

    def _quitar_sin_candado(self, t: Trabajo) -> bool:
        """Saca ``t`` de todos los índices (trabajos, terminados, lote, clave). La carpeta la borra quien llama."""
        if self._trabajos.get(t.id) is not t:
            return False
        del self._trabajos[t.id]
        self._finales.pop(t.id, None)
        propios = self._finales_cliente.get(t.cliente)
        if propios is not None:
            propios.pop(t.id, None)
            if not propios:
                del self._finales_cliente[t.cliente]
        if t.lote and t.lote in self._lotes:
            self._lotes[t.lote] = [i for i in self._lotes[t.lote] if i != t.id]
            if not self._lotes[t.lote]:
                del self._lotes[t.lote]
        if t.idem is not None:
            # la clave vive mientras viva alguno de sus trabajos: caduca con la retención y su número nunca pasa
            # del de trabajos guardados (no es un canal propio de memoria)
            e = self._idem.get(t.idem)
            if e is not None and t.id in e.ids and not any(i in self._trabajos for i in e.ids):
                del self._idem[t.idem]
        return True

    def _acotar_sin_candado(self, cliente: str | None) -> None:
        """Expulsa los terminados más viejos que pasen del tope del cliente y del global.

        Solo terminados (``_finales``): nunca uno en cola o en curso. Tampoco uno síncrono: su respuesta lee el
        resultado justo después de terminar y lo olvida enseguida. Sin este tope, un cliente dentro de la tasa
        guardaba ~115 000 trabajos fallidos por trabajador en 900 s (lotes que fallan al instante)."""
        propios = self._finales_cliente.get(cliente) or {}
        while len(propios) > self.cfg.max_guardados_cliente and self._expulsar_mas_viejo_sin_candado(propios):
            pass
        while len(self._finales) > self.cfg.max_guardados and self._expulsar_mas_viejo_sin_candado(self._finales):
            pass

    def _expulsar_mas_viejo_sin_candado(self, finales: dict[str, Trabajo]) -> bool:
        t = next((x for x in finales.values() if not x.sincrono), None)
        if t is None or not self._quitar_sin_candado(t):
            return False
        self._por_borrar.append(t.dir)
        self.metricas.sumar("expulsados_por_tope_total")
        return True

    def resumen(self) -> dict:
        with self._cond:
            return {"en_cola": len(self._cola), "en_curso": self._en_curso_sin_candado(),
                    "reservados": self._reservados, "guardados": len(self._trabajos),
                    "claves_idempotencia": len(self._idem),
                    "trabajadores_listos": sum(r.listo for r in self._ranuras),
                    "trabajadores": len(self._ranuras), "capacidad": self.capacidad(),
                    "bytes_en_uso": self._bytes_en_uso(), "admite": self._admite}

    def pids(self) -> list[int]:
        return [r.pid for r in self._ranuras if r.listo and r.pid]

    # ------------------------------------------------------------ conserje
    def _desalojar_sin_candado(self, necesarios: int) -> None:
        """Libera disco borrando los resultados terminados más viejos (nunca uno activo ni uno síncrono)."""
        viejos = sorted((t for t in self._trabajos.values() if t.estado in FINALES and not t.sincrono),
                        key=lambda t: t.fin or 0)
        for t in viejos:
            if self._bytes_en_uso() + necesarios <= self.cfg.max_disco:
                break
            self._quitar_sin_candado(t)
            self._por_borrar.append(t.dir)

    def _bucle_conserje(self) -> None:
        while True:
            with self._cond:
                if self._cerrado:
                    return
                self._cond.wait(1.0)
                ahora = time.time()
                for t in list(self._trabajos.values()):
                    if t.estado in FINALES and t.fin and ahora - t.fin > self.cfg.retencion:
                        self._quitar_sin_candado(t)
                        self._por_borrar.append(t.dir)
                for ident in [k for k, ids in self._lotes.items() if not any(i in self._trabajos for i in ids)]:
                    del self._lotes[ident]
                pendientes, self._por_borrar = self._por_borrar, []
            fallidas = [c for c in pendientes if not _borrar(c)]
            if fallidas:
                with self._cond:
                    self._por_borrar.extend(fallidas)
