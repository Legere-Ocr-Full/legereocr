"""Proceso trabajador del servicio: un ``Legere`` con los modelos cargados una sola vez.

Corre en un proceso aparte (``spawn``) para que lo que no se puede interrumpir desde un hilo
(un parser en C colgado, una página que agota la memoria, un fallo nativo) se resuelva matando
el proceso: el plazo, la cancelación y el reciclado son ``kill`` + uno nuevo, y una caída deja
vivo al servicio. Dentro del proceso, el paralelismo por página es el de ``paralelo.PoolPaginas``
con el perfil de ``perfiles.py``; el servicio no añade otro.

Protocolo por ``Pipe``: el padre manda ``("trabajo", tarea)`` o ``("salir",)``; el hijo responde
``("listo", info)`` al arrancar, ``("resultado", meta)`` o ``("error", error)`` por trabajo.

Cancelar en curso va por OTRO ``Pipe``, de un solo sentido: el padre manda el id del trabajo (bytes ASCII) y un
hilo vigía del hijo cancela el ``limites.CorteTrabajo`` de ese trabajo, si es el que corre. El trabajo termina pronto y
responde como siempre; el padre lo da por cancelado y conserva el proceso. Si no responde en la gracia, lo mata.
"""

from __future__ import annotations

import importlib
import logging
import os
import re
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

_log = logging.getLogger("legereocr.servicio.trabajador")

# Firma de los primeros bytes -> extensión. El nombre del cliente nunca decide el formato.
_FIRMAS = (
    (b"%PDF-", ".pdf"),
    (b"\x89PNG\r\n\x1a\n", ".png"),
    (b"\xff\xd8\xff", ".jpg"),
    (b"II*\x00", ".tif"),
    (b"MM\x00*", ".tif"),
    (b"BM", ".bmp"),
)
MIME = {".json": "application/json", ".md": "text/markdown; charset=utf-8",
        ".txt": "text/plain; charset=utf-8", ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def detectar_extension(cabecera: bytes) -> str | None:
    """Extensión del documento según su firma (PDF, PNG, JPEG, TIFF, BMP, WEBP); None si no se admite."""
    # un PDF puede traer basura antes de la cabecera (PDFium la tolera en el primer KiB)
    if b"%PDF-" in cabecera[:1024]:
        return ".pdf"
    for firma, ext in _FIRMAS:
        if cabecera.startswith(firma):
            return ext
    if cabecera[:4] == b"RIFF" and cabecera[8:12] == b"WEBP":
        return ".webp"
    return None


class EntradaRechazada(Exception):
    """Rechazo con código público (el mensaje se entrega tal cual al cliente)."""

    def __init__(self, codigo: str, mensaje: str, http: int = 422):
        super().__init__(mensaje)
        self.codigo, self.http = codigo, http


# ----------------------------------------------------------------- errores públicos

_RUTA_WIN = re.compile(r"(?:[A-Za-z]:|\\\\)[\\/][^\s'\"<>|]*")


def sanear(mensaje: str, *rutas: str | Path) -> str:
    """Quita rutas del servidor de un mensaje de error y lo acota (nada interno al cliente)."""
    texto = str(mensaje)
    for ruta in rutas:
        if ruta:
            for variante in {str(ruta), str(ruta).replace("\\", "/"), str(ruta).replace("\\", "\\\\")}:
                texto = texto.replace(variante, "<entrada>")
    texto = _RUTA_WIN.sub("<ruta>", texto)
    texto = re.sub(r"(?<![\w.])/(?:[\w.-]+/)+[\w.-]*", "<ruta>", texto)
    return texto[:300]


def error_publico(exc: BaseException, *rutas) -> dict:
    """Traduce una excepción a ``{codigo, mensaje, http}`` sin trazas ni rutas internas."""
    from legereocr.ingesta.pdf import IngestaError, PdfCifradoError
    from legereocr.limites import SeguridadError

    if isinstance(exc, EntradaRechazada):
        return {"codigo": exc.codigo, "mensaje": sanear(exc, *rutas), "http": exc.http}
    if isinstance(exc, MemoryError):        # antes que ``SeguridadError``: ``MemoriaInsuficienteError`` es ambas
        return {"codigo": "memoria", "mensaje": "el documento excede la memoria del trabajador",
                "http": 507, "reciclar": True}
    if isinstance(exc, SeguridadError):
        return {"codigo": "limite_superado", "mensaje": sanear(exc, *rutas), "http": 422}
    if isinstance(exc, PdfCifradoError):
        return {"codigo": "pdf_cifrado", "mensaje": "el PDF está cifrado; el servicio no recibe contraseñas",
                "http": 422}
    if isinstance(exc, IngestaError):
        return {"codigo": "entrada_invalida", "mensaje": sanear(exc, *rutas), "http": 422}
    if type(exc).__name__ == "ModelosFaltantesError":
        return {"codigo": "modelos_faltantes", "mensaje": "faltan modelos ONNX en el servidor", "http": 503}
    if isinstance(exc, ImportError):
        return {"codigo": "extra_no_instalado",
                "mensaje": f"falta una dependencia opcional en el servidor ({getattr(exc, 'name', None) or '?'})",
                "http": 501}
    return {"codigo": "interno", "mensaje": "error interno al procesar el documento", "http": 500}


# ----------------------------------------------------------------- memoria del proceso

def rss_mb() -> float:
    """Memoria privada (Windows) o residente (Linux) del proceso actual, en MB."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _Contadores(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (n, ctypes.c_size_t) for n in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                        "PagefileUsage", "PeakPagefileUsage", "PrivateUsage")]
            c = _Contadores()
            c.cb = ctypes.sizeof(c)
            psapi = ctypes.WinDLL("psapi")
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
                return c.PrivateUsage / 2 ** 20
            return 0.0
        with open("/proc/self/status", encoding="ascii") as f:
            for linea in f:
                if linea.startswith("VmRSS:"):
                    return int(linea.split()[1]) / 1024
    except Exception:  # noqa: BLE001 - medir memoria jamás tumba al trabajador
        pass
    return 0.0


_JOB = None  # el handle del job object debe vivir lo que vive el proceso


def aplicar_tope_memoria(mb: int) -> bool:
    """Tope DURO de memoria comprometida del proceso (job object de Windows, como ``con_tope.py``).

    Pasado el tope, la asignación falla dentro del trabajador (``MemoryError``) y el trabajo se
    da por fallido; el servicio y el resto del servidor no se enteran. En Linux el tope es el del
    contenedor (cgroup): ``RLIMIT_AS`` cuenta memoria virtual y ONNX Runtime reserva mucha.
    """
    global _JOB
    if mb <= 0 or sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _Basico(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class _Extendido(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", _Basico),
                    ("IoInfo", ctypes.c_ulonglong * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return False
    info = _Extendido()
    info.BasicLimitInformation.LimitFlags = 0x100  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
    info.ProcessMemoryLimit = int(mb) * 2 ** 20
    if not (k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
            and k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(k32.GetCurrentProcess()))):
        _log.warning("no se pudo aplicar el tope de memoria del trabajador (error %d)", ctypes.get_last_error())
        return False
    _JOB = job
    return True


# ----------------------------------------------------------------- bucle del proceso

def _resolver(nombre: str):
    modulo, _, funcion = nombre.partition(":")
    return getattr(importlib.import_module(modulo), funcion)


def _vigilar_padre() -> None:
    """Si el servicio muere (kill), el trabajador no queda huérfano con los modelos en RAM."""
    import multiprocessing as mp
    padre = mp.parent_process()
    if padre is None:
        return

    def _vigia():
        while True:
            time.sleep(2.0)
            if not padre.is_alive():
                os._exit(3)
    threading.Thread(target=_vigia, name="vigia-padre", daemon=True).start()


class Avisos:
    """Cancelaciones que manda la cola, asociadas al id del trabajo.

    Cada trabajo tiene su propio ``CorteTrabajo``: un aviso que llega tarde (el trabajo ya terminó) solo puede tocar
    el objeto de ese trabajo, nunca el del siguiente. Un aviso que llega antes de que el bucle tome su trabajo (van por
    tuberías distintas) queda pendiente y el trabajo empieza ya cancelado."""

    def __init__(self) -> None:
        self._candado = threading.Lock()
        self._actual: tuple[str, object] | None = None
        self._pendiente: str | None = None

    def empezar(self, ident) -> object:
        from legereocr import limites

        corte = limites.CorteTrabajo()
        with self._candado:
            if ident is not None and ident == self._pendiente:
                self._pendiente = None
                corte.cancelar()
            self._actual = (ident, corte)
        return corte

    def terminar(self) -> None:
        with self._candado:
            self._actual = None

    def cancelar(self, ident: str) -> bool:
        """¿Era el trabajo en curso? Si no, queda pendiente por si aún no empezó (los ids no se repiten)."""
        with self._candado:
            if self._actual is None or self._actual[0] != ident:
                self._pendiente = ident
                return False
            corte = self._actual[1]
        corte.cancelar()
        return True


_MAX_AVISO = 256    # un id de trabajo son 32 caracteres hexadecimales


def escuchar_avisos(canal, avisos: Avisos) -> threading.Thread:
    """Hilo vigía del canal de cancelaciones: solo él lee ese ``Pipe`` (el bucle lee el suyo). Termina cuando el
    padre cierra el canal o muere (EOF); es daemon, así que tampoco retiene la salida del proceso."""
    def _vigia():
        while True:
            try:
                crudo = canal.recv_bytes(_MAX_AVISO)
            except (EOFError, OSError):
                return
            try:
                ident = crudo.decode("ascii")
            except UnicodeDecodeError:
                continue
            if avisos.cancelar(ident):
                _log.info("cancelación recibida para el trabajo en curso")
    hilo = threading.Thread(target=_vigia, name="vigia-cancelar", daemon=True)
    hilo.start()
    return hilo


def motor_nativo_apagado(estado) -> bool:
    """¿Un pánico o un error del motor nativo (``LEGERE_MOTOR=pagina``) lo apagó en el ``Legere`` de este proceso?

    ``Legere._respaldo_nativa`` lo apaga para la instancia entera (tras un pánico su estado no está garantizado) y la
    instancia del trabajador atiende a todos los clientes: sin reciclar, un documento dejaba el camino lento para los
    trabajos siguientes hasta ``reciclar_trabajos``. Un motor que nunca arrancó no cuenta (no hay nada que recuperar)."""
    ocr = estado.get("legere") if isinstance(estado, dict) else None
    respaldos = getattr(ocr, "_respaldos_nativa", None)
    return isinstance(respaldos, dict) and bool(respaldos.get("panico") or respaldos.get("motor"))


def bucle(conn, procesador: str, iniciador: str, opciones: dict, canal_avisos=None) -> None:
    """Punto de entrada del proceso trabajador. ``canal_avisos``: el extremo de lectura de las cancelaciones."""
    # stdout es el canal JSON-RPC cuando el padre es el servidor MCP: nada se escribe ahí
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    sys.stdout = sys.stderr
    tmp = opciones.get("tmp")
    if tmp:
        # TEMP privado que la cola borra al matar el proceso (``tempfile`` y las librerías nativas lo leen del entorno)
        for var in ("TMPDIR", "TEMP", "TMP"):
            os.environ[var] = tmp
        tempfile.tempdir = tmp
    # Ctrl+C llega a todo el grupo de procesos: el apagado ordenado lo decide el padre
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    logging.basicConfig(level=os.environ.get("LEGERE_SERVICIO_LOG", "WARNING").upper(), stream=sys.stderr,
                        format="%(asctime)s trabajador %(process)d %(levelname)s %(message)s")
    _vigilar_padre()
    aplicar_tope_memoria(int(opciones.get("tope_mb") or 0))
    try:
        estado = _resolver(iniciador)(opciones)
        procesar = _resolver(procesador)
    except BaseException as exc:  # noqa: BLE001 - el padre necesita saber por qué no arrancó
        conn.send(("fallo_arranque", error_publico(exc)))
        return
    from legereocr import limites

    avisos = Avisos()
    if canal_avisos is not None:
        escuchar_avisos(canal_avisos, avisos)
    conn.send(("listo", {"pid": os.getpid(), "rss_mb": rss_mb()}))
    while True:
        try:
            mensaje = conn.recv()
        except (EOFError, OSError):
            return
        if mensaje[0] != "trabajo":
            cerrar = estado.get("cerrar") if isinstance(estado, dict) else None
            if callable(cerrar):
                cerrar()
            return
        tarea = mensaje[1]
        t0 = time.perf_counter()
        corte = avisos.empezar(tarea.get("id"))
        try:
            with limites.con_corte(corte):
                meta = dict(procesar(tarea, estado))
            respuesta = ("resultado", meta)
        except Exception as exc:  # noqa: BLE001 - cada trabajo falla solo
            if not corte.cancelado:
                _log.warning("trabajo %s falló: %s", tarea.get("id"), type(exc).__name__)
            respuesta = ("error", error_publico(exc, tarea.get("entrada"), tarea.get("dir")))
        finally:
            avisos.terminar()
        respuesta[1]["segundos"] = round(time.perf_counter() - t0, 4)
        respuesta[1]["rss_mb"] = round(rss_mb(), 1)
        if motor_nativo_apagado(estado):
            # apagado, el motor no vuelve en este proceso y los clientes siguientes irían por Python
            _log.warning("el motor nativo quedó apagado en este trabajador (pánico o error del motor): se recicla")
            respuesta[1]["reciclar"] = True
        try:
            conn.send(respuesta)
        except (EOFError, OSError):
            return


# ----------------------------------------------------------------- procesador real

def iniciar(opciones: dict) -> dict:
    """Construye el ``Legere`` del proceso y, si se pide, carga det/rec/orientación ya."""
    from legereocr.api import Legere
    from legereocr.perfiles import resolver_dir_modelos, resolver_perfil

    if opciones.get("sin_descarga"):
        # el gestor ya intentó bajar los modelos y falló: este proceso no repite los espejos (ver Gestor)
        os.environ["LEGERE_DESCARGA"] = "0"
    plazo = int(opciones.get("plazo") or 0)
    if plazo > 0 and not os.environ.get("LEGERE_MAX_SEGUNDOS", "").strip():
        # corte suave antes de que la cola mate el proceso: sale el resultado parcial, no un 504. Con el motor nativo
        # la llamada en vuelo se corta al 88 % (presupuesto + ``GRACIA_CORTE_NATIVO``) y el proceso sigue vivo
        os.environ["LEGERE_MAX_SEGUNDOS"] = str(max(1, plazo * 4 // 5))
    elif plazo > 0:
        from legereocr import limites
        suave = limites.max_segundos()
        if not suave or suave * (1 + limites.GRACIA_CORTE_NATIVO) >= plazo:
            _log.warning("LEGERE_MAX_SEGUNDOS=%d no deja que el motor nativo corte antes del plazo de %d s: una "
                         "página colgada matará el trabajador", suave, plazo)
    overrides = {}
    division = int(opciones.get("division") or 1)
    if division > 1 and not os.environ.get("LEGERE_WORKERS", "").strip():
        # el presupuesto de páginas en paralelo del perfil se reparte entre los procesos
        perfil = resolver_perfil(opciones.get("perfil", "auto"),
                                 modelos_dir=resolver_dir_modelos(opciones.get("modelos")))
        overrides["workers"] = max(1, perfil.workers // division)
    ocr = Legere(perfil=opciones.get("perfil", "auto"), modelos_dir=opciones.get("modelos"), **overrides)
    if opciones.get("precalentar", True):
        ocr._asegurar_motores()
    return {"legere": ocr, "cerrar": ocr.cerrar}


def _rango(espec) -> slice | None:
    if not espec:
        return None
    a, b = espec
    return slice(a - 1, b)


def verificar_entrada(ruta: Path, paginas: slice | None, max_paginas: int | None) -> int:
    """Límites de ``limites.py`` ANTES de procesar (cabeceras, sin renderizar). Devuelve las páginas."""
    from legereocr import limites

    limites.verificar_bytes(ruta.stat().st_size, origen="entrada")
    if ruta.suffix == ".pdf":
        # la misma apertura que la ingesta: candado de pdfium y errores tipados
        from legereocr.ingesta.pdf import _BLOQUEO_PDFIUM, IngestaError, PdfCifradoError, _abrir
        try:
            with _BLOQUEO_PDFIUM:
                pdf = _abrir(ruta)
                try:
                    total = len(pdf)
                finally:
                    pdf.close()
        except PdfCifradoError:
            raise EntradaRechazada("pdf_cifrado", "el PDF está cifrado; el servicio no recibe contraseñas") from None
        except IngestaError:
            raise EntradaRechazada("entrada_invalida", "el PDF está dañado o no es un PDF válido") from None
        limites.verificar_paginas(total, origen="entrada")
    else:
        import numpy as np
        from PIL import Image

        from legereocr.ingesta.imagenes import validar_cabecera
        from legereocr.ingesta.pdf import IngestaError
        try:
            # el mismo criterio que la ingesta: firma admitida, Pillow mide y cabe en el tope
            validar_cabecera(np.fromfile(str(ruta), dtype=np.uint8), origen="entrada")
        except limites.SeguridadError:
            raise
        except IngestaError:
            raise EntradaRechazada("entrada_invalida", "la imagen está dañada o su formato no se admite") from None
        try:
            with limites._abrir_imagen(ruta) as img:
                total = 1
                if max_paginas:
                    try:  # frames de un TIFF, acotado: no se recorren millones de IFD
                        while total <= max_paginas:
                            img.seek(total)
                            total += 1
                    except (EOFError, ValueError):
                        pass
        except Image.DecompressionBombError as exc:
            raise limites.SeguridadError(f"imagen demasiado grande: {exc}") from None
        except limites.SeguridadError:
            raise
        except (OSError, SyntaxError, ValueError):
            raise EntradaRechazada("entrada_invalida", "la imagen está dañada o su formato no se admite") from None
    elegidas = len(range(total)[paginas]) if paginas else total
    if elegidas == 0:
        raise EntradaRechazada("paginas_invalidas", f"el documento tiene {total} páginas; la selección queda vacía")
    if max_paginas and elegidas > max_paginas:
        raise EntradaRechazada("demasiadas_paginas",
                               f"el modo síncrono admite hasta {max_paginas} páginas; use /v1/trabajos", 413)
    return elegidas


def procesar(tarea: dict, estado: dict) -> dict:
    """Ejecuta un trabajo y deja el resultado en la carpeta del trabajo. Devuelve su meta."""
    ocr = estado["legere"]
    entrada, carpeta = Path(tarea["entrada"]), Path(tarea["dir"])
    params = tarea.get("params") or {}
    tipo = tarea["tipo"]
    seleccion = _rango(params.get("paginas"))
    verificar_entrada(entrada, seleccion, tarea.get("max_paginas"))

    if tipo in ("pdf", "word", "excel"):
        salida = carpeta / ("resultado." + {"pdf": "pdf", "word": "docx", "excel": "xlsx"}[tipo])
        if tipo == "pdf" and params.get("transcrito"):
            doc = ocr.pdf_transcrito(entrada, salida)
        elif tipo == "pdf":
            doc = ocr.pdf_buscable(entrada, salida, modo=params.get("modo", "fiel"))
        elif tipo == "word":
            doc = ocr.word(entrada, salida)
        else:
            doc = ocr.excel(entrada, salida)
        return _con_parcial({"archivo": salida.name, "mime": MIME[salida.suffix],
                             "paginas": len(doc.paginas)}, doc.paginas)

    if tipo == "texto":
        from legereocr.api import _texto_pagina
        paginas = list(ocr.iterar(entrada, paginas=seleccion))
        contenido, ext, n = "\n\n".join(_texto_pagina(p) for p in paginas), ".txt", len(paginas)
        doc = None
    else:
        doc = ocr.analizar(entrada, paginas=seleccion, tablas=bool(params.get("tablas")))
        doc.ruta = "documento" + entrada.suffix   # la ruta temporal del servidor no sale
        n = len(doc.paginas)
        if tipo == "markdown":
            from legereocr.salidas.markdown import markdown
            contenido, ext = markdown(doc, sin_marginales=bool(params.get("sin_marginales")),
                                      sin_figuras=bool(params.get("sin_figuras"))), ".md"
        else:
            import json
            if tipo == "estructura":
                from legereocr.salidas.estructura import estructura
                datos = estructura(doc)
            elif tipo == "ubicar":
                datos = ocr.ubicar(doc, params["valor"], params.get("tipo_valor"),
                                   umbral=float(params.get("umbral", 0.80))).a_dict()
            else:
                from legereocr.cli import _documento_json
                datos = _documento_json(doc)
            contenido, ext = json.dumps(datos, ensure_ascii=False), ".json"
    for variante in {str(carpeta), str(carpeta).replace("\\", "\\\\"), str(carpeta).replace("\\", "/")}:
        contenido = contenido.replace(variante, "")
    salida = carpeta / ("resultado" + ext)
    salida.write_text(contenido, encoding="utf-8", newline="\n")
    return _con_parcial({"archivo": salida.name, "mime": MIME[ext], "paginas": n},
                        paginas if doc is None else doc.paginas)


def _con_parcial(meta: dict, paginas) -> dict:
    """``meta`` con ``"parcial": True`` si el presupuesto de tiempo cortó el documento."""
    if any("tiempo_agotado" in (p.diagnostico or {}) for p in paginas):
        meta["parcial"] = True
    return meta
