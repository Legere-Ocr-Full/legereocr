"""Procesadores falsos del servicio (sin modelos): se importan DENTRO de los procesos trabajadores.

La orden va tras la firma PNG del cuerpo: ``DORMIR:s``, ``MORIR``, ``MEMORIA:mb``, ``FALLA``,
``LIMITE``, ``PARCIAL:mb:s``, ``FALLA_CON_RESTOS``, ``RESTOS``, ``RESPALDO_NATIVO:motivo`` (lo que
``Legere._respaldo_nativa`` deja en ``_respaldos_nativa``), ``CORTE:s`` y ``NATIVA:s`` (páginas que miran el
corte del trabajo, o una llamada «nativa» que solo corta su ``Cancelacion``) o cualquier otra cosa (eco). El resultado
lleva el sha256 de la entrada y el pid; con ``LEGERE_PRUEBA_CORTES`` se anota además una línea JSON por trabajo.
"""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np

FIRMA_PNG = b"\x89PNG\r\n\x1a\n"


def cuerpo(orden: str, relleno: bytes = b"") -> bytes:
    return FIRMA_PNG + orden.encode("ascii") + b"\n" + relleno


class LegereFalso:
    """Lo que el trabajador mira del ``Legere`` del proceso: los respaldos del motor nativo por motivo."""

    def __init__(self):
        self._respaldos_nativa = {}


def iniciar(opciones):
    return {"lastre": [], "legere": LegereFalso()}


def procesar(tarea, estado):
    datos = Path(tarea["entrada"]).read_bytes()
    orden = datos[len(FIRMA_PNG):].split(b"\n", 1)[0].decode("ascii", "replace")
    if orden.startswith("DORMIR:"):
        time.sleep(float(orden.split(":")[1]))
    elif orden == "MORIR":
        os._exit(7)
    elif orden.startswith("MEMORIA:"):
        lastre = bytearray(int(orden.split(":")[1]) * 2 ** 20)
        lastre[::4096] = b"\x01" * len(lastre[::4096])   # páginas tocadas: memoria comprometida de verdad
        estado["lastre"].append(lastre)
    elif orden == "FALLA":
        raise ValueError("C:\\secreto\\interno\\clave.txt explotó")
    elif orden.startswith("PARCIAL:"):   # salida a medias y temporales, y luego espera (cancelar o vencer)
        _, mb, s = orden.split(":")
        (Path(tarea["dir"]) / "resultado.pdf").write_bytes(b"\0" * int(mb) * 2 ** 20)
        (Path(tarea["dir"]) / "temporal.bin").write_bytes(b"\0" * 1024)
        time.sleep(float(s))
    elif orden == "FALLA_CON_RESTOS":
        (Path(tarea["dir"]) / "resultado.pdf").write_bytes(b"\0" * 2 ** 20)
        raise ValueError("falla a mitad de la escritura")
    elif orden == "RESTOS":                 # termina bien pero deja un temporal junto al resultado
        (Path(tarea["dir"]) / "temporal.bin").write_bytes(b"\0" * 2 ** 20)
    elif orden.startswith("RESPALDO_NATIVO:"):
        motivo = orden.split(":")[1]
        respaldos = estado["legere"]._respaldos_nativa
        respaldos[motivo] = respaldos.get(motivo, 0) + 1
    elif orden.startswith("CORTE:"):      # páginas de 50 ms; entre una y otra el presupuesto mira el corte
        from legereocr import limites

        presupuesto, hechas = limites.PresupuestoTiempo(0), 0
        for _ in presupuesto.filtrar(iter(range(int(float(orden.split(":")[1]) / 0.05)))):
            time.sleep(0.05)
            hechas += 1
        _anotar(tarea, cancelado=presupuesto.cancelado, paginas=hechas)
    elif orden.startswith("NATIVA:"):     # una llamada larga del motor que solo termina por su Cancelacion o plazo
        from legereocr import limites

        pagina = pagina_nativa_falsa()
        try:
            pagina.leer(np.zeros((8, 8, 3), np.uint8), 0, plazo_ms=int(float(orden.split(":")[1]) * 1000),
                        corte=limites.corte_trabajo())
            cortada = None
        except RuntimeError as exc:
            cortada = str(exc)
        _anotar(tarea, cortada=cortada, en_vuelo=pagina._en_vuelo, vivas=len(pagina._vivas))
    elif orden == "LIMITE":
        from legereocr.limites import SeguridadError
        raise SeguridadError(f"demasiadas páginas en {tarea['entrada']}")
    salida = Path(tarea["dir"]) / "resultado.json"
    salida.write_text(json.dumps({"sha256": hashlib.sha256(datos).hexdigest(), "pid": os.getpid(),
                                  "orden": orden, "tipo": tarea["tipo"], "params": tarea.get("params")}),
                      encoding="utf-8")
    return {"archivo": "resultado.json", "mime": "application/json", "paginas": 1}


def _anotar(tarea, **datos):
    ruta = os.environ.get("LEGERE_PRUEBA_CORTES")
    if ruta:
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": tarea["id"], "pid": os.getpid(), **datos}) + "\n")


class CancelacionFalsa:
    """Como ``tesela.Cancelacion``."""

    def __init__(self):
        self._bandera = threading.Event()

    def cancelar(self):
        self._bandera.set()

    @property
    def cancelada(self):
        return self._bandera.is_set()


class MotorLargo:
    """``tesela.Pagina`` falsa: la llamada dura hasta que se cancela o vence su plazo (como una hoja enorme)."""

    def __init__(self):
        self.dentro = threading.Event()

    def ocr(self, img, **kw):
        self.dentro.set()
        corte, limite = kw.get("cancelar"), time.monotonic() + (kw.get("plazo_ms") or 30_000) / 1000
        while time.monotonic() < limite:
            if corte is not None and corte.cancelada:
                raise RuntimeError("página: llamada cancelada")
            time.sleep(0.005)
        raise RuntimeError("página: plazo de la llamada vencido")

    def liberar(self):
        pass


def pagina_nativa_falsa(cancelacion=CancelacionFalsa):
    """``PaginaNativa`` de verdad sobre ``MotorLargo`` (sin extensión ni modelos)."""
    from legereocr.motores import pagina_nativa as pn

    pagina = object.__new__(pn.PaginaNativa)
    pagina._nativo, pagina._hilos, pagina._hilos_pool = MotorLargo(), 4, 2
    pagina._candado, pagina._en_vuelo, pagina._cerrado = threading.Lock(), 0, False
    pagina._libre = threading.Condition(pagina._candado)
    pagina._topes, pagina._reservado, pagina._vivas = [], 0, set()
    pagina._cancelacion, pagina._liberar_memoria = cancelacion, None
    return pagina


def iniciar_entorno(opciones):
    """Escribe el OPENBLAS_NUM_THREADS que ve el trabajador (ruta en LEGERE_PRUEBA_ENTORNO, heredada del padre)."""
    ruta = os.environ.get("LEGERE_PRUEBA_ENTORNO")
    if ruta:
        Path(ruta).write_text(os.environ.get("OPENBLAS_NUM_THREADS", "<nada>"), encoding="utf-8")
    return {"lastre": []}


# ----------------------------------------------------------------- motor nativo real con fallos inyectados

ANCHO_PANICO = 1237     # una página de este ancho hace que ``PaginaNativa.leer`` lance el pánico de pyo3


def iniciar_motor_con_panico(opciones):
    """El trabajador REAL (``Legere`` con ``LEGERE_MOTOR=pagina``) cuyo motor nativo lanza un pánico en las páginas de
    ``ANCHO_PANICO`` px de ancho: el de cualquier pánico de Rust que llegue a Python (hoy sin disparador conocido)."""
    from legereocr.motores import pagina_nativa
    from legereocr.servicio import trabajador

    estado = trabajador.iniciar(opciones)
    panico = type("PanicException", (BaseException,), {"__module__": "pyo3_runtime"})
    original = pagina_nativa.PaginaNativa.leer

    def leer(self, img, *args, **kwargs):
        if img.shape[1] == ANCHO_PANICO:
            raise panico("index out of bounds: the len is 3 but the index is 7")
        return original(self, img, *args, **kwargs)

    pagina_nativa.PaginaNativa.leer = leer
    return estado


# ----------------------------------------------------------------- el motor nativo de verdad, con contadores

def iniciar_sin_admision(opciones):
    """el trabajador REAL con la admisión por memoria de Legere apagada: lo que no cabe bajo el tope del
    job object lo decide Tesela (un error «sin memoria», no un aborto)."""
    from legereocr.motores import pagina_nativa
    from legereocr.servicio import trabajador

    pagina_nativa.MEMORIA_FIJA_LLAMADA = 0
    pagina_nativa.MEMORIA_POR_PIXEL = 0
    return trabajador.iniciar(opciones)


def procesar_con_contadores(tarea, estado):
    """``trabajador.procesar`` que además anota en ``LEGERE_PRUEBA_CONTADORES`` (una línea JSON por trabajo) el pid, los
    respaldos del motor nativo, el presupuesto en vuelo de Tesela y la memoria privada del proceso."""
    from legereocr.servicio import trabajador

    try:
        return trabajador.procesar(tarea, estado)
    finally:
        ruta = os.environ.get("LEGERE_PRUEBA_CONTADORES")
        if ruta:
            import tesela

            from legereocr import limites

            c = tesela.contadores()
            corte = limites.corte_trabajo()
            linea = {"pid": os.getpid(), "respaldos": dict(estado["legere"]._respaldos_nativa),
                     "privada_mb": round(trabajador.rss_mb(), 1), "cancelado": bool(corte and corte.cancelado),
                     **{k: c[k] for k in ("vuelo_usado_px", "vuelo_admitidas", "vuelo_esperando")}}
            try:        # cómo terminó la 1.ª página (la marca del corte nativo), antes de que la cola la borre
                pagina = json.loads((Path(tarea["dir"]) / "resultado.json").read_text(encoding="utf-8"))["paginas"][0]
                linea["error"] = pagina["diagnostico"].get("error")
                linea["marca"] = pagina["diagnostico"].get("tiempo_agotado")
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                pass
            with open(ruta, "a", encoding="utf-8") as f:
                f.write(json.dumps(linea) + "\n")
