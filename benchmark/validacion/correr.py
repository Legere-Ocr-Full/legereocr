"""Harness de validación fase 4: corre Legere sobre la muestra estratificada y mide.

Para cada documento de ``muestra.json`` ejecuta
``Legere(perfil="auto").analizar(ruta, paginas=slice(0, MAX_PAGINAS))`` (tope de
páginas para acotar el tiempo de la corrida; queda registrado en los parámetros)
y captura por documento: ok/excepción (tipo y mensaje), páginas procesadas y,
por página: nº de líneas, confianza media, ``origen_texto``, ``tiempo_ms`` y
``n_dudosas``. Agrega por documento, por categoría y global, junto con la RAM
pico del proceso (``GetProcessMemoryInfo``/``PeakWorkingSetSize`` vía ctypes) y
el tiempo total.

Robustez (requisitos del plan):

- Una excepción en un documento NO detiene la corrida: se captura, se registra
  su tipo y mensaje, y se sigue con el siguiente.
- Timeout blando por documento: si ``analizar`` tarda más de ``--timeout-blando``
  segundos se marca ``lento: true`` (el tope real es el slice de páginas; no se
  mata el proceso).
- La carga de modelos ONNX se paga en un calentamiento con una imagen sintética
  (cv2.putText, sin datos reales) ANTES de medir, para que el primer documento
  no cargue con los ~segundos de creación de sesiones y el antes/después de la
  fase de mejora compare solo pipeline.

Evidencia cualitativa (5 documentos: 2 escaneados, 1 nativo, 1 híbrido,
1 imagen): ``layout_texto`` a ``evidencia/<nombre>_layout.txt``, PDF buscable a
``evidencia/<nombre>_buscable.pdf`` y, para los 2 escaneados, render PNG de la
página 1 (``evidencia/<nombre>_p1.png``) para comparar visual vs texto.

Persistencia INCREMENTAL (lección de la corrida que murió sin dejar un solo
artefacto): nada se retiene hasta el final.

- Tras cerrar cada ``medir_documento`` su registro se APENDEA a un JSONL
  (``<salida>.jsonl``: una línea ``cabecera`` + una línea ``doc`` por
  documento), así una muerte dura (crash nativo, OOM, cierre de consola)
  conserva todas las mediciones ya hechas y el JSON final es re-ensamblable.
- La evidencia cualitativa se genera apenas el documento elegible termina
  (``SelectorEvidencia``): no se retiene NINGÚN ``Documento`` en memoria.
- ``resultados.json`` y el resumen se escriben de forma atómica (tmp+replace):
  jamás queda un JSON truncado a medias.

Salidas: ``resultados.json`` (global, por_categoria, por_doc, verificaciones,
evidencia), ``<salida>.jsonl`` incremental y ``RESUMEN-EJECUCION.md`` legible.
Re-ejecutable tal cual para el antes/después: ``--salida``, ``--resumen`` y
``--evidencia-dir`` permiten versionar corridas sin pisar la anterior
(p. ej. ``--salida resultados_antes.json --evidencia-dir evidencia_antes``).

Uso (desde cualquier cwd, SOLO LECTURA sobre el corpus):
  .venv\\Scripts\\python.exe benchmark\\validacion\\correr.py
  ... correr.py --max-paginas 10 --salida resultados_antes.json
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from legereocr import Legere, salidas                    # noqa: E402
from legereocr.hardware import detectar_hardware         # noqa: E402
from legereocr.ingesta import iterar_paginas             # noqa: E402

_log = logging.getLogger("benchmark.validacion")

MAX_PAGINAS = 10          # tope por documento (acota la corrida; va a parámetros)
TIMEOUT_BLANDO_S = 120.0  # por encima de esto el doc se marca "lento"
LADO_MAX_PNG = 1600       # las PNG de evidencia se reescalan a este lado máximo
MAX_MSG_ERROR = 300       # los mensajes de excepción se truncan a esto

# Cuotas de evidencia cualitativa: (rol, estrato de muestra.json, cuántos).
CUOTAS_EVIDENCIA = (("escaneado", "escaneado", 2), ("nativo", "nativo", 1),
                    ("hibrido", "hibrido", 1), ("imagen", "imagen", 1))


# ------------------------------ RAM pico (psapi) ------------------------------


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32),
                ("PageFaultCount", ctypes.c_uint32),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


if sys.platform == "win32":
    # argtypes/restype explícitos: sin ellos, en 64 bits el pseudo-handle de
    # GetCurrentProcess se trunca a c_int y la llamada falla en silencio.
    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _PSAPI = ctypes.WinDLL("psapi", use_last_error=True)
    _KERNEL32.GetCurrentProcess.restype = ctypes.c_void_p
    _PSAPI.GetProcessMemoryInfo.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), ctypes.c_uint32]
    _PSAPI.GetProcessMemoryInfo.restype = ctypes.c_int


def ram_pico_mb() -> float | None:
    """RAM pico del proceso (PeakWorkingSetSize) en MB; None fuera de Windows."""
    if sys.platform != "win32":
        return None
    contadores = _PROCESS_MEMORY_COUNTERS()
    contadores.cb = ctypes.sizeof(contadores)
    if not _PSAPI.GetProcessMemoryInfo(_KERNEL32.GetCurrentProcess(),
                                       ctypes.byref(contadores), contadores.cb):
        return None
    return round(contadores.PeakWorkingSetSize / (1024 * 1024), 1)


# ------------------------------- calentamiento -------------------------------


def calentar_motores(motor: Legere) -> float:
    """Carga las sesiones ONNX con una imagen sintética; devuelve los segundos.

    Texto sintético con cv2.putText (cero datos reales): dispara detección,
    orientación de línea y reconocimiento, de modo que el primer documento real
    no pague la creación de sesiones y las métricas comparen solo pipeline.
    """
    t0 = time.perf_counter()
    img = np.full((400, 1400, 3), 255, np.uint8)
    for i, texto in enumerate(("Calentamiento de motores LegereOCR",
                               "Texto sintetico de prueba 0123456789",
                               "No contiene datos reales de la carpeta local de datos")):
        cv2.putText(img, texto, (40, 110 + 110 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3, cv2.LINE_AA)
    ok, buffer = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("no se pudo codificar la imagen de calentamiento")
    with tempfile.TemporaryDirectory(prefix="legere_warmup_") as carpeta:
        ruta = Path(carpeta) / "calentamiento.png"
        ruta.write_bytes(buffer.tobytes())
        doc = motor.analizar(ruta)
    if not any(linea.texto for pagina in doc.paginas for linea in pagina.lineas):
        _log.warning("el calentamiento no reconoció texto (¿modelos corruptos?)")
    return round(time.perf_counter() - t0, 2)


# ------------------------------ corrida por doc ------------------------------


def medir_documento(motor: Legere, item: dict, max_paginas: int,
                    timeout_s: float) -> tuple[dict, object | None]:
    """Analiza UN documento y devuelve (registro de métricas, Documento | None).

    Jamás propaga la excepción: queda registrada con tipo y mensaje.
    """
    ruta = item["ruta"]
    registro = {
        "nombre": Path(ruta).name,
        "carpeta": item.get("carpeta", ""),
        "categoria": item.get("categoria", "desconocida"),
        "estrato": item.get("estrato", ""),
        "ruta": ruta,
        "ok": False,
        "error_tipo": None,
        "error_msg": None,
        "lento": False,
        "tiempo_doc_s": 0.0,
        "paginas": [],
    }
    t0 = time.perf_counter()
    doc = None
    try:
        doc = motor.analizar(ruta, paginas=slice(0, max_paginas))
        registro["ok"] = True
    except Exception as exc:                       # noqa: BLE001 — el harness registra y sigue
        registro["error_tipo"] = type(exc).__name__
        registro["error_msg"] = str(exc)[:MAX_MSG_ERROR]
    registro["tiempo_doc_s"] = round(time.perf_counter() - t0, 2)
    registro["lento"] = registro["tiempo_doc_s"] > timeout_s

    if doc is not None:
        registro["paginas"] = [_metricas_pagina(p) for p in doc.paginas]
    _agregar_doc(registro)
    return registro, doc


def _metricas_pagina(pagina) -> dict:
    diag = pagina.diagnostico or {}
    confianzas = [ln.confianza for ln in pagina.lineas]
    metricas = {
        "indice": pagina.indice,
        "origen_texto": pagina.origen_texto,
        "n_lineas": len(pagina.lineas),
        "confianza_media": round(float(np.mean(confianzas)), 4) if confianzas else None,
        "tiempo_ms": round(pagina.tiempo_ms, 1),
        "n_dudosas": int(diag.get("n_dudosas", 0)),
        "dpi_efectivo": diag.get("dpi_efectivo", 0),
        # señales nuevas del pipeline (None/0 en corridas previas a fase 4-mejoras)
        "dpi_deteccion": diag.get("dpi_deteccion"),
        "n_volteadas": diag.get("n_volteadas", 0),
        "n_conf_baja": diag.get("n_conf_baja", 0),
        "prop_conf_baja": diag.get("prop_conf_baja"),
        # señales fase 5 (None/0 en corridas previas): re-OCR selectivo de dudosas
        # y tope de MPx en imágenes sueltas
        "n_reocr_intentadas": int(diag.get("n_reocr_intentadas", 0)),
        "n_reocr_mejoradas": int(diag.get("n_reocr_mejoradas", 0)),
        "n_reocr_rescatadas": int(diag.get("n_reocr_rescatadas", 0)),
        "ms_reocr": (diag.get("tiempos_ms") or {}).get("reocr"),
        "escala_carga": diag.get("escala_carga"),
    }
    if "error" in diag:
        metricas["error"] = str(diag["error"])[:MAX_MSG_ERROR]
    return metricas


def _agregar_doc(registro: dict) -> None:
    """Calcula los agregados del documento a partir de sus páginas."""
    paginas = registro["paginas"]
    ocr = [p for p in paginas if p["origen_texto"] == "ocr" and "error" not in p]
    lineas_ocr = sum(p["n_lineas"] for p in ocr)
    suma_conf = sum(p["confianza_media"] * p["n_lineas"]
                    for p in ocr if p["confianza_media"] is not None)
    registro.update({
        "paginas_procesadas": len(paginas),
        "paginas_ocr": sum(1 for p in paginas if p["origen_texto"] == "ocr"),
        "paginas_nativas": sum(1 for p in paginas if p["origen_texto"] == "nativo"),
        "paginas_con_error": sum(1 for p in paginas if "error" in p),
        "paginas_ocr_sin_lineas": sum(1 for p in ocr if p["n_lineas"] == 0),
        "lineas_total": sum(p["n_lineas"] for p in paginas),
        "dudosas_total": sum(p["n_dudosas"] for p in paginas),
        "confianza_media_ocr": round(suma_conf / lineas_ocr, 4) if lineas_ocr else None,
        "ms_pipeline_total": round(sum(p["tiempo_ms"] for p in paginas), 1),
    })


# -------------------------------- agregados ----------------------------------


def agregar_categoria(docs: list[dict]) -> dict:
    """Agregados de una categoría a partir de los registros por documento."""
    paginas = [p for d in docs for p in d["paginas"]]
    paginas_sin_error = [p for p in paginas if "error" not in p]
    ocr = [p for p in paginas_sin_error if p["origen_texto"] == "ocr"]
    lineas_ocr = sum(p["n_lineas"] for p in ocr)
    suma_conf = sum(p["confianza_media"] * p["n_lineas"]
                    for p in ocr if p["confianza_media"] is not None)
    errores = Counter(d["error_tipo"] for d in docs if d["error_tipo"])
    n_paginas = len(paginas_sin_error)
    return {
        "docs": len(docs),
        "docs_ok": sum(1 for d in docs if d["ok"]),
        "docs_lentos": sum(1 for d in docs if d["lento"]),
        "errores": dict(errores),
        "paginas": n_paginas,
        "paginas_ocr": len(ocr),
        "paginas_nativas": sum(1 for p in paginas_sin_error
                               if p["origen_texto"] == "nativo"),
        "paginas_con_error": len(paginas) - n_paginas,
        "paginas_ocr_sin_lineas": sum(1 for p in ocr if p["n_lineas"] == 0),
        "lineas": sum(p["n_lineas"] for p in paginas_sin_error),
        "lineas_por_pagina": round(sum(p["n_lineas"] for p in paginas_sin_error)
                                   / n_paginas, 1) if n_paginas else None,
        "dudosas": sum(p["n_dudosas"] for p in paginas_sin_error),
        "confianza_media_ocr": round(suma_conf / lineas_ocr, 4) if lineas_ocr else None,
        "ms_por_pagina": round(sum(p["tiempo_ms"] for p in paginas_sin_error)
                               / n_paginas, 1) if n_paginas else None,
        "tiempo_total_s": round(sum(d["tiempo_doc_s"] for d in docs), 2),
    }


def verificar_coherencia(por_doc: list[dict]) -> dict:
    """Chequeos automáticos de coherencia de los números (autorrevisión).

    - Una página nativa con confianza != 1.0 es una incoherencia del pipeline.
    - Una página OCR con 0 líneas en un doc escaneado/imagen es sospechosa
      (¿página en blanco real o detección fallida?): se lista para inspección.
    - Un doc de categoría "nativo" con páginas OCR no es error (el inventario
      solo sondeó 2 páginas) pero se deja constancia.
    """
    sospechas = {
        "paginas_nativas_conf_distinta_1": [],
        "paginas_ocr_sin_lineas": [],
        "docs_nativos_con_paginas_ocr": [],
        "paginas_con_error": [],
        "docs_lentos": [],
        "docs_escaneados_sin_texto_alguno": [],
    }
    for d in por_doc:
        etiqueta = f"{d['carpeta']}/{d['nombre']}"
        if d["lento"]:
            sospechas["docs_lentos"].append(
                {"doc": etiqueta, "tiempo_doc_s": d["tiempo_doc_s"]})
        if d["categoria"] == "nativo" and d.get("paginas_ocr", 0) > 0:
            sospechas["docs_nativos_con_paginas_ocr"].append(
                {"doc": etiqueta, "paginas_ocr": d["paginas_ocr"]})
        if (d["categoria"] in ("escaneado", "imagen") and d["ok"]
                and d.get("lineas_total", 0) == 0):
            sospechas["docs_escaneados_sin_texto_alguno"].append(etiqueta)
        for p in d["paginas"]:
            donde = {"doc": etiqueta, "pagina": p["indice"]}
            if "error" in p:
                sospechas["paginas_con_error"].append({**donde, "error": p["error"]})
                continue
            if (p["origen_texto"] == "nativo" and p["n_lineas"] > 0
                    and p["confianza_media"] != 1.0):
                sospechas["paginas_nativas_conf_distinta_1"].append(
                    {**donde, "confianza_media": p["confianza_media"]})
            if (p["origen_texto"] == "ocr" and p["n_lineas"] == 0
                    and d["categoria"] in ("escaneado", "imagen", "hibrido")):
                sospechas["paginas_ocr_sin_lineas"].append(donde)
    return sospechas


# --------------------------------- evidencia ---------------------------------


def _nombre_evidencia(ruta: str, usados: set[str]) -> str:
    """Nombre ASCII seguro y único para los archivos de evidencia."""
    base = unicodedata.normalize("NFKD", Path(ruta).stem)
    base = base.encode("ascii", "ignore").decode("ascii")
    base = "".join(c if c.isalnum() or c in "._-" else "_" for c in base)
    base = "_".join(filter(None, base.split("_")))[:60] or "doc"
    if base.lower() in usados:
        base = f"{base}_{hashlib.sha1(ruta.encode('utf-8')).hexdigest()[:6]}"
    usados.add(base.lower())
    return base


def _guardar_png_pagina1(ruta_doc: str, destino: Path) -> None:
    """Renderiza la página 1 del documento (vía ingesta) y la guarda como PNG."""
    cruda = next(iter(iterar_paginas(ruta_doc, paginas=slice(0, 1))))
    try:
        img = cruda.cargar_imagen()
        lado = max(img.shape[:2])
        if lado > LADO_MAX_PNG:
            factor = LADO_MAX_PNG / lado
            img = cv2.resize(img, None, fx=factor, fy=factor,
                             interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(".png", img)
        if not ok:
            raise RuntimeError("cv2.imencode devolvió False")
        destino.write_bytes(buffer.tobytes())   # tolera rutas no ASCII en Windows
    finally:
        cruda.liberar_imagen()


class SelectorEvidencia:
    """Evidencia cualitativa INCREMENTAL: se genera apenas el doc elegible termina.

    Cuotas por estrato (``CUOTAS_EVIDENCIA``), preferencia por docs ok CON
    texto, en orden de muestra (misma selección que la versión por lotes).
    Generar en el momento evita retener los ``Documento`` de toda la corrida
    en memoria y garantiza que una muerte dura conserve la evidencia ya hecha.
    ``completar`` cubre al final los estratos cortos con docs ok SIN texto
    (re-análisis puntual: mejor evidencia degradada que ninguna).
    """

    def __init__(self, destino: Path, activo: bool = True):
        self._destino = destino
        self._activo = activo
        self._cupos = {estrato: cuota for _, estrato, cuota in CUOTAS_EVIDENCIA}
        self._roles = {estrato: rol for rol, estrato, _ in CUOTAS_EVIDENCIA}
        self._usados: set[str] = set()
        self.eventos: list[dict] = []

    def ofrecer(self, registro: dict, doc: object | None) -> None:
        """Genera la evidencia del doc AHORA si su estrato aún tiene cupo."""
        if (not self._activo or doc is None or not registro.get("ok")
                or registro.get("lineas_total", 0) == 0
                or self._cupos.get(registro.get("estrato", ""), 0) <= 0):
            return
        self._cupos[registro["estrato"]] -= 1
        self._generar(self._roles[registro["estrato"]], registro, doc)

    def completar(self, por_doc: list[dict], motor: Legere, max_paginas: int) -> None:
        """Último recurso para estratos cortos: re-analiza docs ok sin texto."""
        if not self._activo:
            return
        for _, estrato, cuota in CUOTAS_EVIDENCIA:
            candidatos = [d for d in por_doc
                          if d["ok"] and d["estrato"] == estrato
                          and d.get("lineas_total", 0) == 0]
            for registro in candidatos[:self._cupos.get(estrato, 0)]:
                try:
                    doc = motor.analizar(registro["ruta"],
                                         paginas=slice(0, max_paginas))
                except Exception as exc:           # noqa: BLE001 — evidencia jamás tumba la corrida
                    _log.warning("evidencia degradada de %r falló: %s",
                                 registro["nombre"], exc)
                    continue
                self._cupos[estrato] -= 1
                self._generar(self._roles[estrato], registro, doc)
            if self._cupos.get(estrato, 0) > 0:
                _log.warning("evidencia: estrato %r quedó corto (faltan %d)",
                             estrato, self._cupos[estrato])

    def _generar(self, rol: str, reg: dict, doc: object) -> None:
        """Vuelca layout_texto + PDF buscable (+ PNG p1 de los escaneados)."""
        self._destino.mkdir(parents=True, exist_ok=True)
        nombre = _nombre_evidencia(reg["ruta"], self._usados)
        evento = {"rol": rol, "doc": f"{reg['carpeta']}/{reg['nombre']}",
                  "archivos": [], "errores": []}
        pasos = [("layout", self._destino / f"{nombre}_layout.txt",
                  lambda destino: destino.write_text(
                      salidas.layout_texto(doc), encoding="utf-8", newline="\n")),
                 ("pdf_buscable", self._destino / f"{nombre}_buscable.pdf",
                  lambda destino: salidas.pdf_buscable(doc, reg["ruta"], destino))]
        if rol == "escaneado":
            pasos.append(("png_p1", self._destino / f"{nombre}_p1.png",
                          lambda destino: _guardar_png_pagina1(reg["ruta"], destino)))
        for paso, destino, accion in pasos:
            try:
                accion(destino)
                evento["archivos"].append(str(destino))
            except Exception as exc:               # noqa: BLE001 — evidencia jamás tumba la corrida
                evento["errores"].append(f"{paso}: {type(exc).__name__}: "
                                         f"{str(exc)[:MAX_MSG_ERROR]}")
        self.eventos.append(evento)
        print(f"  evidencia [{rol}] {nombre}: {len(evento['archivos'])} archivos"
              + (f", {len(evento['errores'])} errores" if evento["errores"] else ""))


# --------------------------- persistencia robusta ----------------------------


def _escribir_atomico(destino: Path, texto: str) -> None:
    """Escritura atómica (tmp + replace): jamás deja un archivo a medias."""
    tmp = destino.with_name(destino.name + ".tmp")
    tmp.write_text(texto, encoding="utf-8", newline="\n")
    tmp.replace(destino)


def _apendear_jsonl(ruta: Path, objeto: dict) -> None:
    """Apendea una línea JSON y la fuerza a disco (sobrevive a muertes duras)."""
    with open(ruta, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(objeto, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------- resumen ----------------------------------


def _fmt(valor, plantilla="{}") -> str:
    return plantilla.format(valor) if valor is not None else "—"


def escribir_resumen(resultados: dict, destino: Path) -> None:
    """Markdown legible de la corrida (escritura atómica al final)."""
    g = resultados["global"]
    hw, perfil = g["hardware"], g["perfil"]
    lineas = [
        "# Resumen de ejecución — validación fase 4 (v0.1)",
        "",
        f"- Fecha: {g['fecha']}  ·  pipeline {g['version_pipeline']}"
        + (f"  ·  etiqueta `{g['etiqueta']}`" if g.get("etiqueta") else ""),
        f"- Máquina: {hw['nombre_cpu']} ({hw['nucleos_fisicos']} núcleos, "
        f"{hw['ram_total_mb']} MB RAM)  ·  perfil `{perfil['nombre']}` "
        f"(det `{perfil['det_modelo']}`, rec `{perfil['rec_modelo']}`, "
        f"workers {perfil['workers']})",
        f"- Parámetros: tope {g['parametros']['max_paginas']} páginas/doc, "
        f"timeout blando {g['parametros']['timeout_blando_s']:.0f} s, "
        f"muestra `{g['parametros']['muestra']}` "
        f"(semilla {g['parametros']['semilla']})",
        f"- Corrida: {g['docs_ok']}/{g['docs_total']} docs ok · "
        f"{g['paginas_procesadas']} páginas ({g['paginas_ocr']} OCR / "
        f"{g['paginas_nativas']} nativas / {g['paginas_con_error']} con error) · "
        f"{g['lineas_total']} líneas · {g['tiempo_total_s']} s "
        f"(+{g['calentamiento_s']} s de calentamiento) · "
        f"RAM pico {_fmt(g['ram_pico_mb'], '{} MB')}",
        "",
        "## Por categoría",
        "",
        "| Categoría | Docs ok | Páginas (ocr/nat/err) | Líneas/pág | "
        "Conf. media OCR | ms/pág | Págs OCR vacías | Errores |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for nombre, c in sorted(resultados["por_categoria"].items()):
        errores = ", ".join(f"{t}×{n}" for t, n in c["errores"].items()) or "—"
        lineas.append(
            f"| {nombre} | {c['docs_ok']}/{c['docs']} | "
            f"{c['paginas']} ({c['paginas_ocr']}/{c['paginas_nativas']}/"
            f"{c['paginas_con_error']}) | {_fmt(c['lineas_por_pagina'])} | "
            f"{_fmt(c['confianza_media_ocr'])} | {_fmt(c['ms_por_pagina'])} | "
            f"{c['paginas_ocr_sin_lineas']} | {errores} |")

    lineas += ["", "## Verificaciones de coherencia", ""]
    avisos = resultados["verificaciones"]
    etiquetas = {
        "paginas_nativas_conf_distinta_1":
            "Páginas NATIVAS con confianza ≠ 1.0 (incoherencia del pipeline)",
        "paginas_ocr_sin_lineas":
            "Páginas OCR con 0 líneas en docs escaneados/imagen/híbridos (sospechosas)",
        "docs_nativos_con_paginas_ocr":
            "Docs categoría `nativo` con páginas OCR (esperable: el inventario sondeó 2 págs)",
        "paginas_con_error": "Páginas con error en su diagnóstico",
        "docs_lentos": "Docs por encima del timeout blando",
        "docs_escaneados_sin_texto_alguno":
            "Docs escaneados/imagen SIN una sola línea (muy sospechosos)",
    }
    for clave, etiqueta in etiquetas.items():
        items = avisos.get(clave, [])
        lineas.append(f"- {etiqueta}: **{len(items)}**")
        for item in items[:10]:
            lineas.append(f"  - `{json.dumps(item, ensure_ascii=False, default=str)}`")
        if len(items) > 10:
            lineas.append(f"  - … y {len(items) - 10} más (ver resultados.json)")

    lineas += ["", "## Evidencia cualitativa", ""]
    for ev in resultados["evidencia"]:
        archivos = ", ".join(f"`{Path(a).name}`" for a in ev["archivos"]) or "—"
        lineas.append(f"- [{ev['rol']}] {ev['doc']}: {archivos}")
        for err in ev["errores"]:
            lineas.append(f"  - ERROR: {err}")

    lineas += ["", "## Por documento", "",
               "| Doc | Categoría | Ok | Págs (ocr/nat) | Líneas | Dudosas | "
               "Conf OCR | t doc (s) | Error |",
               "|---|---|---|---|---|---|---|---|---|"]
    for d in resultados["por_doc"]:
        nombre = d["nombre"] if len(d["nombre"]) <= 40 else d["nombre"][:37] + "..."
        error = f"{d['error_tipo']}" if d["error_tipo"] else "—"
        lento = " ⏱" if d["lento"] else ""
        lineas.append(
            f"| {nombre} | {d['categoria']} | {'sí' if d['ok'] else 'NO'}{lento} | "
            f"{d['paginas_procesadas']} ({d['paginas_ocr']}/{d['paginas_nativas']}) | "
            f"{d['lineas_total']} | {d['dudosas_total']} | "
            f"{_fmt(d['confianza_media_ocr'])} | {d['tiempo_doc_s']} | {error} |")

    _escribir_atomico(destino, "\n".join(lineas) + "\n")


# ----------------------------------- main ------------------------------------


def correr(args: argparse.Namespace) -> dict:
    muestra_ruta = Path(args.muestra)
    datos_muestra = json.loads(muestra_ruta.read_text(encoding="utf-8"))
    items = datos_muestra["muestra"]
    print(f"Muestra: {len(items)} documentos ({muestra_ruta})")

    modelos_dir = RAIZ / "modelos"
    motor = Legere(perfil="auto", modelos_dir=modelos_dir)
    print(f"Perfil efectivo: {motor.perfil.nombre} (workers={motor.perfil.workers}, "
          f"det={motor.perfil.det_modelo}, rec={motor.perfil.rec_modelo})")

    hw = detectar_hardware()
    parametros = {
        "max_paginas": args.max_paginas,
        "timeout_blando_s": args.timeout_blando,
        "muestra": str(muestra_ruta),
        "semilla": datos_muestra.get("semilla"),
        "perfil_solicitado": "auto",
    }
    salida = AQUI / args.salida
    jsonl = salida.with_suffix(".jsonl")
    # Cabecera del JSONL: el archivo es autocontenido y re-ensamblable aunque
    # la corrida muera a mitad (cada doc se apendea al cerrar su medición).
    jsonl.write_text(json.dumps(
        {"tipo": "cabecera",
         "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "etiqueta": args.etiqueta,
         "version_pipeline": __import__("legereocr").__version__,
         "parametros": parametros, "perfil": asdict(motor.perfil),
         "hardware": hw}, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8", newline="\n")

    ram_inicial = ram_pico_mb()
    calentamiento_s = calentar_motores(motor)
    print(f"Calentamiento (carga de sesiones ONNX): {calentamiento_s} s")

    selector = SelectorEvidencia(AQUI / args.evidencia_dir,
                                 activo=not args.sin_evidencia)
    t0 = time.perf_counter()
    por_doc: list[dict] = []
    for i, item in enumerate(items, 1):
        registro, doc = medir_documento(motor, item, args.max_paginas,
                                        args.timeout_blando)
        registro["ram_pico_mb_acumulada"] = ram_pico_mb()
        _apendear_jsonl(jsonl, {"tipo": "doc", **registro})
        por_doc.append(registro)
        estado = (f"ok {registro['paginas_procesadas']} págs "
                  f"{registro['lineas_total']} líneas" if registro["ok"]
                  else f"ERROR {registro['error_tipo']}")
        lento = " [LENTO]" if registro["lento"] else ""
        print(f"[{i:2d}/{len(items)}] {registro['categoria']:<14} "
              f"{registro['nombre'][:48]:<48} {estado} "
              f"({registro['tiempo_doc_s']} s){lento}", flush=True)
        selector.ofrecer(registro, doc)   # evidencia AHORA; no se retiene el doc
        del doc
    tiempo_total_s = round(time.perf_counter() - t0, 2)

    selector.completar(por_doc, motor, args.max_paginas)
    eventos_evidencia = selector.eventos
    categorias = sorted({d["categoria"] for d in por_doc})
    por_categoria = {c: agregar_categoria([d for d in por_doc if d["categoria"] == c])
                     for c in categorias}
    paginas_planas = [p for d in por_doc for p in d["paginas"]]

    resultados = {
        "global": {
            "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "etiqueta": args.etiqueta,
            "version_pipeline": __import__("legereocr").__version__,
            "parametros": parametros,
            "perfil": asdict(motor.perfil),
            "hardware": hw,
            "docs_total": len(por_doc),
            "docs_ok": sum(1 for d in por_doc if d["ok"]),
            "docs_con_error": sum(1 for d in por_doc if not d["ok"]),
            "docs_lentos": sum(1 for d in por_doc if d["lento"]),
            "paginas_procesadas": len(paginas_planas),
            "paginas_ocr": sum(1 for p in paginas_planas
                               if p["origen_texto"] == "ocr" and "error" not in p),
            "paginas_nativas": sum(1 for p in paginas_planas
                                   if p["origen_texto"] == "nativo" and "error" not in p),
            "paginas_con_error": sum(1 for p in paginas_planas if "error" in p),
            "lineas_total": sum(p["n_lineas"] for p in paginas_planas),
            "dudosas_total": sum(p["n_dudosas"] for p in paginas_planas),
            "calentamiento_s": calentamiento_s,
            "tiempo_total_s": tiempo_total_s,
            "ram_inicial_mb": ram_inicial,
            "ram_pico_mb": ram_pico_mb(),
        },
        "por_categoria": por_categoria,
        "por_doc": por_doc,
        "verificaciones": verificar_coherencia(por_doc),
        "evidencia": eventos_evidencia,
    }

    _escribir_atomico(salida, json.dumps(resultados, ensure_ascii=False, indent=1))
    resumen = AQUI / args.resumen
    escribir_resumen(resultados, resumen)
    g = resultados["global"]
    print(f"\nListo: {g['docs_ok']}/{g['docs_total']} docs ok, "
          f"{g['paginas_procesadas']} páginas, {g['lineas_total']} líneas, "
          f"{g['tiempo_total_s']} s, RAM pico {g['ram_pico_mb']} MB")
    print(f"Resultados: {salida} (+ incremental {jsonl.name})\nResumen:    {resumen}")
    return resultados


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Corre Legere sobre la muestra de validación y mide "
                    "(SOLO LECTURA sobre el corpus).")
    parser.add_argument("--muestra", default=str(AQUI / "muestra.json"),
                        help="ruta a muestra.json (def.: junto a este script)")
    parser.add_argument("--salida", default="resultados.json",
                        help="nombre del JSON de resultados (en benchmark/validacion/)")
    parser.add_argument("--resumen", default="RESUMEN-EJECUCION.md",
                        help="nombre del resumen markdown (en benchmark/validacion/)")
    parser.add_argument("--max-paginas", type=int, default=MAX_PAGINAS,
                        help=f"tope de páginas por documento (def.: {MAX_PAGINAS})")
    parser.add_argument("--timeout-blando", type=float, default=TIMEOUT_BLANDO_S,
                        help="segundos por doc a partir de los cuales se marca "
                             f"'lento' (def.: {TIMEOUT_BLANDO_S:.0f})")
    parser.add_argument("--etiqueta", default="",
                        help="etiqueta libre de la corrida (p. ej. 'antes-mejoras')")
    parser.add_argument("--evidencia-dir", default="evidencia",
                        help="carpeta de evidencia (en benchmark/validacion/)")
    parser.add_argument("--sin-evidencia", action="store_true",
                        help="no generar layout/PDF/PNG de evidencia")
    args = parser.parse_args(argv)

    # Un nombre de archivo fuera de cp1252 en un print NO debe matar la corrida.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    resultados = correr(args)
    return 0 if resultados["global"]["docs_total"] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
