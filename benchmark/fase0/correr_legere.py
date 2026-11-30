"""Corre LegereOCR sobre TODO el corpus fase 0 en 4 configuraciones y guarda
texto + confianzas por línea + tiempos (SIN calcular CER: eso es de la síntesis).

Configuraciones (ablaciones; mismas imágenes, misma máquina, mismo proceso):

  legere-default    perfil tal cual (re-OCR on, pre on, FP32) — OJO: con
                    nivel 2 APAGADO por ENV_BASE (atribución de ablaciones)
  legere-sin-reocr  LEGERE_REOCR=0  -> cuánto aporta el re-OCR selectivo
  legere-int8       LEGERE_INT8=1   -> paridad del rec INT8 QDQ contra GT
                                       (det sigue FP32: no hay det_int8.onnx)
  legere-sin-pre    LEGERE_PRE=0    -> sin pre.corregir (ni deskew ni recetas;
                                       el diagnóstico se calcula igual)
  legere-nivel2     LEGERE_NIVEL2=1 -> el DEFAULT REAL del producto (escalafón
                                       activo; post-fase 6.5 el disparador SÍ se
                                       abre en este corpus)

El perfil "auto" se resuelve UNA sola vez y su nombre base se fija para las
cuatro configs: auto depende de la RAM libre del momento (minimo/equilibrado
en esta laptop) y aquí la comparabilidad entre configs manda. Lo resuelto
queda registrado en ``perfil_auto_resuelto``.

Por imagen y config se guarda:
  - ``texto``: el texto del producto (líneas confiables en orden de lectura,
    política exacta de ``Legere.texto``) — sobre esto medirá CER la síntesis;
  - ``lineas``: TODAS las líneas con texto (confiables + dudosas) con
    (texto, confianza, caja, orden, dudosa) — pares de calibración y
    alineación posicional contra el GT;
  - ``tiempo_ms`` (pared de ``analizar``), ``tiempo_pagina_ms`` (del pipeline;
    la diferencia delata ingesta lenta o backpressure por RAM) y el
    ``diagnostico`` completo de la página (incluye ``tiempos_ms`` por etapa).

Determinismo: el pipeline no tiene RNG; mismas imágenes en el mismo orden
(manifest → limpia/leve/media/fuerte), perfil fijado, TODA variable LEGERE_*
externa se retira antes de empezar (se reporta) y solo se inyectan
``ENV_BASE`` + las palancas de cada config. ``ENV_BASE`` apaga el escalafón
nivel 2 (``LEGERE_NIVEL2=0``): está en desarrollo paralelo con experimento GT
propio (exp_nivel2.py) y dispararía justo en media/fuerte. La sección
``repeticiones`` re-corre un subconjunto fijo 2 veces por config: varianza de
tiempos y verificación de que texto y confianzas salen idénticos (los números
de tiempo afirmables son los repetidos, no los de una corrida única).
``hash_codigo`` ancla la versión exacta del paquete medido; ``--paquete DIR``
permite importar una copia congelada (``DIR/legereocr``) inmune a ediciones
concurrentes del repo a mitad de corrida.

Salidas (gitignoradas con benchmark/fase0/):
  resultados_legere.json    consolidado (metadatos + agregados + resultados)
  resultados_legere.jsonl   registro incremental (respaldo ante cortes)

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\correr_legere.py             # todo (~1-2 h)
  ... correr_legere.py --n 1 --sin-repeticiones                            # humo
  ... correr_legere.py --configs legere-default,legere-int8
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
# --paquete se procesa ANTES de importar legereocr: permite medir una copia
# CONGELADA del paquete (p. ej. benchmark/fase0/_paquete_medido) inmune a
# ediciones concurrentes del repo durante una corrida de ~1 h. Sin la opción
# se mide el paquete del repo, como siempre.
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--paquete", type=Path, default=None)
_DIR_PAQUETE = (_pre_parser.parse_known_args()[0].paquete or RAIZ).resolve()
sys.path.insert(0, str(_DIR_PAQUETE))

import legereocr                                              # noqa: E402
from legereocr import Legere, __version__ as VERSION_LEGERE   # noqa: E402
from legereocr.hardware import detectar_hardware, ram_disponible_mb  # noqa: E402
from legereocr.perfiles import resolver_perfil                # noqa: E402
from legereocr.post import lineas_confiables                  # noqa: E402

RUTA_PAQUETE = Path(legereocr.__file__).resolve().parent
AQUI = Path(__file__).resolve().parent
DIR_CORPUS = AQUI / "corpus"
MODELOS = Path(os.environ.get("LEGERE_MODELOS_DIR") or RAIZ / "modelos")
VARIANTES = ("limpia", "leve", "media", "fuerte")

# Palancas BASE de TODAS las configs: el escalafón de página nivel 2 está en
# desarrollo paralelo (tiene experimento GT propio, exp_nivel2.py) y dispararía
# justo en media/fuerte, contaminando la atribución de re-OCR/pre/INT8 con un
# reintento agresivo no validado. Estas 4 corridas miden el pipeline v0.1
# estable; en un paquete sin la palanca la variable es inerte.
ENV_BASE = {"LEGERE_NIVEL2": "0", "LEGERE_ARENA": "0"}  # ARENA=0: RAM plana (RAM plana); no cambia el texto

# nombre de config → palancas de entorno (todo otro LEGERE_* se retira antes)
# legere-nivel2 (revisión post-fase 6.5): el DEFAULT REAL del producto — pisa el
# LEGERE_NIVEL2=0 de ENV_BASE y deja el escalafón activo (Perfil.nivel2=True).
# Existe porque con el score "slow" el disparador prop_conf_baja>0.35 SÍ se
# abre en este corpus (5/172 páginas): legere-default ya no es lo que shippea
# el producto en esas páginas y la diferencia hay que medirla, no suponerla.
CONFIGS: dict[str, dict[str, str]] = {
    "legere-default": {},
    "legere-sin-reocr": {"LEGERE_REOCR": "0"},
    "legere-int8": {"LEGERE_INT8": "1"},
    "legere-sin-pre": {"LEGERE_PRE": "0"},
    "legere-nivel2": {"LEGERE_NIVEL2": "1"},
    # escalada selectiva (opt-in): páginas con prop_conf_baja > umbral se repiten con det_server
    "legere-nivel2-escalar": {"LEGERE_NIVEL2": "1", "LEGERE_ESCALAR": "1"},
    "legere-nivel2-sinfoto": {"LEGERE_NIVEL2": "1", "LEGERE_FOTO": "0"},
    # det_mobile dentro del MISMO perfil base (en el servidor = maximo): mide
    # contra GT si el detector ligero pierde calidad respecto a det_server, que
    # es lo único que falta para hacerlo el default de maximo (gana ~0.6 s/pág).
    "legere-detmobile": {"LEGERE_DET_MODELO": "det_mobile"},
}

# Una imagen cuyo wall-time excede al del pipeline por más de esto trae espera
# externa (backpressure de RAM, disco frío, proceso competidor): se marca.
UMBRAL_ESPERA_MS = 5000.0


# ------------------------------ utilidades ------------------------------

def _hash_codigo() -> str:
    """sha256 (truncado) de los .py del paquete IMPORTADO: ancla lo medido."""
    h = hashlib.sha256()
    for ruta in sorted(RUTA_PAQUETE.rglob("*.py")):
        h.update(ruta.relative_to(RUTA_PAQUETE).as_posix().encode())
        h.update(ruta.read_bytes())
    return h.hexdigest()[:16]


def _procesos_paddle() -> int:
    """Procesos python de .venv-paddle vivos (compiten por CPU en esta máquina).

    Solo diagnóstico de contexto: -1 si la consulta falla. La corrida Paddle
    del mismo workflow comparte laptop; si corre a la vez, los tiempos de
    AMBOS benchmarks quedan contaminados y hay que repetir.
    """
    try:
        salida = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" "
             "| ForEach-Object { $_.CommandLine }"],
            capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return -1
    return sum(1 for linea in salida.splitlines()
               if "venv-paddle" in linea.lower())


def _sanear_entorno(env_config: dict[str, str]) -> None:
    """Retira toda LEGERE_* del entorno y pone base + palancas de la config."""
    for clave in [k for k in os.environ if k.startswith("LEGERE_")]:
        del os.environ[clave]
    os.environ.update({**ENV_BASE, **env_config})


def _perfil_a_dict(perfil) -> dict:
    """Campos del perfil efectivo que la síntesis necesita para interpretar."""
    return {
        "nombre": perfil.nombre, "det_modelo": perfil.det_modelo,
        "rec_modelo": perfil.rec_modelo, "int8": perfil.int8,
        "rec_int8": Path(perfil.rec_int8).name if perfil.rec_int8 else None,
        "det_int8": Path(perfil.det_int8).name if perfil.det_int8 else None,
        "workers": perfil.workers, "intra_op": perfil.intra_op,
        "rec_batch": perfil.rec_batch, "cv2_hilos": perfil.cv2_hilos,
        "arena": perfil.arena, "det_limite_lado": perfil.det_limite_lado,
        "det_dpi_min": perfil.det_dpi_min,
        "umbral_confianza": perfil.umbral_confianza, "reocr": perfil.reocr,
    }


# ------------------------------ medición ------------------------------

def medir_imagen(legere: Legere, item: dict, variante: str) -> dict:
    """OCR de una variante: texto del producto + todas las líneas + tiempos."""
    info = item["variantes"][variante]
    t0 = time.perf_counter()
    documento = legere.analizar(DIR_CORPUS / info["archivo"])
    tiempo_ms = (time.perf_counter() - t0) * 1000.0
    pagina = documento.paginas[0]

    n_dudosas = int(pagina.diagnostico.get("n_dudosas", 0) or 0)
    primera_dudosa = len(pagina.lineas) - n_dudosas
    lineas = [{"texto": linea.texto,
               "confianza": round(float(linea.confianza), 4),
               "caja": [round(float(v), 1) for v in linea.caja],
               "orden": linea.orden,
               "dudosa": i >= primera_dudosa}
              for i, linea in enumerate(pagina.lineas) if linea.texto]
    confiables = lineas_confiables(pagina)
    texto = "\n".join(linea.texto for linea in confiables if linea.texto)

    return {
        "id": item["id"], "variante": variante, "fuente": item["fuente"],
        "archivo": info["archivo"],
        "tiempo_ms": round(tiempo_ms, 1),
        "tiempo_pagina_ms": pagina.tiempo_ms,
        "n_lineas": len(pagina.lineas), "n_confiables": len(confiables),
        "texto": texto, "lineas": lineas,
        "diagnostico": pagina.diagnostico,
    }


def anomalias_de(registro: dict) -> list[str]:
    """Señales que la síntesis debe mirar antes de promediar esta imagen."""
    salida = []
    diag = registro["diagnostico"]
    if "error" in diag:
        salida.append(f"error_pagina:{diag['error'][:80]}")
    if registro["n_confiables"] == 0:
        salida.append("sin_lineas_confiables")
    if not registro["texto"].strip():
        salida.append("texto_vacio")
    angulo = diag.get("orientacion_grados", 0)
    if angulo:
        # el corpus entero está derecho: un 90/180/270 es un fallo de doc_ori
        salida.append(f"orientacion_{angulo}")
    espera = registro["tiempo_ms"] - (registro["tiempo_pagina_ms"] or 0.0)
    if espera > UMBRAL_ESPERA_MS:
        salida.append(f"espera_externa_{round(espera)}ms")
    return salida


def agregar(registros: list[dict]) -> dict:
    """Agregados de tiempo/calidad de una config (números de consola e informe)."""
    tiempos = [r["tiempo_ms"] for r in registros]
    por_variante = {}
    for variante in VARIANTES:
        grupo = [r["tiempo_ms"] for r in registros if r["variante"] == variante]
        if grupo:
            por_variante[variante] = {
                "n": len(grupo),
                "media_ms": round(statistics.fmean(grupo), 1),
                "mediana_ms": round(statistics.median(grupo), 1),
            }
    etapas: dict[str, list[float]] = {}
    for r in registros:
        for etapa, ms in (r["diagnostico"].get("tiempos_ms") or {}).items():
            etapas.setdefault(etapa, []).append(ms)
    confianzas = [r["diagnostico"].get("confianza_media") for r in registros]
    confianzas = [c for c in confianzas if c is not None]
    return {
        "n_imagenes": len(registros),
        "tiempo_total_s": round(sum(tiempos) / 1000.0, 1),
        "tiempo_medio_ms": round(statistics.fmean(tiempos), 1),
        "tiempo_mediana_ms": round(statistics.median(tiempos), 1),
        "por_variante": por_variante,
        "etapas_media_ms": {k: round(statistics.fmean(v), 1)
                            for k, v in sorted(etapas.items())},
        "n_lineas_total": sum(r["n_lineas"] for r in registros),
        "n_confiables_total": sum(r["n_confiables"] for r in registros),
        "n_dudosas_total": sum(int(r["diagnostico"].get("n_dudosas", 0) or 0)
                               for r in registros),
        "n_reocr_intentadas_total": sum(
            int(r["diagnostico"].get("n_reocr_intentadas", 0) or 0)
            for r in registros),
        "n_reocr_rescatadas_total": sum(
            int(r["diagnostico"].get("n_reocr_rescatadas", 0) or 0)
            for r in registros),
        "confianza_media_global": round(statistics.fmean(confianzas), 4)
        if confianzas else None,
    }


def correr_config(nombre: str, items: list[dict], perfil_base: str,
                  f_jsonl, previos: dict | None = None) -> tuple[dict, list[dict]]:
    """Una config completa: saneo de entorno, motor fresco, calentamiento y corpus.

    ``previos``: registros ya hechos de ESTA config (reanudación tras un corte:
    ``(id, variante) → registro`` leídos del JSONL incremental) — se saltan y
    se reutilizan tal cual; los textos son deterministas (verificado por las
    repeticiones), así que mezclar registros de dos procesos es sano.
    """
    previos = previos or {}
    _sanear_entorno(CONFIGS[nombre])
    contexto = {"ram_disponible_mb": ram_disponible_mb(),
                "procesos_paddle": _procesos_paddle()}
    legere = Legere(perfil=perfil_base, modelos_dir=MODELOS)
    pendientes = [(item, variante) for item in items for variante in VARIANTES
                  if (item["id"], variante) not in previos]

    calentamiento_ms = None
    if pendientes:
        # Calentamiento NO registrado: carga de sesiones ONNX + optimización
        # de grafo caen aquí; el tiempo de cada imagen es de régimen estable.
        t0 = time.perf_counter()
        legere.analizar(DIR_CORPUS / items[0]["variantes"]["limpia"]["archivo"])
        calentamiento_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    hechos = dict(previos)
    for n, (item, variante) in enumerate(pendientes, start=1):
        registro = medir_imagen(legere, item, variante)
        hechos[(item["id"], variante)] = registro
        f_jsonl.write(json.dumps({"config": nombre, **registro},
                                 ensure_ascii=False) + "\n")
        f_jsonl.flush()
        raras = anomalias_de(registro)
        print(f"  [{n:3d}/{len(pendientes)}] {registro['id']}__{variante:6s} "
              f"lineas={registro['n_confiables']:3d}/{registro['n_lineas']:3d} "
              f"conf={registro['diagnostico'].get('confianza_media') or 0:.3f} "
              f"{registro['tiempo_ms']:7.0f} ms"
              + (f"  !! {';'.join(raras)}" if raras else ""), flush=True)

    # registros SIEMPRE en orden de manifest (aunque la reanudación procesara
    # los pendientes en otro punto); anomalías recalculadas sobre el total.
    registros = [hechos[(item["id"], variante)]
                 for item in items for variante in VARIANTES
                 if (item["id"], variante) in hechos]
    anomalias = {}
    for registro in registros:
        raras = anomalias_de(registro)
        if raras:
            anomalias[f"{registro['id']}__{registro['variante']}"] = raras
    meta = {"env": CONFIGS[nombre], "perfil": _perfil_a_dict(legere.perfil),
            "calentamiento_ms": calentamiento_ms, "contexto": contexto,
            "agregados": agregar(registros), "anomalias": anomalias}
    if previos:
        meta["reanudado"] = {"previos": len(previos), "nuevos": len(pendientes)}
    del legere
    gc.collect()
    return meta, registros


# --------------------- repeticiones (varianza + determinismo) ---------------------

def repetir_subconjunto(nombres: list[str], items: list[dict], perfil_base: str,
                        principales: dict, n_bases: int, n_reps: int) -> dict:
    """Re-corre un subconjunto fijo ``n_reps`` veces por config.

    Da (a) varianza de tiempos entre corridas (lo único afirmable como tiempo)
    y (b) verificación de determinismo: texto y confianzas por línea deben ser
    IDÉNTICOS a la corrida principal.
    """
    subconjunto = items[:n_bases]
    salida: dict = {"fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "contexto": {"ram_disponible_mb": ram_disponible_mb(),
                                 "procesos_paddle": _procesos_paddle()},
                    "n_bases": len(subconjunto),
                    "n_imagenes": len(subconjunto) * len(VARIANTES),
                    "n_repeticiones": n_reps, "por_config": {}}
    for nombre in nombres:
        reps, difieren = [], []
        for rep in range(n_reps):
            _sanear_entorno(CONFIGS[nombre])
            legere = Legere(perfil=perfil_base, modelos_dir=MODELOS)
            legere.analizar(DIR_CORPUS /
                            subconjunto[0]["variantes"]["limpia"]["archivo"])
            tiempos, iguales = [], 0
            for item in subconjunto:
                for variante in VARIANTES:
                    registro = medir_imagen(legere, item, variante)
                    tiempos.append(registro["tiempo_ms"])
                    base = principales.get((nombre, item["id"], variante))
                    if base is None:
                        continue
                    if (registro["texto"] == base["texto"]
                            and [(l["texto"], l["confianza"]) for l in registro["lineas"]]
                            == [(l["texto"], l["confianza"]) for l in base["lineas"]]):
                        iguales += 1
                    else:
                        difieren.append(f"{item['id']}__{variante}#rep{rep + 1}")
            reps.append({"total_s": round(sum(tiempos) / 1000.0, 2),
                         "media_ms": round(statistics.fmean(tiempos), 1),
                         "identicas_a_principal":
                             f"{iguales}/{len(subconjunto) * len(VARIANTES)}"})
            del legere
            gc.collect()
        medias = [r["media_ms"] for r in reps]
        base_medias = [principales[(nombre, item["id"], variante)]["tiempo_ms"]
                       for item in subconjunto for variante in VARIANTES
                       if (nombre, item["id"], variante) in principales]
        if base_medias:
            medias = [round(statistics.fmean(base_medias), 1)] + medias
        salida["por_config"][nombre] = {
            "media_ms_por_corrida": medias,   # [principal, rep1, rep2, ...]
            "variacion_max_pct": round(
                (max(medias) - min(medias)) / min(medias) * 100.0, 1)
            if len(medias) > 1 and min(medias) > 0 else None,
            "repeticiones": reps,
            "no_deterministas": difieren,
        }
        print(f"  {nombre}: medias por corrida {medias} ms "
              f"(maximo desvio {salida['por_config'][nombre]['variacion_max_pct']} %), "
              f"{len(difieren)} no deterministas", flush=True)
    return salida


# ------------------------------ programa ------------------------------

def _solo_repeticiones(args, nombres: list[str], items: list[dict],
                       hash_actual: str) -> None:
    """Re-mide SOLO el subconjunto de repetición contra un informe existente.

    Para cuando la corrida principal compartió CPU con otros benchmarks del
    workflow (los textos no dependen de la carga; los tiempos sí): se repite
    el subconjunto con la máquina ya sola y la sección ``repeticiones`` del
    JSON se reemplaza (la anterior queda en ``repeticiones_historial``). El
    mismo perfil base y el mismo paquete congelado de la corrida principal
    son obligatorios — tiempos de otro código no son comparables.
    """
    informe = json.loads(args.salida.read_text(encoding="utf-8"))
    if informe["hash_codigo"]["inicio"] != hash_actual:
        sys.exit(f"--solo-reps: el paquete medido cambió "
                 f"({informe['hash_codigo']['inicio']} != {hash_actual}); "
                 "usa el mismo --paquete de la corrida principal")
    nombres = [n for n in nombres if n in informe["configs"]]
    principales = {(r["config"], r["id"], r["variante"]): r
                   for r in informe["resultados"]}
    print(f"== repeticiones limpias sobre {args.salida.name} "
          f"(perfil {informe['perfil_auto_resuelto']}) ==", flush=True)
    repeticiones = repetir_subconjunto(
        nombres, items, informe["perfil_auto_resuelto"], principales,
        n_bases=max(1, args.reps_bases), n_reps=args.reps)
    informe.setdefault("repeticiones_historial", [])
    if informe.get("repeticiones"):
        informe["repeticiones_historial"].append(informe["repeticiones"])
    informe["repeticiones"] = repeticiones
    args.salida.write_text(json.dumps(informe, ensure_ascii=False,
                                      separators=(",", ":")), encoding="utf-8")
    print(f"repeticiones actualizadas en {args.salida}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="LegereOCR sobre el corpus fase 0 en 4 configuraciones")
    parser.add_argument("--perfil", default="auto",
                        help="perfil a fijar para todas las configs (auto = resolver una vez)")
    parser.add_argument("--paquete", type=Path, default=None,
                        help="carpeta cuyo legereocr/ se importa (copia "
                             "congelada; ya procesada antes de los imports)")
    parser.add_argument("--det-modelo", default="",
                        help="fija LEGERE_DET_MODELO en TODAS las configs (p. ej. det_v6_tiny); "
                             "vacio = el del perfil")
    parser.add_argument("--n", type=int, default=0,
                        help="cuántas bases del manifest (0 = las 43)")
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help="subconjunto de configs separado por comas")
    parser.add_argument("--salida", type=Path,
                        default=AQUI / "resultados_legere.json")
    parser.add_argument("--jsonl", type=Path,
                        default=AQUI / "resultados_legere.jsonl")
    parser.add_argument("--sin-repeticiones", action="store_true",
                        help="salta la sección de varianza/determinismo")
    parser.add_argument("--reps-bases", type=int, default=3,
                        help="bases del subconjunto de repetición")
    parser.add_argument("--reps", type=int, default=2,
                        help="repeticiones extra del subconjunto por config")
    parser.add_argument("--solo-reps", action="store_true",
                        help="NO re-corre el corpus: re-mide solo el "
                             "subconjunto de repetición contra un "
                             "resultados_legere.json existente (tiempos "
                             "limpios cuando la máquina por fin está sola) "
                             "y actualiza su sección `repeticiones`")
    parser.add_argument("--reanudar", action="store_true",
                        help="retoma una corrida cortada: lee el JSONL "
                             "incremental, salta lo ya hecho y APPENDEA")
    args = parser.parse_args()

    if args.det_modelo:
        ENV_BASE["LEGERE_DET_MODELO"] = args.det_modelo  # lo aplica _sanear_entorno a cada config
    nombres = [n.strip() for n in args.configs.split(",") if n.strip()]
    desconocidas = [n for n in nombres if n not in CONFIGS]
    if desconocidas:
        sys.exit(f"configs desconocidas: {desconocidas}; válidas: {list(CONFIGS)}")

    manifest = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][:args.n] if args.n else manifest["items"]

    entorno_retirado = sorted(k for k in os.environ if k.startswith("LEGERE_"))
    hw = detectar_hardware()
    hash_inicio = _hash_codigo()
    if args.solo_reps:
        _solo_repeticiones(args, nombres, items, hash_inicio)
        return
    # el perfil base se fija UNA vez para las 4 configs (auto depende de la
    # RAM libre del momento; la comparabilidad manda)
    _sanear_entorno({})
    perfil_base = resolver_perfil(args.perfil, hw=hw, modelos_dir=MODELOS).nombre

    import cv2
    import numpy
    import onnxruntime
    print(f"corpus: {len(items)} bases x {len(VARIANTES)} variantes "
          f"x {len(nombres)} configs = {len(items) * len(VARIANTES) * len(nombres)} "
          f"imágenes; perfil auto -> {perfil_base}; "
          f"paquete medido: {RUTA_PAQUETE} (hash {hash_inicio}); "
          f"LEGERE_* retiradas: {entorno_retirado or 'ninguna'}", flush=True)

    # Reanudación: el JSONL incremental es la verdad de lo ya hecho (una
    # línea corrupta al final — corte a mitad de escritura — se descarta).
    previos_por_config: dict[str, dict] = {n: {} for n in nombres}
    if args.reanudar and args.jsonl.exists():
        descartadas = 0
        with open(args.jsonl, encoding="utf-8") as f:
            for linea in f:
                try:
                    r = json.loads(linea)
                    clave = (r["id"], r["variante"])
                    previos_por_config.setdefault(r["config"], {}).setdefault(
                        clave, r)
                except (json.JSONDecodeError, KeyError):
                    descartadas += 1
        print("reanudación: "
              + ", ".join(f"{n}={len(previos_por_config.get(n, {}))}"
                          for n in nombres)
              + f" registros previos ({descartadas} líneas descartadas)",
              flush=True)

    inicio = datetime.now(timezone.utc)
    configs_meta: dict[str, dict] = {}
    resultados: list[dict] = []
    principales: dict[tuple, dict] = {}
    modo_jsonl = "a" if args.reanudar and args.jsonl.exists() else "w"
    with open(args.jsonl, modo_jsonl, encoding="utf-8") as f_jsonl:
        for nombre in nombres:
            print(f"\n== {nombre} ==", flush=True)
            t_config = time.perf_counter()
            meta, registros = correr_config(nombre, items, perfil_base, f_jsonl,
                                            previos_por_config.get(nombre))
            meta["duracion_config_s"] = round(time.perf_counter() - t_config, 1)
            configs_meta[nombre] = meta
            for registro in registros:
                resultados.append({"config": nombre, **registro})
                principales[(nombre, registro["id"], registro["variante"])] = registro
            ag = meta["agregados"]
            print(f"-- {nombre}: {ag['n_imagenes']} imágenes en "
                  f"{ag['tiempo_total_s']} s (media {ag['tiempo_medio_ms']} ms, "
                  f"mediana {ag['tiempo_mediana_ms']} ms); "
                  f"{len(meta['anomalias'])} con anomalías", flush=True)

        repeticiones = None
        if not args.sin_repeticiones and args.reps > 0:
            print("\n== repeticiones (varianza de tiempos + determinismo) ==",
                  flush=True)
            repeticiones = repetir_subconjunto(
                nombres, items, perfil_base, principales,
                n_bases=max(1, args.reps_bases), n_reps=args.reps)

    hash_fin = _hash_codigo()
    informe = {
        "_nota": ("Corridas LegereOCR sobre el corpus GT fase 0 (4 ablaciones). "
                  "SIN CER: la síntesis alinea texto/lineas contra gt/*.txt. "
                  "Derivado en parte de documentos reales: NO versionar."),
        "fecha_inicio": inicio.isoformat(timespec="seconds"),
        "fecha_fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "maquina": hw,
        "versiones": {"legereocr": VERSION_LEGERE, "python": sys.version.split()[0],
                      "onnxruntime": onnxruntime.__version__,
                      "numpy": numpy.__version__, "opencv": cv2.__version__},
        "perfil_auto_resuelto": perfil_base,
        "paquete_medido": str(RUTA_PAQUETE),
        "env_base": ENV_BASE,
        "entorno_legere_retirado": entorno_retirado,
        "hash_codigo": {"inicio": hash_inicio, "fin": hash_fin,
                        "estable": hash_inicio == hash_fin},
        "corpus": {"manifest_semilla": manifest.get("semilla"),
                   "n_bases": len(items),
                   "n_imagenes": len(items) * len(VARIANTES),
                   "variantes": list(VARIANTES)},
        "configs": configs_meta,
        "repeticiones": repeticiones,
        "resultados": resultados,
    }
    args.salida.write_text(json.dumps(informe, ensure_ascii=False,
                                      separators=(",", ":")), encoding="utf-8")
    print(f"\nresultados: {args.salida} "
          f"({args.salida.stat().st_size / 1e6:.1f} MB)")
    if not informe["hash_codigo"]["estable"]:
        print("!! legereocr/ CAMBIÓ durante la corrida: resultados sospechosos")


if __name__ == "__main__":
    main()
