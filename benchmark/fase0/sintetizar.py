"""Síntesis fase 0: head-to-head CER/WER de TODAS las configs + calibración.

Junta en un solo lugar lo que los runners dejaron crudo (texto por imagen,
confianzas por línea, tiempos) y produce los números del informe:

1. **CER/WER por config** (2 Paddle + 4 Legere + 1 fila de sensibilidad
   ``legere-default+dudosas``) sobre los MISMOS 172 ítems del corpus GT
   (43 bases × 4 variantes), global y desglosado por variante de degradación
   (limpia/leve/media/fuerte) y por fuente (nativo/sintetico).
   - ``cer_micro``: sum(distancias) / sum(longitudes GT) — pondera por
     caracteres, el estándar OCR. Es la métrica de cabecera.
   - ``cer_macro``: media de los CER por imagen — cada página pesa igual.
   Una imagen sin resultado o con error cuenta como TEXTO VACÍO (todo
   borrado), jamás se descarta: descartar favorecería a la config que falló.

2. **Significancia**: bootstrap pareado de ``N_BOOTSTRAP`` remuestreos para
   las parejas clave (legere-default vs paddle-espejo y vs paddle-mejor).
   La unidad de remuestreo es la BASE (43 documentos), no la imagen: las 4
   variantes de una misma base están correlacionadas y remuestrear imágenes
   sueltas estrecharía el intervalo artificialmente. Semilla fija (42).
   Se reporta delta de cer_micro (A−B), IC95 percentil y p de dos colas
   aproximada (2·min(frac≤0, frac≥0), resolución limitada por N).

3. **Calibración de confianza** (legere-default): para cada imagen se
   alinean las líneas OCR (TODAS: confiables + dudosas) contra el GT con
   ``metricas.alinear_lineas`` → pares (confianza, correcta). El ajuste es
   *temperature scaling* de 1 parámetro en el espacio logit::

       conf_cal = sigmoide(logit(conf) / T)

   minimizando la NLL (búsqueda por sección áurea sobre ln T — sin scipy),
   **SOLO sobre las líneas CON pareja GT** (similitud ≥ 0.5). Hallazgo que
   obliga a esa restricción (medido aquí, jun 2026): el 32 % de las líneas
   OCR no consigue pareja 1:1 y son mayoritariamente artefactos de
   SEGMENTACIÓN del GT, no errores de OCR — rótulos cortos ('PARA:',
   'OBJETO') que la capa de texto nativa funde con su valor en una sola
   línea GT. Con esas etiquetas-ruido dentro, la relación confianza→acierto
   es NO monotónica (AUC 0.53) y la T óptima se va al borde de búsqueda
   (T→∞: todo a ~0.5, calibrador sin resolución). Sobre las emparejadas la
   relación es real (AUC 0.64) y T queda finita. El resultado degenerado se
   conserva en ``diagnostico_poblacion_todas`` como evidencia.

   Se reporta ECE (bins de ancho fijo), Brier y la curva de fiabilidad
   antes/después, más una robustez 2-fold por base (ajustar en mitad A,
   evaluar en mitad B y viceversa). La constante final vive en
   ``legereocr/post/calibracion.py``.

Uso (siempre el python del venv)::

  .venv\\Scripts\\python.exe benchmark\\fase0\\sintetizar.py
  .venv\\Scripts\\python.exe benchmark\\fase0\\sintetizar.py --sin-mejor   # paddle-mejor aún corriendo
  .venv\\Scripts\\python.exe benchmark\\fase0\\sintetizar.py --solo-calibracion

Salida: ``benchmark/fase0/sintesis_fase0.json`` (gitignorado — los textos del
corpus derivan de documentos reales; el informe versionable
``benchmark/RESULTADOS-FASE0.md`` solo lleva los agregados) y un resumen
legible por stdout. Reproducible: mismas entradas → mismos números.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
if str(AQUI) not in sys.path:
    sys.path.insert(0, str(AQUI))

# La consola de Windows puede venir en cp1252: los glifos del resumen (≈, →)
# no deben tumbar la síntesis después de calcular todo.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import metricas                                    # noqa: E402
from rapidfuzz.distance import Levenshtein         # noqa: E402

VARIANTES = ("limpia", "leve", "media", "fuerte")
FUENTES = ("nativo", "sintetico")
N_BOOTSTRAP = 1000
SEMILLA_BOOTSTRAP = 42
BINS_ECE = 10
# Clip para el logit: confianzas 0.0/1.0 exactas no deben dar ±inf.
_EPS = 1e-6

# Parejas del bootstrap: (nombre, config A, config B). Delta = A − B, es
# decir negativo = A (legere) tiene MENOS error que B (paddle).
PAREJAS_CLAVE = (
    ("legere-default_vs_paddle-espejo", "legere-default", "paddle-espejo"),
    ("legere-default_vs_paddle-mejor", "legere-default", "paddle-mejor"),
)


# --------------------------------- carga ------------------------------------


def cargar_corpus() -> dict[str, dict]:
    """``id → {fuente, gt (texto crudo), variantes presentes}`` del manifest."""
    manifest = json.loads((AQUI / "corpus" / "manifest.json").read_text(encoding="utf-8"))
    corpus: dict[str, dict] = {}
    for item in manifest["items"]:
        gt = (AQUI / "corpus" / item["gt"]).read_text(encoding="utf-8")
        corpus[item["id"]] = {"fuente": item["fuente"], "gt": gt,
                              "variantes": sorted(item["variantes"])}
    return corpus


def cargar_legere() -> dict[str, dict[str, dict]]:
    """``config → clave(id__variante) → registro`` desde resultados_legere.json.

    Añade la fila de sensibilidad ``legere-default+dudosas``: el texto con
    TODAS las líneas (las dudosas van al final, como las deja el pipeline) —
    mide cuánto ayuda/estorba el filtro de confianza, no es una config real.
    """
    datos = json.loads((AQUI / "resultados_legere.json").read_text(encoding="utf-8"))
    por_config: dict[str, dict[str, dict]] = {}
    for reg in datos["resultados"]:
        clave = f"{reg['id']}__{reg['variante']}"
        por_config.setdefault(reg["config"], {})[clave] = reg
    if "legere-default" in por_config:
        sensibilidad = {}
        for clave, reg in por_config["legere-default"].items():
            texto = "\n".join(l["texto"] for l in reg.get("lineas", []) if l["texto"])
            sensibilidad[clave] = {**reg, "texto": texto, "lineas": []}
        por_config["legere-default+dudosas"] = sensibilidad
    return por_config


def cargar_paddle(config: str) -> dict[str, dict] | None:
    """``clave → registro`` desde resultados_paddle_<config>.jsonl (último gana)."""
    ruta = AQUI / f"resultados_paddle_{config}.jsonl"
    meta = AQUI / f"resultados_paddle_{config}_meta.json"
    if not ruta.exists() or not meta.exists():
        return None        # corrida aún en curso (la meta se escribe al final)
    registros: dict[str, dict] = {}
    n_corruptas = 0
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if not linea:
            continue
        try:
            reg = json.loads(linea)
        except json.JSONDecodeError:
            # Línea cortada por un crash de paddle a mitad de escritura: la
            # reanudación de correr_paddle.py la salta igual (mismo criterio
            # que su _leer_jsonl) y rehace la clave appendeando, así que la
            # versión completa existe más adelante. No debe tumbar la síntesis.
            n_corruptas += 1
            continue
        registros[reg["clave"]] = reg   # reanudaciones: el último gana
    if n_corruptas:
        print(f"AVISO: paddle-{config}: {n_corruptas} línea(s) JSONL corrupta(s) "
              f"saltada(s) (crash a mitad de escritura; la reanudación las rehízo)")
    return registros


# ------------------------------ CER/WER por fila -----------------------------


def filas_config(corpus: dict[str, dict], registros: dict[str, dict]) -> list[dict]:
    """Una fila por imagen del corpus con distancias y CER/WER ya calculados.

    ``registros`` mapea clave → dict con al menos ``texto`` (y opcionalmente
    ``variante``/``nivel``, ``tiempo_ms``). Imagen sin registro o con error →
    texto vacío (cuenta todo el GT como borrado) e ``incidencia`` anotada.
    """
    filas = []
    for id_, item in corpus.items():
        gt_plano = " ".join(metricas.normalizar_lineas(item["gt"]))
        gt_palabras = gt_plano.split()
        for variante in item["variantes"]:
            clave = f"{id_}__{variante}"
            reg = registros.get(clave)
            incidencia = None
            if reg is None:
                texto, tiempo = "", None
                incidencia = "sin_resultado"
            elif "error" in reg and "texto" not in reg:
                texto, tiempo = "", reg.get("tiempo_ms")
                incidencia = f"error: {str(reg['error'])[:60]}"
            else:
                texto, tiempo = reg["texto"], reg.get("tiempo_ms")
                if "error" in (reg.get("diagnostico") or {}):
                    incidencia = f"error_pagina: {str(reg['diagnostico']['error'])[:60]}"
            ocr_plano = " ".join(metricas.normalizar_lineas(texto))
            dist_c = Levenshtein.distance(gt_plano, ocr_plano)
            dist_w = Levenshtein.distance(gt_palabras, ocr_plano.split())
            filas.append({
                "clave": clave, "id": id_, "variante": variante,
                "fuente": item["fuente"],
                "dist_c": dist_c, "len_c": max(1, len(gt_plano)),
                "dist_w": dist_w, "len_w": max(1, len(gt_palabras)),
                "cer": dist_c / max(1, len(gt_plano)),
                "wer": dist_w / max(1, len(gt_palabras)),
                "tiempo_ms": tiempo, "incidencia": incidencia,
            })
    return filas


def _resumen(filas: list[dict]) -> dict:
    """Agregado micro/macro + tiempos de un grupo de filas."""
    if not filas:
        return {}
    tiempos = [f["tiempo_ms"] for f in filas if f["tiempo_ms"] is not None]
    return {
        "n": len(filas),
        "cer_micro": round(sum(f["dist_c"] for f in filas)
                           / sum(f["len_c"] for f in filas), 5),
        "cer_macro": round(statistics.fmean(f["cer"] for f in filas), 5),
        "cer_mediana": round(statistics.median(f["cer"] for f in filas), 5),
        "wer_micro": round(sum(f["dist_w"] for f in filas)
                           / sum(f["len_w"] for f in filas), 5),
        "wer_macro": round(statistics.fmean(f["wer"] for f in filas), 5),
        "tiempo_medio_ms": round(statistics.fmean(tiempos), 1) if tiempos else None,
        "tiempo_mediana_ms": round(statistics.median(tiempos), 1) if tiempos else None,
    }


def agregados_config(filas: list[dict]) -> dict:
    """Resumen global + por variante + por fuente + variante×fuente."""
    salida = {"global": _resumen(filas)}
    salida["por_variante"] = {v: _resumen([f for f in filas if f["variante"] == v])
                              for v in VARIANTES}
    salida["por_fuente"] = {fu: _resumen([f for f in filas if f["fuente"] == fu])
                            for fu in FUENTES}
    salida["por_variante_fuente"] = {
        f"{v}|{fu}": _resumen([f for f in filas
                               if f["variante"] == v and f["fuente"] == fu])
        for v in VARIANTES for fu in FUENTES}
    incidencias = [f"{f['clave']}: {f['incidencia']}" for f in filas if f["incidencia"]]
    salida["incidencias"] = incidencias
    return salida


# --------------------------------- bootstrap ---------------------------------


def bootstrap_delta(filas_a: list[dict], filas_b: list[dict],
                    n_remuestreos: int = N_BOOTSTRAP,
                    semilla: int = SEMILLA_BOOTSTRAP) -> dict:
    """IC del delta de cer_micro (A−B) con bootstrap pareado por BASE.

    Cluster bootstrap: se remuestrean las bases (documentos) con reemplazo y
    cada base arrastra TODAS sus filas presentes (sus 4 variantes, o las que
    haya en el subconjunto filtrado). Pareado: ambas configs se evalúan sobre
    el mismo remuestreo.
    """
    a = {f["clave"]: f for f in filas_a}
    b = {f["clave"]: f for f in filas_b}
    claves = sorted(set(a) & set(b))
    bases = sorted({a[c]["id"] for c in claves})
    por_base: dict[str, list[str]] = {}
    for c in claves:
        por_base.setdefault(a[c]["id"], []).append(c)

    def cer_micro(d: dict[str, dict], cs: list[str]) -> float:
        return (sum(d[c]["dist_c"] for c in cs)
                / max(1, sum(d[c]["len_c"] for c in cs)))

    delta_obs = cer_micro(a, claves) - cer_micro(b, claves)
    rng = np.random.default_rng(semilla)
    deltas = np.empty(n_remuestreos)
    indices = rng.integers(0, len(bases), size=(n_remuestreos, len(bases)))
    for i in range(n_remuestreos):
        cs = [c for j in indices[i] for c in por_base[bases[j]]]
        deltas[i] = cer_micro(a, cs) - cer_micro(b, cs)
    deltas.sort()
    frac_le0 = float(np.mean(deltas <= 0.0))
    frac_ge0 = float(np.mean(deltas >= 0.0))
    ic95 = [round(float(np.percentile(deltas, 2.5)), 5),
            round(float(np.percentile(deltas, 97.5)), 5)]
    return {
        "n_bases": len(bases), "n_imagenes": len(claves),
        "delta_cer_micro_observado": round(delta_obs, 5),
        "delta_medio_bootstrap": round(float(deltas.mean()), 5),
        "ic95": ic95,
        "p_dos_colas_aprox": round(min(1.0, 2.0 * min(frac_le0, frac_ge0)), 4),
        "significativo_al_5pct": not (ic95[0] <= 0.0 <= ic95[1]),
    }


# ------------------------- diagnóstico por línea -----------------------------


def analisis_por_linea(corpus: dict[str, dict],
                       registros: dict[str, dict]) -> dict:
    """Separa calidad de LECTURA de efectos de ORDEN/COBERTURA, por variante.

    El CER de documento mezcla tres cosas: línea mal leída, línea no emitida
    y línea en otro lugar del orden. Alineando línea a línea (orden-agnóstico)
    se mide cada parte:

    - ``cer_linea_medio`` / ``frac_exactas``: calidad de lectura pura sobre
      las líneas emparejadas con el GT.
    - ``cobertura_gt``: fracción de líneas GT que encontraron pareja —
      recall de detección+filtro.
    - ``del/ins/sub``: ediciones del documento aplanado (las diferencias de
      orden aparecen como bloques delete+insert).

    Hallazgo que motivó este bloque (limpias, espejo): la calidad por línea
    de legere y paddle es EQUIVALENTE; la brecha de CER de documento viene
    del orden de lectura (vs el orden de la capa nativa del GT) y, en
    ``fuerte``, de cobertura.
    """
    salida = {}
    for v in VARIANTES:
        emitidas = emparejadas = 0
        cers, exactas, coberturas = [], 0, []
        dels = ins = subs = 0
        for id_, item in corpus.items():
            reg = registros.get(f"{id_}__{v}")
            if not reg or "texto" not in reg:
                continue
            lineas = [(t, 1.0) for t in reg["texto"].split("\n") if t.strip()]
            al = metricas.alinear_lineas(item["gt"], lineas)
            emitidas += len(al.pares)
            pares_gt = [p for p in al.pares if p.indice_gt is not None]
            emparejadas += len(pares_gt)
            cers += [p.cer_linea for p in pares_gt]
            exactas += sum(1 for p in pares_gt if p.correcta)
            n_gt = len(al.lineas_gt)
            coberturas.append((n_gt - len(al.gt_sin_emparejar)) / max(1, n_gt))
            gt_plano = " ".join(metricas.normalizar_lineas(item["gt"]))
            ocr_plano = " ".join(metricas.normalizar_lineas(reg["texto"]))
            for op in Levenshtein.editops(gt_plano, ocr_plano):
                if op.tag == "delete":
                    dels += 1
                elif op.tag == "insert":
                    ins += 1
                else:
                    subs += 1
        salida[v] = {
            "lineas_emitidas": emitidas,
            "lineas_emparejadas": emparejadas,
            "cer_linea_medio": round(statistics.fmean(cers), 5) if cers else None,
            "frac_exactas": round(exactas / emparejadas, 4) if emparejadas else None,
            "cobertura_gt": round(statistics.fmean(coberturas), 4)
                            if coberturas else None,
            "ediciones_doc": {"del": dels, "ins": ins, "sub": subs},
        }
    return salida


# -------------------------------- calibración --------------------------------


def pares_calibracion(corpus: dict[str, dict],
                      registros: dict[str, dict]) -> list[dict]:
    """Pares (confianza, correcta, emparejada) por línea OCR de una config.

    Usa TODAS las líneas con texto (confiables + dudosas). ``emparejada``
    distingue las líneas con pareja GT 1:1 (etiqueta medible) de las que se
    quedaron sin pareja (mayormente artefactos de segmentación del GT — ver
    docstring del módulo); el ajuste de T usa solo las primeras.
    """
    pares = []
    for id_, item in corpus.items():
        for variante in item["variantes"]:
            reg = registros.get(f"{id_}__{variante}")
            if not reg or not reg.get("lineas"):
                continue
            alineacion = metricas.alinear_lineas(
                item["gt"], [(l["texto"], l["confianza"]) for l in reg["lineas"]])
            for par in alineacion.pares:
                pares.append({"id": id_, "variante": variante,
                              "conf": par.confianza, "correcta": par.correcta,
                              "emparejada": par.indice_gt is not None})
    return pares


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def calibrar_con_t(conf: np.ndarray, temperatura: float) -> np.ndarray:
    """conf calibrada = sigmoide(logit(conf) / T). T>1 enfría (baja) confianzas."""
    return 1.0 / (1.0 + np.exp(-_logit(conf) / temperatura))


def _nll(conf: np.ndarray, y: np.ndarray, temperatura: float) -> float:
    p = np.clip(calibrar_con_t(conf, temperatura), _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


T_MIN, T_MAX = 0.05, 200.0


def ajustar_temperatura(conf: np.ndarray, y: np.ndarray) -> tuple[float, bool]:
    """(T que minimiza la NLL, ¿quedó en el borde?) — sección áurea en ln T.

    La NLL es unimodal en ln T para este modelo de 1 parámetro; la sección
    áurea converge sin gradientes ni scipy. Determinista. ``en_borde=True``
    significa que el óptimo se pegó a ``T_MIN``/``T_MAX``: el dato no admite
    una temperatura útil (p. ej. relación confianza→acierto no monotónica) y
    la T devuelta NO debe usarse como calibrador.
    """
    lo, hi = math.log(T_MIN), math.log(T_MAX)
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - invphi * (hi - lo)
    d = lo + invphi * (hi - lo)
    fc, fd = _nll(conf, y, math.exp(c)), _nll(conf, y, math.exp(d))
    for _ in range(100):
        if hi - lo < 1e-10:
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - invphi * (hi - lo)
            fc = _nll(conf, y, math.exp(c))
        else:
            lo, c, fc = c, d, fd
            d = lo + invphi * (hi - lo)
            fd = _nll(conf, y, math.exp(d))
    t = math.exp((lo + hi) / 2.0)
    en_borde = t <= T_MIN * 1.05 or t >= T_MAX * 0.95
    return round(t, 4), en_borde


def ece_y_curva(conf: np.ndarray, y: np.ndarray,
                bins: int = BINS_ECE) -> tuple[float, list[dict]]:
    """ECE de bins de ancho fijo + curva de fiabilidad (conf media vs acierto)."""
    bordes = np.linspace(0.0, 1.0, bins + 1)
    indices = np.clip(np.digitize(conf, bordes[1:-1]), 0, bins - 1)
    ece, curva = 0.0, []
    for b in range(bins):
        mascara = indices == b
        n = int(mascara.sum())
        if n == 0:
            continue
        conf_media = float(conf[mascara].mean())
        acierto = float(y[mascara].mean())
        ece += (n / len(conf)) * abs(acierto - conf_media)
        curva.append({"bin": f"{bordes[b]:.1f}-{bordes[b + 1]:.1f}", "n": n,
                      "conf_media": round(conf_media, 4),
                      "frac_correcta": round(acierto, 4),
                      "brecha": round(conf_media - acierto, 4)})
    return round(ece, 5), curva


def _auc(conf: np.ndarray, y: np.ndarray) -> float:
    """AUC por rangos (Mann-Whitney): poder de discriminación de la confianza."""
    orden = np.argsort(conf)
    rangos = np.empty(len(conf))
    rangos[orden] = np.arange(1, len(conf) + 1)
    n1, n0 = float(y.sum()), float((1.0 - y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return round(float((rangos[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4)


def sintesis_calibracion(pares: list[dict]) -> dict:
    """Ajuste de T sobre las EMPAREJADAS + ECE/Brier/curvas + robustez 2-fold.

    Ver docstring del módulo: las líneas sin pareja GT no llevan etiqueta
    medible (artefactos de segmentación del GT en su mayoría) y meterlas al
    ajuste degenera la temperatura (se documenta en
    ``diagnostico_poblacion_todas``).
    """
    conf_todas = np.array([p["conf"] for p in pares])
    y_todas = np.array([float(p["correcta"]) for p in pares])
    emparejada = np.array([p["emparejada"] for p in pares])
    conf, y = conf_todas[emparejada], y_todas[emparejada]
    pares_emp = [p for p in pares if p["emparejada"]]

    temperatura, en_borde = ajustar_temperatura(conf, y)
    conf_cal = calibrar_con_t(conf, temperatura)
    ece_antes, curva_antes = ece_y_curva(conf, y)
    ece_despues, curva_despues = ece_y_curva(conf_cal, y)

    # Evidencia de por qué NO se ajusta sobre todas las líneas.
    t_todas, borde_todas = ajustar_temperatura(conf_todas, y_todas)
    ece_todas_antes, _ = ece_y_curva(conf_todas, y_todas)

    # Robustez: 2-fold por base (mitades alternas del orden alfabético de ids).
    bases = sorted({p["id"] for p in pares_emp})
    mitad_a = {b for i, b in enumerate(bases) if i % 2 == 0}
    en_a = np.array([p["id"] in mitad_a for p in pares_emp])
    t_a, _ = ajustar_temperatura(conf[en_a], y[en_a])
    t_b, _ = ajustar_temperatura(conf[~en_a], y[~en_a])
    ece_b_con_ta, _ = ece_y_curva(calibrar_con_t(conf[~en_a], t_a), y[~en_a])
    ece_a_con_tb, _ = ece_y_curva(calibrar_con_t(conf[en_a], t_b), y[en_a])

    por_variante = {}
    for v in VARIANTES:
        m = np.array([p["variante"] == v for p in pares_emp])
        if not m.any():
            continue
        e_antes, _ = ece_y_curva(conf[m], y[m])
        e_despues, _ = ece_y_curva(calibrar_con_t(conf[m], temperatura), y[m])
        por_variante[v] = {"n": int(m.sum()), "ece_antes": e_antes,
                           "ece_despues": e_despues,
                           "frac_correcta": round(float(y[m].mean()), 4)}

    return {
        "config": "legere-default",
        "definicion_correcta": "texto normalizado idéntico a su línea GT alineada "
                               "(metricas.alinear_lineas, 1:1, umbral 0.5) — "
                               "conservadora: fusiones/particiones cuentan como error",
        "poblacion_ajuste": "líneas CON pareja GT (la etiqueta de las sin pareja "
                            "no es medible: artefactos de segmentación del GT)",
        "n_pares_total": len(pares),
        "n_emparejadas": int(emparejada.sum()),
        "frac_sin_pareja": round(float(1.0 - emparejada.mean()), 4),
        "frac_correcta": round(float(y.mean()), 4),
        "auc_conf_vs_correcta": _auc(conf, y),
        "conf_media_antes": round(float(conf.mean()), 4),
        "conf_media_despues": round(float(conf_cal.mean()), 4),
        "temperatura": temperatura,
        "temperatura_en_borde": en_borde,
        "nll_antes": round(_nll(conf, y, 1.0), 5),
        "nll_despues": round(_nll(conf, y, temperatura), 5),
        "ece_antes": ece_antes, "ece_despues": ece_despues,
        "brier_antes": round(float(np.mean((conf - y) ** 2)), 5),
        "brier_despues": round(float(np.mean((conf_cal - y) ** 2)), 5),
        "bins": BINS_ECE,
        "curva_antes": curva_antes, "curva_despues": curva_despues,
        "por_variante": por_variante,
        "robustez_2fold_por_base": {
            "T_mitad_a": t_a, "T_mitad_b": t_b,
            "ece_mitad_b_con_T_de_a": ece_b_con_ta,
            "ece_mitad_a_con_T_de_b": ece_a_con_tb,
        },
        "diagnostico_poblacion_todas": {
            "nota": "con TODAS las líneas la relación conf→acierto no es "
                    "monotónica (rótulos cortos sin pareja GT) y la T se va "
                    "al borde: calibrador degenerado, NO usable",
            "auc": _auc(conf_todas, y_todas),
            "frac_correcta": round(float(y_todas.mean()), 4),
            "ece_antes": ece_todas_antes,
            "temperatura": t_todas,
            "temperatura_en_borde": borde_todas,
        },
    }


# ----------------------------------- main ------------------------------------


def _imprimir_tabla(titulo: str, configs: dict[str, dict], campo: str) -> None:
    print(f"\n## {titulo}")
    columnas = ["global"] + list(VARIANTES)
    print(f"{'config':28s} " + " ".join(f"{c:>8s}" for c in columnas))
    for nombre, ag in configs.items():
        valores = [ag["global"].get(campo)] + [
            ag["por_variante"][v].get(campo) for v in VARIANTES]
        print(f"{nombre:28s} " + " ".join(
            f"{v:8.4f}" if v is not None else f"{'—':>8s}" for v in valores))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--salida", default=str(AQUI / "sintesis_fase0.json"))
    ap.add_argument("--sin-mejor", action="store_true",
                    help="sintetiza sin paddle-mejor (corrida aún en curso)")
    ap.add_argument("--solo-calibracion", action="store_true")
    args = ap.parse_args()

    corpus = cargar_corpus()
    legere = cargar_legere()

    fuentes: dict[str, dict[str, dict]] = {}
    for nombre in ("legere-default", "legere-sin-reocr", "legere-int8",
                   "legere-sin-pre", "legere-default+dudosas"):
        if nombre in legere:
            fuentes[nombre] = legere[nombre]
    for paddle_cfg in ("espejo", "mejor"):
        if args.sin_mejor and paddle_cfg == "mejor":
            continue
        regs = cargar_paddle(paddle_cfg)
        if regs is None:
            print(f"AVISO: resultados de paddle-{paddle_cfg} incompletos "
                  f"(sin meta); se omite. Usa --sin-mejor para silenciar.")
            continue
        fuentes[f"paddle-{paddle_cfg}"] = regs

    print(f"configs a sintetizar: {sorted(fuentes)}")
    filas: dict[str, list[dict]] = {}
    agregados: dict[str, dict] = {}
    for nombre, regs in fuentes.items():
        filas[nombre] = filas_config(corpus, regs)
        agregados[nombre] = agregados_config(filas[nombre])

    bootstrap: dict[str, dict] = {}
    if not args.solo_calibracion:
        for etiqueta, cfg_a, cfg_b in PAREJAS_CLAVE:
            if cfg_a not in filas or cfg_b not in filas:
                continue
            entrada = {"global": bootstrap_delta(filas[cfg_a], filas[cfg_b])}
            entrada["por_variante"] = {
                v: bootstrap_delta(
                    [f for f in filas[cfg_a] if f["variante"] == v],
                    [f for f in filas[cfg_b] if f["variante"] == v])
                for v in VARIANTES}
            bootstrap[etiqueta] = entrada

    por_linea = {nombre: analisis_por_linea(corpus, fuentes[nombre])
                 for nombre in ("legere-default", "paddle-espejo", "paddle-mejor")
                 if nombre in fuentes}

    pares = pares_calibracion(corpus, legere.get("legere-default", {}))
    calibracion = sintesis_calibracion(pares) if pares else {}

    nivel2 = {}
    ruta_n2 = AQUI / "exp_nivel2_resultados.json"
    if ruta_n2.exists():
        datos_n2 = json.loads(ruta_n2.read_text(encoding="utf-8"))
        nivel2 = {"resumen": datos_n2.get("resumen"),
                  "decision": datos_n2.get("decision"),
                  "parametros": datos_n2.get("parametros"),
                  # tanda REPS-IDLE (--solo-tiempos): el único costo afirmable
                  "tiempos_reps": datos_n2.get("tiempos_reps")}

    salida = {
        "_nota": "Síntesis fase 0 (head-to-head + calibración). Derivada de "
                 "documentos reales: NO versionar — el informe versionable es "
                 "benchmark/RESULTADOS-FASE0.md (solo agregados).",
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus": {"n_bases": len(corpus),
                   "n_imagenes": sum(len(it["variantes"]) for it in corpus.values()),
                   "por_fuente": {fu: sum(1 for it in corpus.values()
                                          if it["fuente"] == fu) for fu in FUENTES}},
        "metrica": "CER/WER de metricas.py (NFC, case-sensitive, tildes cuentan, "
                   "doc aplanado a una línea); micro = ponderado por chars del GT",
        "configs": agregados,
        "bootstrap": {"n_remuestreos": N_BOOTSTRAP, "semilla": SEMILLA_BOOTSTRAP,
                      "unidad": "base/documento (cluster de sus 4 variantes)",
                      "parejas": bootstrap},
        "analisis_por_linea": por_linea,
        "calibracion": calibracion,
        "nivel2": nivel2,
        "nota_tiempos": "tiempo_ms de las corridas principales: legere y paddle-espejo "
                        "corrieron PARCIALMENTE en paralelo (contención de CPU) — para "
                        "afirmaciones de velocidad usar las tandas de repetibilidad",
    }
    Path(args.salida).write_text(json.dumps(salida, ensure_ascii=False, indent=1),
                                 encoding="utf-8")

    # ----- resumen legible -----
    _imprimir_tabla("CER micro (global y por variante)", agregados, "cer_micro")
    _imprimir_tabla("WER micro (global y por variante)", agregados, "wer_micro")
    print("\n## Por fuente (cer_micro)")
    for nombre, ag in agregados.items():
        print(f"{nombre:28s} " + " ".join(
            f"{fu}={ag['por_fuente'][fu]['cer_micro']:.4f}" for fu in FUENTES))
    if bootstrap:
        print("\n## Bootstrap (delta cer_micro, negativo = legere mejor)")
        for etiqueta, b in bootstrap.items():
            g = b["global"]
            print(f"{etiqueta}: delta={g['delta_cer_micro_observado']:+.4f} "
                  f"IC95=[{g['ic95'][0]:+.4f}, {g['ic95'][1]:+.4f}] "
                  f"p≈{g['p_dos_colas_aprox']:.3f}")
            for v in VARIANTES:
                pv = b["por_variante"][v]
                print(f"   {v:7s} delta={pv['delta_cer_micro_observado']:+.4f} "
                      f"IC95=[{pv['ic95'][0]:+.4f}, {pv['ic95'][1]:+.4f}]")
    if por_linea:
        print("\n## Por línea (orden-agnóstico): calidad de lectura vs cobertura")
        for nombre, pv in por_linea.items():
            for v in VARIANTES:
                d = pv[v]
                e = d["ediciones_doc"]
                print(f"{nombre:16s} {v:7s} emitidas={d['lineas_emitidas']:5d} "
                      f"cer_linea={d['cer_linea_medio']:.4f} "
                      f"exactas={d['frac_exactas']:.3f} "
                      f"cobertura={d['cobertura_gt']:.3f} "
                      f"del/ins/sub={e['del']}/{e['ins']}/{e['sub']}")
    if calibracion:
        c = calibracion
        print(f"\n## Calibración legere-default: T={c['temperatura']}"
              f"{' (¡EN BORDE!)' if c['temperatura_en_borde'] else ''} "
              f"(emparejadas {c['n_emparejadas']}/{c['n_pares_total']}, "
              f"acierto={c['frac_correcta']:.3f}, AUC={c['auc_conf_vs_correcta']})")
        print(f"   NLL {c['nll_antes']:.4f}→{c['nll_despues']:.4f}  "
              f"ECE {c['ece_antes']:.4f}→{c['ece_despues']:.4f}  "
              f"Brier {c['brier_antes']:.4f}→{c['brier_despues']:.4f}")
        r = c["robustez_2fold_por_base"]
        print(f"   robustez 2-fold: T_a={r['T_mitad_a']} T_b={r['T_mitad_b']} "
              f"ECE cruzados {r['ece_mitad_b_con_T_de_a']:.4f}/"
              f"{r['ece_mitad_a_con_T_de_b']:.4f}")
    incidencias = [f"[{n}] {i}" for n, ag in agregados.items()
                   for i in ag["incidencias"]]
    if incidencias:
        print(f"\n## Incidencias ({len(incidencias)})")
        for inc in incidencias[:20]:
            print("  " + inc)
    print(f"\nsalida: {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
