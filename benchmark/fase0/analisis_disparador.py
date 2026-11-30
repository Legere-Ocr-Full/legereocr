"""Análisis del disparador de nivel 2 con confianza CALIBRADA (fase 6.5, jun 2026).

Pregunta (tarea fase 6.5): ¿re-expresar ``prop_conf_baja`` en confianza calibrada
(``legereocr.post.calibracion``, T=5.504) y recalibrar el umbral del disparador
permite que el escalafón nivel 2 dispare en >= 70 % de las páginas FUERTE y
<= 5 % de las LIMPIA del corpus GT?

VEREDICTO (medido, no opinión): **NO — infactible con este señal**. La
separabilidad por página de las confianzas de línea (crudas o calibradas: la
calibración es monótona por línea, así que la familia de disparadores
calibrados {umbral_linea_cal, umbral_pagina} es exactamente la familia cruda
re-parametrizada) tiene un techo de ~26 % de fuertes con limpias <= 5 %.
La causa es el diagnóstico de fase 0 §4: en FUERTE el daño dominante es el
RECALL de detección (líneas que jamás se emiten) y las líneas que SÍ se emiten
se leen casi tan bien como en limpia (CER de línea 0.0709 vs 0.0532) — la
confianza de las líneas emitidas no puede ver las líneas ausentes.

Este script NO re-corre OCR: trabaja sobre las confianzas por línea ya
guardadas en ``resultados_legere.json`` (config legere-default, nivel2
apagado = la primera pasada exacta que ve el disparador) y cose los CER por
página de ``exp_nivel2_resultados.json`` (normal vs nivel2 forzado; ambas
corridas deterministas — el cruce de prop_conf_baja entre ambos archivos da
delta 0.0 en las 129 páginas compartidas) para predecir el efecto end-to-end
EXACTO de cualquier punto de operación sin volver a correr.

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\analisis_disparador.py
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
for ruta in (str(RAIZ), str(AQUI)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import metricas                                   # noqa: E402
from legereocr.post.calibracion import TEMPERATURA, calibrar  # noqa: E402

VARIANTES = ("limpia", "leve", "media", "fuerte")
DIR_CORPUS = AQUI / "corpus"

# Restricciones de la tarea fase 6.5 para el disparador recalibrado.
META_FUERTE = 0.70          # dispara en >= 70 % de las páginas fuerte
TOPE_LIMPIA = 0.05          # y en <= 5 % de las limpias


def cargar() -> tuple[list[dict], dict, dict]:
    d = json.loads((AQUI / "resultados_legere.json").read_text(encoding="utf-8"))
    paginas = [{"id": r["id"], "variante": r["variante"],
                "confs": [ln["confianza"] for ln in r["lineas"]],
                "diag_prop": r["diagnostico"].get("prop_conf_baja")}
               for r in d["resultados"] if r["config"] == "legere-default"]
    exp = json.loads((AQUI / "exp_nivel2_resultados.json").read_text(encoding="utf-8"))
    cer = {(r["config"], r["id"], r["nivel"]): r for r in exp["por_pagina"]}
    manifest = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    gt_len = {}
    for item in manifest["items"]:
        gt = (DIR_CORPUS / item["gt"]).read_text(encoding="utf-8")
        gt_len[item["id"]] = max(1, len(" ".join(metricas.normalizar_lineas(gt))))
    return paginas, cer, gt_len


def prop_baja(confs: list[float], umbral_linea_cal: float) -> float:
    """prop_conf_baja en espacio calibrado (NaN cuenta como baja, como producción)."""
    if not confs:
        return 0.0
    n = sum(1 for c in confs if not calibrar(c) >= umbral_linea_cal)
    return n / len(confs)


def raw_equivalente(umbral_cal: float) -> float:
    """Umbral crudo equivalente (la calibración es monótona): sig(logit(u)·T)."""
    logit = math.log(umbral_cal / (1.0 - umbral_cal))
    return 1.0 / (1.0 + math.exp(-logit * TEMPERATURA))


def verificar_fuentes(paginas: list[dict], cer: dict) -> None:
    """Las dos corridas (resultados_legere y exp_nivel2-normal) deben coincidir."""
    deltas = [abs(cer[("normal", p["id"], p["variante"])]["prop_conf_baja"]
                  - p["diag_prop"])
              for p in paginas
              if ("normal", p["id"], p["variante"]) in cer
              and p["diag_prop"] is not None]
    print(f"cruce prop_conf_baja cruda entre corridas: n={len(deltas)}, "
          f"max delta={max(deltas):.6f} (0.0 = deterministas)")


def feasibilidad(paginas: list[dict]) -> None:
    """Para cada umbral de línea calibrado: máximo % fuerte con limpia <= 5 %.

    El umbral de página mínimo que respeta limpia <= 5 % es el percentil 95
    de las limpias (43 páginas: a lo sumo 2 pueden disparar). El barrido cubre
    TODA la familia de disparadores calibrados (≡ crudos re-parametrizados).
    """
    print("\n=== feasibilidad: máx %fuerte sujeto a limpia<=5 % "
          "(umbral_pagina = p95 limpia) ===")
    print("linea_cal  raw_equiv  u_pagina   fuerte   leve  media  limpia")
    mejor = (0.0, None)
    for ul100 in range(50, 100):
        ul = ul100 / 100.0
        props = {v: [] for v in VARIANTES}
        for p in paginas:
            props[p["variante"]].append(prop_baja(p["confs"], ul))
        n_l = len(props["limpia"])
        u_pag = sorted(props["limpia"])[max(0, int(round(n_l * 0.95)) - 1)]
        tasas = {v: sum(1 for x in props[v] if x > u_pag) / len(props[v])
                 for v in VARIANTES}
        if tasas["fuerte"] > mejor[0]:
            mejor = (tasas["fuerte"], (ul, u_pag, tasas))
        if ul100 % 5 == 0 or tasas["fuerte"] >= 0.20:
            print(f"  {ul:.2f}     {raw_equivalente(ul):.4f}    {u_pag:.4f}  "
                  f"{tasas['fuerte'] * 100:5.1f}  {tasas['leve'] * 100:5.1f}  "
                  f"{tasas['media'] * 100:5.1f}  {tasas['limpia'] * 100:5.1f}")
    ul, u_pag, tasas = mejor[1]
    print(f"TECHO: linea_cal {ul:.2f} (raw {raw_equivalente(ul):.4f}), "
          f"pagina>{u_pag:.4f} -> fuerte {tasas['fuerte'] * 100:.1f} % "
          f"(meta {META_FUERTE * 100:.0f} %: INFACTIBLE)")


def coser(paginas: list[dict], cer: dict, gt_len: dict,
          umbral_linea_cal: float, umbral_pagina: float) -> None:
    """Predicción e2e EXACTA del punto de operación: página disparada → CER de
    la corrida nivel2 (forzada), no disparada → CER normal. Macro y micro."""
    fuego = {(p["id"], p["variante"]):
             prop_baja(p["confs"], umbral_linea_cal) > umbral_pagina
             for p in paginas}
    print(f"\n--- punto de operación: linea_cal<{umbral_linea_cal} "
          f"(raw<{raw_equivalente(umbral_linea_cal):.4f}), "
          f"pagina>{umbral_pagina} ---")
    disparos = {v: sum(1 for p in paginas if p["variante"] == v
                       and fuego[(p["id"], p["variante"])]) for v in VARIANTES}
    print("  disparos/43:", "  ".join(f"{v} {disparos[v]}" for v in VARIANTES))
    for nivel in ("limpia", "media", "fuerte"):
        ids = sorted({k[1] for k in cer if k[2] == nivel and k[0] == "normal"})
        if not ids or ("nivel2", ids[0], nivel) not in cer:
            continue
        a = [(i, cer[("normal", i, nivel)]["cer"]) for i in ids]
        b, n_int, n_gano = [], 0, 0
        for i in ids:
            if fuego.get((i, nivel)):
                r = cer[("nivel2", i, nivel)]
                b.append((i, r["cer"]))
                n_int += r["nivel2_intentado"]
                n_gano += r["nivel2_gano"]
            else:
                b.append((i, cer[("normal", i, nivel)]["cer"]))
        micro = lambda xs: sum(c * gt_len[i] for i, c in xs) / sum(
            gt_len[i] for i, _ in xs)
        print(f"  {nivel:6s}: macro {statistics.fmean(c for _, c in a):.5f}"
              f"->{statistics.fmean(c for _, c in b):.5f}  "
              f"micro {micro(a):.4f}->{micro(b):.4f}  "
              f"(intentadas {n_int}, ganadas {n_gano})")


def techo_forzado(cer: dict, gt_len: dict) -> None:
    """El techo absoluto del escalafón: nivel2 FORZADO en toda página."""
    print("\n=== techo del escalafón (nivel2 FORZADO, exp_nivel2) ===")
    for nivel in ("limpia", "media", "fuerte"):
        ids = sorted({k[1] for k in cer if k[2] == nivel and k[0] == "normal"})
        if not ids or ("nivel2", ids[0], nivel) not in cer:
            continue
        micro = lambda cfg: sum(
            cer[(cfg, i, nivel)]["cer"] * gt_len[i] for i in ids) / sum(
            gt_len[i] for i in ids)
        macro = lambda cfg: statistics.fmean(
            cer[(cfg, i, nivel)]["cer"] for i in ids)
        print(f"  {nivel:6s}: micro {micro('normal'):.4f}->{micro('nivel2'):.4f}"
              f"  macro {macro('normal'):.5f}->{macro('nivel2'):.5f}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    paginas, cer, gt_len = cargar()
    print(f"{len(paginas)} páginas legere-default; T={TEMPERATURA}")
    verificar_fuentes(paginas, cer)

    # 1. distribución del señal por variante (línea calibrada < 0.578 ≡ cruda
    #    < 0.85, la definición vigente de producción re-expresada)
    print("\n=== prop_conf_baja calibrada (linea_cal<0.578 ≡ raw<0.85) ===")
    for v in VARIANTES:
        xs = sorted(prop_baja(p["confs"], 0.578)
                    for p in paginas if p["variante"] == v)
        q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))]
        print(f"  {v:6s}: med {q(.5):.3f}  p75 {q(.75):.3f}  p90 {q(.90):.3f}"
              f"  p95 {q(.95):.3f}  max {xs[-1]:.3f}")

    # 2. el barrido exhaustivo de feasibilidad (refuta la meta 70/5)
    feasibilidad(paginas)

    # 3. techo del mecanismo y mejores puntos de operación factibles
    techo_forzado(cer, gt_len)
    coser(paginas, cer, gt_len, 0.52, 0.0185)   # máx captura (limpia 3/43 = 7 %)
    coser(paginas, cer, gt_len, 0.60, 0.1039)   # limpia <= 5 % (2/43)
    coser(paginas, cer, gt_len, 0.52, 0.05)     # limpia = 0 disparos


if __name__ == "__main__":
    main()
