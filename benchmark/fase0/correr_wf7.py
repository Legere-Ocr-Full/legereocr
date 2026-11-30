"""fase 7-Lenguaje: corre el corpus GT fase 0 con beam + KenLM es-legal + hotwords.

Mismo aparato que ``correr_legere.py`` (paquete congelado, JSONL incremental
reanudable, registros con la MISMA forma para reutilizar la síntesis), con las
configs de la decisión del default de ``Perfil.beam``:

  beam-off-guardia    defaults reales (nivel2 on) SIN beam, paquete NUEVO —
                      guardia de identidad contra la referencia 0.0674
                      (resultados_legere_default_real.json / legere-nivel2):
                      los textos deben ser IDÉNTICOS (los cambios del paquete
                      son inertes con beam off). Se corre solo en subconjunto.
  beam-dudosas        defaults reales + beam="dudosas" + LM es-legal (default
                      del perfil) + hotwords base del dominio es-legal (112)
  beam-dudosas-sinhw  ídem SIN hotwords — ¿el LM solo ya paga?
  beam-siempre        defaults reales + beam="siempre" + LM + hotwords, SOLO
                      variantes media+fuerte (86 imágenes): el costo de
                      decodificar TODO con beam solo puede justificarse donde
                      hay error que rescatar

El LM entra por la vía del producto (``Perfil.lm_ruta`` resuelto hacia
``modelos/lm/es_legal_4gram.bin``), no por LEGERE_LM: esta corrida mide
exactamente lo que un usuario con el artefacto instalado obtendría. El
calentamiento fuerza ``_asegurar_beam()`` para que la carga del LM (~0.3 s)
no contamine el tiempo de la primera imagen.

Uso (por tandas, reanudable):
  .venv\\Scripts\\python.exe benchmark\\fase0\\correr_wf7.py --configs beam-dudosas --n 20
  .venv\\Scripts\\python.exe benchmark\\fase0\\correr_wf7.py --configs beam-dudosas --reanudar
  .venv\\Scripts\\python.exe benchmark\\fase0\\correr_wf7.py --configs beam-off-guardia --n 6

Salidas (gitignoradas): resultados_wf7.json / resultados_wf7.jsonl
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--paquete", type=Path, default=AQUI / "_paq_wf7")
_DIR_PAQUETE = _pre_parser.parse_known_args()[0].paquete.resolve()
sys.path.insert(0, str(_DIR_PAQUETE))

import legereocr                                              # noqa: E402
from legereocr import Legere, __version__ as VERSION_LEGERE   # noqa: E402
from legereocr.dominios import es_legal                       # noqa: E402
from legereocr.hardware import detectar_hardware, ram_disponible_mb  # noqa: E402
from legereocr.perfiles import resolver_perfil                # noqa: E402
from legereocr.post import lineas_confiables                  # noqa: E402

RUTA_PAQUETE = Path(legereocr.__file__).resolve().parent
DIR_CORPUS = AQUI / "corpus"
MODELOS = RAIZ / "modelos"
VARIANTES = ("limpia", "leve", "media", "fuerte")

# Defaults REALES del producto: nivel2 activo (la referencia 0.0674 se midió
# así — config legere-nivel2 de resultados_legere_default_real.json).
ENV_BASE = {"LEGERE_NIVEL2": "1"}

# config → (kwargs extra de Legere(), hotwords sí/no, variantes a correr)
# beam-off-guardia pasa beam="off" EXPLÍCITO: en el paquete fase 7.1 la resolución
# del default ya sube beam a "dudosas" con pyctcdecode+LM presentes (en el
# congelado original _paq_wf7 esa resolución no existía y Legere() era off).
CONFIGS: dict[str, dict] = {
    "beam-off-guardia": {"kwargs": {"beam": "off"}, "hotwords": False,
                         "variantes": VARIANTES},
    "beam-dudosas": {"kwargs": {"beam": "dudosas"}, "hotwords": True,
                     "variantes": VARIANTES},
    "beam-dudosas-sinhw": {"kwargs": {"beam": "dudosas"}, "hotwords": False,
                           "variantes": VARIANTES},
    "beam-siempre": {"kwargs": {"beam": "siempre"}, "hotwords": True,
                     "variantes": ("media", "fuerte")},
}


def _hash_codigo() -> str:
    h = hashlib.sha256()
    for ruta in sorted(RUTA_PAQUETE.rglob("*.py")):
        h.update(ruta.relative_to(RUTA_PAQUETE).as_posix().encode())
        h.update(ruta.read_bytes())
    return h.hexdigest()[:16]


def _sanear_entorno() -> None:
    for clave in [k for k in os.environ if k.startswith("LEGERE_")]:
        del os.environ[clave]
    os.environ.update(ENV_BASE)


def medir_imagen(legere: Legere, item: dict, variante: str) -> dict:
    """Misma forma de registro que correr_legere.medir_imagen (síntesis común)."""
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


def correr_config(nombre: str, items: list[dict], perfil_base: str,
                  f_jsonl, previos: dict) -> tuple[dict, list[dict]]:
    cfg = CONFIGS[nombre]
    _sanear_entorno()
    hotwords = es_legal.hotwords() if cfg["hotwords"] else None
    legere = Legere(perfil=perfil_base, modelos_dir=MODELOS,
                    hotwords=hotwords, **cfg["kwargs"])
    variantes = cfg["variantes"]
    pendientes = [(item, variante) for item in items for variante in variantes
                  if (item["id"], variante) not in previos]

    calentamiento_ms = None
    if pendientes:
        t0 = time.perf_counter()
        if cfg["kwargs"].get("beam", "off") != "off":
            legere._asegurar_beam()       # carga del LM fuera de la medición
        legere.analizar(DIR_CORPUS / items[0]["variantes"]["limpia"]["archivo"])
        calentamiento_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    hechos = dict(previos)
    for n, (item, variante) in enumerate(pendientes, start=1):
        registro = medir_imagen(legere, item, variante)
        hechos[(item["id"], variante)] = registro
        f_jsonl.write(json.dumps({"config": nombre, **registro},
                                 ensure_ascii=False) + "\n")
        f_jsonl.flush()
        d = registro["diagnostico"]
        print(f"  [{n:3d}/{len(pendientes)}] {registro['id']}__{variante:6s} "
              f"lineas={registro['n_confiables']:3d}/{registro['n_lineas']:3d} "
              f"beam={d.get('n_beam_decodificadas', 0):3d}dec/"
              f"{d.get('n_beam_cambiadas', 0):2d}cam "
              f"t_beam={(d.get('tiempos_ms') or {}).get('beam', 0.0):7.0f}ms "
              f"{registro['tiempo_ms']:7.0f} ms", flush=True)

    registros = [hechos[(item["id"], variante)]
                 for item in items for variante in variantes
                 if (item["id"], variante) in hechos]
    perfil = legere.perfil
    meta = {"kwargs": {k: v for k, v in cfg["kwargs"].items()},
            "hotwords": len(hotwords) if hotwords else 0,
            "variantes": list(variantes),
            "env": ENV_BASE,
            "perfil": {"nombre": perfil.nombre, "beam": perfil.beam,
                       "lm_ruta": Path(perfil.lm_ruta).name if perfil.lm_ruta else None,
                       "lm_unigramas": Path(perfil.lm_unigramas).name
                       if perfil.lm_unigramas else None,
                       "umbral_confianza": perfil.umbral_confianza,
                       "reocr": perfil.reocr, "nivel2": perfil.nivel2,
                       "workers": perfil.workers, "rec_batch": perfil.rec_batch},
            "calentamiento_ms": calentamiento_ms,
            "contexto": {"ram_disponible_mb": ram_disponible_mb()},
            "n_imagenes": len(registros),
            "tiempo_medio_ms": round(statistics.fmean(
                [r["tiempo_ms"] for r in registros]), 1) if registros else None,
            "beam_ms_total": round(sum(
                (r["diagnostico"].get("tiempos_ms") or {}).get("beam", 0.0)
                for r in registros), 1),
            "n_beam_decodificadas_total": sum(
                int(r["diagnostico"].get("n_beam_decodificadas", 0) or 0)
                for r in registros),
            "n_beam_cambiadas_total": sum(
                int(r["diagnostico"].get("n_beam_cambiadas", 0) or 0)
                for r in registros)}
    del legere
    gc.collect()
    return meta, registros


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="fase 7: beam + LM sobre el corpus GT")
    parser.add_argument("--paquete", type=Path, default=AQUI / "_paq_wf7")
    parser.add_argument("--n", type=int, default=0, help="bases (0 = las 43)")
    parser.add_argument("--configs", default="beam-dudosas")
    parser.add_argument("--salida", type=Path, default=AQUI / "resultados_wf7.json")
    parser.add_argument("--jsonl", type=Path, default=AQUI / "resultados_wf7.jsonl")
    parser.add_argument("--reanudar", action="store_true")
    args = parser.parse_args()

    nombres = [n.strip() for n in args.configs.split(",") if n.strip()]
    desconocidas = [n for n in nombres if n not in CONFIGS]
    if desconocidas:
        sys.exit(f"configs desconocidas: {desconocidas}; válidas: {list(CONFIGS)}")

    manifest = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][:args.n] if args.n else manifest["items"]

    hw = detectar_hardware()
    hash_inicio = _hash_codigo()
    _sanear_entorno()
    perfil_base = resolver_perfil("auto", hw=hw, modelos_dir=MODELOS).nombre
    print(f"fase 7: {len(items)} bases, configs {nombres}; perfil {perfil_base}; "
          f"paquete {RUTA_PAQUETE} (hash {hash_inicio})", flush=True)

    previos_por_config: dict[str, dict] = {n: {} for n in nombres}
    if args.reanudar and args.jsonl.exists():
        with open(args.jsonl, encoding="utf-8") as f:
            for linea in f:
                try:
                    r = json.loads(linea)
                    previos_por_config.setdefault(r["config"], {}).setdefault(
                        (r["id"], r["variante"]), r)
                except (json.JSONDecodeError, KeyError):
                    pass
        print("reanudación: " + ", ".join(
            f"{n}={len(previos_por_config.get(n, {}))}" for n in nombres), flush=True)

    inicio = datetime.now(timezone.utc)
    configs_meta, resultados = {}, []
    modo = "a" if args.reanudar and args.jsonl.exists() else "w"
    with open(args.jsonl, modo, encoding="utf-8") as f_jsonl:
        for nombre in nombres:
            print(f"\n== {nombre} ==", flush=True)
            t_config = time.perf_counter()
            meta, registros = correr_config(nombre, items, perfil_base, f_jsonl,
                                            previos_por_config.get(nombre, {}))
            meta["duracion_config_s"] = round(time.perf_counter() - t_config, 1)
            configs_meta[nombre] = meta
            resultados.extend({"config": nombre, **r} for r in registros)
            print(f"-- {nombre}: {meta['n_imagenes']} imágenes, "
                  f"media {meta['tiempo_medio_ms']} ms, "
                  f"beam total {meta['beam_ms_total']} ms, "
                  f"{meta['n_beam_cambiadas_total']} líneas cambiadas", flush=True)

    informe = {
        "_nota": "Derivado de documentos reales: NO versionar.",
        "fecha_inicio": inicio.isoformat(timespec="seconds"),
        "fecha_fin": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "maquina": hw, "perfil_auto_resuelto": perfil_base,
        "paquete_medido": str(RUTA_PAQUETE),
        "version": VERSION_LEGERE,
        "hash_codigo": {"inicio": hash_inicio, "fin": _hash_codigo()},
        "env_base": ENV_BASE,
        "corpus": {"n_bases": len(items)},
        "configs": configs_meta,
        "resultados": resultados,
    }
    args.salida.write_text(json.dumps(informe, ensure_ascii=False,
                                      separators=(",", ":")), encoding="utf-8")
    print(f"\nresultados: {args.salida} ({args.salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
