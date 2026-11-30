"""Experimento fase 0: ¿el escalafón nivel 2 paga? ¿y sauvola dentro de la receta agresiva?

Mide CER/WER con ground truth sobre el corpus fase 0 en tres configuraciones:

  (a) ``normal``          pipeline de producción SIN escalafón (LEGERE_NIVEL2=0).
  (b) ``nivel2``          escalafón FORZADO en toda página (umbral de disparo
                          -1 y tope de tiempo infinito): toda página corre la
                          receta nivel 2 y se conserva el mejor resultado —
                          el mecanismo de producción con el disparador abierto,
                          su techo de efecto.
  (c) ``nivel2_sauvola``  como (b) pero la receta agresiva termina en
                          ``recetas.sauvola`` (binarización adaptativa):
                          parchea ``legereocr.pre.corregir`` SOLO durante esta
                          configuración.

Conjuntos:

  * degradadas: variantes ``media`` y ``fuerte`` del corpus (43 bases × 2) —
    el terreno donde el escalafón debería pagar. Configs a, b y c.
  * limpias: las 43 variantes ``limpia`` — la regla de oro (una página limpia
    no debe empeorar). Configs a y b: si ni FORZADO el escalafón daña las
    limpias, el disparador real (prop_conf_baja > 0.35) menos.

Para la decisión también se reporta el subconjunto DISPARADO: las degradadas
cuya corrida (a) quedó con ``prop_conf_baja > api.NIVEL2_PROP_CONF_BAJA`` —
en producción el escalafón solo actúa ahí, así que ese recorte (a vs b) es el
efecto esperable en producción.

Medición de texto: ``lineas_confiables`` en orden de lectura (lo que recibe el
usuario, política de ``Legere.texto``), igual que ``validar_corpus.py``; se
reporta además ``cer_todas`` (todas las líneas) para distinguir mejora de
lectura de mera reclasificación de dudosas.

Tiempos: el grueso se reporta de la corrida única (informativo). Lo AFIRMABLE
sale de ``--reps-tiempo`` (default 3): un subconjunto fijo de 12 degradadas
(6 media + 6 fuerte, elegidas determinísticamente por id) se corre N veces por
config tras un calentamiento, y se reporta la MEDIANA por página; de paso se
verifica determinismo (el CER de cada página debe repetirse exacto).

Reproducibilidad: corpus construido con semilla 42 (``construir_corpus.py``);
el experimento no usa azar. Salida: ``exp_nivel2_resultados.json`` (carpeta
gitignorada) + tabla por consola.

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\exp_nivel2.py            # protocolo completo
  ... exp_nivel2.py --n 6 --reps-tiempo 0                               # humo rápido
  ... exp_nivel2.py --solo-tiempos                                      # solo repeticiones
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
AQUI = Path(__file__).resolve().parent
for ruta in (str(RAIZ), str(AQUI)):
    if ruta not in sys.path:
        sys.path.insert(0, ruta)

import metricas                                    # noqa: E402
import legereocr.api as api                        # noqa: E402
import legereocr.pre as pre_pkg                    # noqa: E402
from legereocr import Legere                       # noqa: E402
from legereocr.post import lineas_confiables       # noqa: E402
from legereocr.pre import recetas                  # noqa: E402

DIR_CORPUS = AQUI / "corpus"
SALIDA_DEFECTO = AQUI / "exp_nivel2_resultados.json"
N_REPS_SUBSET = 12          # páginas del subconjunto de tiempos (6 media + 6 fuerte)

# Valores de producción, restaurados tras cada config (los parches de b/c los pisan).
_PROP_ORIGINAL = api.NIVEL2_PROP_CONF_BAJA
_TMAX_ORIGINAL = api.NIVEL2_TIEMPO_MAX_S
_CORREGIR_ORIGINAL = pre_pkg.corregir


def _corregir_con_sauvola(img, diag, nivel: int = 1):
    """Receta agresiva + sauvola al final (config c); nivel 1 queda intacto."""
    salida, transformacion = _CORREGIR_ORIGINAL(img, diag, nivel)
    if nivel >= 2:
        salida = recetas.sauvola(salida)
    return salida, transformacion


def aplicar_config(nombre: str) -> None:
    """Deja el proceso en la configuración pedida (idempotente)."""
    restaurar()
    if nombre == "normal":
        os.environ["LEGERE_NIVEL2"] = "0"
    elif nombre in ("nivel2", "nivel2_sauvola"):
        os.environ["LEGERE_NIVEL2"] = "1"
        api.NIVEL2_PROP_CONF_BAJA = -1.0           # toda página reintenta
        api.NIVEL2_TIEMPO_MAX_S = float("inf")     # sin tope (medimos el techo)
        if nombre == "nivel2_sauvola":
            pre_pkg.corregir = _corregir_con_sauvola
    else:
        raise ValueError(f"config desconocida: {nombre!r}")


def restaurar() -> None:
    os.environ.pop("LEGERE_NIVEL2", None)
    api.NIVEL2_PROP_CONF_BAJA = _PROP_ORIGINAL
    api.NIVEL2_TIEMPO_MAX_S = _TMAX_ORIGINAL
    pre_pkg.corregir = _CORREGIR_ORIGINAL


def medir_pagina(legere: Legere, item: dict, nivel: str) -> dict:
    ruta_png = DIR_CORPUS / item["variantes"][nivel]["archivo"]
    gt = (DIR_CORPUS / item["gt"]).read_text(encoding="utf-8")
    t0 = time.perf_counter()
    pagina = legere.analizar(ruta_png).paginas[0]
    tiempo_ms = (time.perf_counter() - t0) * 1000.0

    confiables = lineas_confiables(pagina)
    texto = "\n".join(ln.texto for ln in confiables if ln.texto)
    texto_todas = "\n".join(ln.texto for ln in pagina.lineas if ln.texto)
    d = pagina.diagnostico
    return {
        "id": item["id"], "fuente": item["fuente"], "nivel": nivel,
        "cer": round(metricas.cer(gt, texto), 5),
        "wer": round(metricas.wer(gt, texto), 5),
        "cer_todas": round(metricas.cer(gt, texto_todas), 5),
        "n_lineas": len(pagina.lineas),
        "n_confiables": len(confiables),
        "conf_media": d.get("confianza_media"),
        "prop_conf_baja": d.get("prop_conf_baja"),
        "nivel2_intentado": d.get("nivel2_intentado", False),
        "nivel2_gano": d.get("nivel2_gano", False),
        "nivel2_ms": d.get("tiempos_ms", {}).get("nivel2"),
        "tiempo_ms": round(tiempo_ms, 1),
    }


def correr_config(legere: Legere, config: str, pares: list[tuple[dict, str]],
                  etiqueta: str) -> list[dict]:
    aplicar_config(config)
    registros = []
    for n, (item, nivel) in enumerate(pares, start=1):
        r = medir_pagina(legere, item, nivel)
        r["config"] = config
        registros.append(r)
        marca = ""
        if r["nivel2_intentado"]:
            marca = " n2:gana" if r["nivel2_gano"] else " n2:no"
        print(f"  [{etiqueta} {config:14s} {n:3d}/{len(pares)}] {r['id']} "
              f"{nivel:6s} CER={r['cer']:.4f} {r['tiempo_ms']:7.0f} ms{marca}",
              flush=True)
    restaurar()
    return registros


def resumen(registros: list[dict]) -> dict:
    cers = [r["cer"] for r in registros]
    wers = [r["wer"] for r in registros]
    if not cers:
        return {}
    return {
        "n": len(cers),
        "cer_media": round(statistics.fmean(cers), 5),
        "cer_mediana": round(statistics.median(cers), 5),
        "wer_media": round(statistics.fmean(wers), 5),
        "tiempo_medio_ms": round(statistics.fmean(r["tiempo_ms"]
                                                  for r in registros), 1),
        "n_nivel2_intentado": sum(r["nivel2_intentado"] for r in registros),
        "n_nivel2_gano": sum(r["nivel2_gano"] for r in registros),
    }


def subset_tiempos(items: list[dict]) -> list[tuple[dict, str]]:
    """12 degradadas fijas (6 media + 6 fuerte) elegidas por id ordenado."""
    ordenados = sorted(items, key=lambda i: i["id"])
    paso = max(1, len(ordenados) // (N_REPS_SUBSET // 2))
    elegidos = ordenados[::paso][:N_REPS_SUBSET // 2]
    return ([(it, "media") for it in elegidos]
            + [(it, "fuerte") for it in elegidos])


def medir_tiempos(legere: Legere, items: list[dict], configs: list[str],
                  reps: int) -> dict:
    """Mediana por página de ``reps`` corridas del subconjunto fijo, por config.

    Antes de medir se calienta con 2 páginas (carga de sesiones ONNX y caches).
    Verifica determinismo: el CER de cada página debe ser idéntico entre reps.
    """
    pares = subset_tiempos(items)
    print(f"\n— tiempos: {len(pares)} páginas × {reps} reps × {len(configs)} "
          f"configs (mediana por página; calentamiento aparte) —")
    aplicar_config("normal")
    for item, nivel in pares[:2]:
        medir_pagina(legere, item, nivel)            # calentamiento
    salida: dict[str, dict] = {}
    for config in configs:
        aplicar_config(config)
        por_rep: list[list[float]] = []
        cers_previos: list[float] | None = None
        determinista = True
        for rep in range(reps):
            registros = [medir_pagina(legere, item, nivel)
                         for item, nivel in pares]
            por_rep.append([r["tiempo_ms"] for r in registros])
            cers = [r["cer"] for r in registros]
            if cers_previos is not None and cers != cers_previos:
                determinista = False
                print(f"  ¡OJO! CER no determinista en {config} rep {rep + 1}")
            cers_previos = cers
            print(f"  {config:14s} rep {rep + 1}/{reps}: "
                  f"{statistics.fmean(por_rep[-1]) / 1000.0:.2f} s/pág media",
                  flush=True)
        medias_rep = [statistics.fmean(tiempos) for tiempos in por_rep]
        salida[config] = {
            "n_paginas": len(pares), "reps": reps,
            "s_pagina_por_rep": [round(m / 1000.0, 3) for m in medias_rep],
            "s_pagina_mediana": round(statistics.median(medias_rep) / 1000.0, 3),
            "determinista": determinista if reps > 1 else None,
        }
    restaurar()
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=0,
                        help="bases del corpus a usar (0 = las 43)")
    parser.add_argument("--reps-tiempo", type=int, default=3)
    parser.add_argument("--solo-tiempos", action="store_true")
    parser.add_argument("--configs", nargs="*", default=None,
                        choices=["normal", "nivel2", "nivel2_sauvola"],
                        help="configs a medir en la pasada de tiempos (default: "
                             "las tres). Permite partir la tanda REPS-IDLE en "
                             "procesos cortos; los resultados se FUSIONAN sobre "
                             "tiempos_reps existente.")
    parser.add_argument("--salida", type=Path, default=SALIDA_DEFECTO)
    args = parser.parse_args()

    manifest = json.loads((DIR_CORPUS / "manifest.json").read_text(encoding="utf-8"))
    items = manifest["items"][:args.n] if args.n else manifest["items"]
    legere = Legere(perfil="auto", modelos_dir=RAIZ / "modelos")
    print(f"{len(items)} bases | perfil {legere.perfil.nombre} | "
          f"corpus semilla {manifest['semilla']}")

    # --solo-tiempos FUSIONA sobre el resultado existente: sin esto, la pasada
    # de tiempos (REPS-IDLE, recomendada en RESULTADOS-FASE0.md §6) sobrescribía
    # el archivo y destruía por_pagina/resumen/decision de la corrida con CER
    # (que sintetizar.py consume).
    resultado: dict = {}
    if args.solo_tiempos and args.salida.exists():
        try:
            resultado = json.loads(args.salida.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            resultado = {}
    if resultado:
        resultado["fecha_tiempos"] = datetime.now(timezone.utc).isoformat(
            timespec="seconds")
        resultado.setdefault("parametros", {})["reps_tiempo"] = args.reps_tiempo
    else:
        resultado = {
            "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "parametros": {"n_bases": len(items), "reps_tiempo": args.reps_tiempo,
                           "umbral_disparo_produccion": _PROP_ORIGINAL,
                           "tope_tiempo_produccion_s": _TMAX_ORIGINAL,
                           "perfil": legere.perfil.nombre},
        }

    try:
        if not args.solo_tiempos:
            degradadas = [(it, nv) for it in items for nv in ("media", "fuerte")]
            limpias = [(it, "limpia") for it in items]
            registros: list[dict] = []
            for config in ("normal", "nivel2", "nivel2_sauvola"):
                registros += correr_config(legere, config, degradadas, "deg")
            for config in ("normal", "nivel2"):
                registros += correr_config(legere, config, limpias, "lim")
            resultado["por_pagina"] = registros

            # --- agregados ---
            def grupo(config, niveles):
                return [r for r in registros if r["config"] == config
                        and r["nivel"] in niveles]

            deg = ("media", "fuerte")
            resumenes = {
                "degradadas": {c: resumen(grupo(c, deg))
                               for c in ("normal", "nivel2", "nivel2_sauvola")},
                "por_nivel": {nv: {c: resumen(grupo(c, (nv,)))
                                   for c in ("normal", "nivel2", "nivel2_sauvola")}
                              for nv in deg},
                "limpias": {c: resumen(grupo(c, ("limpia",)))
                            for c in ("normal", "nivel2")},
            }
            # subconjunto DISPARADO: páginas degradadas que en (a) cruzan el
            # umbral de producción — donde el escalafón actuaría de verdad
            disparadas = {(r["id"], r["nivel"]) for r in grupo("normal", deg)
                          if (r["prop_conf_baja"] or 0) > _PROP_ORIGINAL}
            resumenes["disparadas_produccion"] = {
                "claves": sorted(f"{i}/{n}" for i, n in disparadas),
                **{c: resumen([r for r in grupo(c, deg)
                               if (r["id"], r["nivel"]) in disparadas])
                   for c in ("normal", "nivel2", "nivel2_sauvola")},
            }
            resultado["resumen"] = resumenes

            # --- decisión con números ---
            cer_a = resumenes["degradadas"]["normal"]["cer_media"]
            cer_b = resumenes["degradadas"]["nivel2"]["cer_media"]
            cer_c = resumenes["degradadas"]["nivel2_sauvola"]["cer_media"]
            lim_a = resumenes["limpias"]["normal"]["cer_media"]
            lim_b = resumenes["limpias"]["nivel2"]["cer_media"]
            resultado["decision"] = {
                "nivel2_mejora_degradadas": cer_b < cer_a,
                "delta_cer_degradadas_b_vs_a": round(cer_b - cer_a, 5),
                "limpias_no_empeoran_1pct_abs": lim_b <= lim_a + 0.01,
                "delta_cer_limpias_b_vs_a": round(lim_b - lim_a, 5),
                "nivel2_se_queda": cer_b < cer_a and lim_b <= lim_a + 0.01,
                "sauvola_supera_a_nivel2": cer_c < cer_b,
                "delta_cer_degradadas_c_vs_b": round(cer_c - cer_b, 5),
            }
            _imprimir_tabla(resumenes, resultado["decision"])

        if args.reps_tiempo > 0:
            configs_tiempo = args.configs or ["normal", "nivel2", "nivel2_sauvola"]
            nuevos = medir_tiempos(legere, items, configs_tiempo, args.reps_tiempo)
            # Fusión: una tanda parcial (--configs) no debe borrar las configs
            # ya medidas en pasadas anteriores.
            previos = resultado.get("tiempos_reps") or {}
            previos.update(nuevos)
            resultado["tiempos_reps"] = previos
    finally:
        restaurar()

    args.salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    print(f"\nresultados: {args.salida}")


def _imprimir_tabla(resumenes: dict, decision: dict) -> None:
    print("\n================ CER media (divisor: chars del GT) ================")
    filas = [("degradadas (media+fuerte)", "degradadas"),
             ("· solo media", None), ("· solo fuerte", None),
             ("disparadas en producción", "disparadas_produccion"),
             ("limpias", "limpias")]
    print(f"{'conjunto':28s} {'n':>4s} {'(a) normal':>11s} {'(b) nivel2':>11s} "
          f"{'(c) b+sauvola':>13s}")
    for etiqueta, clave in filas:
        if etiqueta == "· solo media":
            grupo = resumenes["por_nivel"]["media"]
        elif etiqueta == "· solo fuerte":
            grupo = resumenes["por_nivel"]["fuerte"]
        else:
            grupo = resumenes[clave]
        a = grupo.get("normal") or {}
        b = grupo.get("nivel2") or {}
        c = grupo.get("nivel2_sauvola") or {}
        if not a:
            continue
        print(f"{etiqueta:28s} {a.get('n', 0):>4d} "
              f"{a.get('cer_media', float('nan')):>11.4f} "
              f"{b.get('cer_media', float('nan')):>11.4f} "
              + (f"{c['cer_media']:>13.4f}" if c else f"{'—':>13s}"))
    print("\nDECISIÓN:")
    for clave, valor in decision.items():
        print(f"  {clave}: {valor}")


if __name__ == "__main__":
    main()
