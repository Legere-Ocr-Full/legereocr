"""Valida el corpus fase 0: LegereOCR sobre las imágenes LIMPIAS, CER/WER contra el GT.

Una página NATIVA limpia (render digital perfecto a 300 DPI) debería salir con
CER de un dígito bajo (<2-3 %). Si da un CER altísimo, el problema no es el
OCR: es el GT (orden de extracción raro, texto invisible, capa rota) — la
página se descarta del corpus y se repone:

  1. ``validar_corpus.py --marcar-exclusiones``  → apunta los ``origen_hash``
     con ``cer > --umbral-descarte`` en ``exclusiones.json``.
  2. ``construir_corpus.py --fase render``       → re-elige saltándolos.
  3. repetir hasta que todas las nativas pasen; entonces ``--fase degradar``.

Las SINTÉTICAS con CER alto no se excluyen jamás: su GT es exacto por
construcción, así que un CER alto ahí es un hallazgo sobre el motor (o sobre
la legibilidad de la página) y se reporta tal cual.

Detalles de medición:

- El texto OCR comparado es el del producto (líneas confiables en orden de
  lectura, política de ``Legere.texto``): mide lo que un usuario recibe.
- La imagen se ingiere con el comportamiento por defecto de la librería
  (incluido el tope de trabajo ``LEGERE_MAX_LADO_IMG``): un render carta a
  300 DPI (3300 px) sufre la reducción ~0.97 estándar — es lo que verá
  cualquier escaneo real a 300 DPI, no se desactiva.
- La alineación por línea usa TODAS las líneas (confiables + dudosas): las
  dudosas son justo la región interesante para calibrar confianza. Los pares
  ``(confianza, correcta)`` van a ``pares_calibracion_limpias.jsonl``.

Salidas (gitignoradas): ``informe_validacion.json``,
``pares_calibracion_limpias.jsonl`` y resumen por consola.

Uso:
  .venv\\Scripts\\python.exe benchmark\\fase0\\validar_corpus.py
  ... validar_corpus.py --n 5                    # mínimo del enunciado
  ... validar_corpus.py --marcar-exclusiones     # además escribe exclusiones
"""

from __future__ import annotations

import argparse
import json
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

import metricas                                   # noqa: E402
from legereocr import Legere                      # noqa: E402
from legereocr.post import lineas_confiables      # noqa: E402

DIR_CORPUS = AQUI / "corpus"
ARCHIVO_EXCLUSIONES = AQUI / "exclusiones.json"
UMBRAL_DESCARTE = 0.15    # "altísimo" para una nativa limpia = GT sucio
CER_ESPERADO_LIMPIA = 0.03


def medir_item(legere: Legere, dir_corpus: Path, item: dict) -> dict:
    ruta_png = dir_corpus / item["variantes"]["limpia"]["archivo"]
    gt = (dir_corpus / item["gt"]).read_text(encoding="utf-8")

    t0 = time.perf_counter()
    doc = legere.analizar(ruta_png)
    tiempo_ms = (time.perf_counter() - t0) * 1000.0
    pagina = doc.paginas[0]

    confiables = lineas_confiables(pagina)
    texto_ocr = "\n".join(linea.texto for linea in confiables if linea.texto)
    todas = [(linea.texto, linea.confianza) for linea in pagina.lineas if linea.texto]
    alineacion = metricas.alinear_lineas(gt, todas)

    pares = alineacion.pares
    correctas = sum(1 for p in pares if p.correcta)
    return {
        "id": item["id"], "fuente": item["fuente"],
        "origen_hash": item.get("origen_hash"),
        "cer": round(metricas.cer(gt, texto_ocr), 5),
        "wer": round(metricas.wer(gt, texto_ocr), 5),
        "chars_gt": item["chars_gt"],
        "n_lineas_ocr": len(pagina.lineas),
        "n_confiables": len(confiables),
        "conf_media": round(statistics.fmean([l.confianza for l in confiables]), 4)
        if confiables else None,
        "n_pares": len(pares),
        "n_pares_correctos": correctas,
        "n_gt_sin_emparejar": len(alineacion.gt_sin_emparejar),
        "tiempo_ms": round(tiempo_ms, 1),
        "_pares": [(item["id"], p.confianza, p.correcta, round(p.similitud, 4),
                    None if p.cer_linea is None else round(p.cer_linea, 4))
                   for p in pares],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n", type=int, default=0,
                        help="cuántas imágenes limpias validar (0 = todas)")
    parser.add_argument("--fuente", choices=("todas", "nativo", "sintetico"),
                        default="todas")
    parser.add_argument("--umbral-descarte", type=float, default=UMBRAL_DESCARTE)
    parser.add_argument("--marcar-exclusiones", action="store_true",
                        help="apunta los origen_hash con CER alto en exclusiones.json")
    parser.add_argument("--dir", type=Path, default=DIR_CORPUS)
    parser.add_argument("--salida", type=Path, default=AQUI / "informe_validacion.json")
    args = parser.parse_args()

    manifest = json.loads((args.dir / "manifest.json").read_text(encoding="utf-8"))
    items = [i for i in manifest["items"]
             if args.fuente == "todas" or i["fuente"] == args.fuente]
    if args.n:
        items = items[:args.n]
    print(f"validando {len(items)} imágenes limpias contra su GT…")

    legere = Legere(perfil="auto", modelos_dir=RAIZ / "modelos")
    registros, pares_calibracion = [], []
    for n, item in enumerate(items, start=1):
        registro = medir_item(legere, args.dir, item)
        pares_calibracion.extend(registro.pop("_pares"))
        registros.append(registro)
        marca = " <-- GT SOSPECHOSO" if (registro["fuente"] == "nativo"
                                         and registro["cer"] > args.umbral_descarte) else ""
        print(f"  [{n:2d}/{len(items)}] {registro['id']} {registro['fuente']:9s} "
              f"CER={registro['cer']:.4f} WER={registro['wer']:.4f} "
              f"lineas={registro['n_confiables']:3d} {registro['tiempo_ms']:7.0f} ms{marca}")

    # ---- resumen ----
    por_fuente: dict[str, list[dict]] = {}
    for r in registros:
        por_fuente.setdefault(r["fuente"], []).append(r)
    resumen = {}
    for fuente, grupo in sorted(por_fuente.items()):
        cers = [r["cer"] for r in grupo]
        resumen[fuente] = {
            "n": len(grupo),
            "cer_media": round(statistics.fmean(cers), 5),
            "cer_mediana": round(statistics.median(cers), 5),
            "cer_max": round(max(cers), 5),
            "wer_media": round(statistics.fmean([r["wer"] for r in grupo]), 5),
            "bajo_3pct": sum(1 for c in cers if c <= CER_ESPERADO_LIMPIA),
        }
        print(f"{fuente}: n={len(grupo)} CER media={resumen[fuente]['cer_media']:.4f} "
              f"mediana={resumen[fuente]['cer_mediana']:.4f} "
              f"max={resumen[fuente]['cer_max']:.4f} "
              f"({resumen[fuente]['bajo_3pct']}/{len(grupo)} con CER<=3%)")

    sospechosos = [r for r in registros
                   if r["fuente"] == "nativo" and r["cer"] > args.umbral_descarte]
    informe = {
        "fecha": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parametros": {"n": args.n or len(items), "fuente": args.fuente,
                       "umbral_descarte": args.umbral_descarte},
        "resumen": resumen,
        "gt_sospechosos": [{"id": r["id"], "origen_hash": r["origen_hash"],
                            "cer": r["cer"]} for r in sospechosos],
        "por_item": registros,
    }
    args.salida.write_text(json.dumps(informe, ensure_ascii=False, indent=1),
                           encoding="utf-8")
    with open(AQUI / "pares_calibracion_limpias.jsonl", "w", encoding="utf-8") as f:
        for gt_id, conf, correcta, sim, cer_linea in pares_calibracion:
            f.write(json.dumps({"id": gt_id, "variante": "limpia", "confianza": conf,
                                "correcta": correcta, "similitud": sim,
                                "cer_linea": cer_linea}) + "\n")
    print(f"informe: {args.salida}")
    print(f"pares de calibración: {len(pares_calibracion)} "
          f"-> pares_calibracion_limpias.jsonl")

    if sospechosos:
        print(f"\n{len(sospechosos)} página(s) nativa(s) con GT sospechoso "
              f"(CER > {args.umbral_descarte}):")
        for r in sospechosos:
            print(f"  {r['id']} origen={r['origen_hash']} CER={r['cer']:.3f}")
        if args.marcar_exclusiones:
            previas = set()
            if ARCHIVO_EXCLUSIONES.exists():
                previas = set(json.loads(
                    ARCHIVO_EXCLUSIONES.read_text(encoding="utf-8")).get("excluidos", []))
            nuevas = previas | {r["origen_hash"] for r in sospechosos}
            ARCHIVO_EXCLUSIONES.write_text(json.dumps({
                "_nota": ("origen_hash (sha1 truncado de ruta|página, irreversible) de "
                          "páginas nativas DESCARTADAS por GT sucio: construir_corpus.py "
                          "las salta y repone deterministamente."),
                "excluidos": sorted(nuevas),
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"exclusiones.json actualizado ({len(nuevas)} en total); "
                  f"re-ejecuta construir_corpus.py --fase render")
        else:
            print("(usa --marcar-exclusiones para descartarlas y reponer)")
    else:
        print("\ntodas las nativas limpias pasan el umbral: GT sano.")


if __name__ == "__main__":
    main()
