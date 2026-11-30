"""Mide el control de calidad por página con verdad sintética (causa conocida).

Uso:  python -I benchmark/con_tope.py --gb 8 -- .venv\\Scripts\\python.exe benchmark\\calidad\\medir.py [--salida r.json] [--reales RUTAS.json]

1. Casos de una página con causa conocida (limpia, borrosa, poca resolución, ruido, poco contraste,
   torcida, girada, cortada, en blanco, sello/firma que NO es blanca): precisión y recall por causa,
   recomendación y correlación de Spearman entre (1 - puntaje) y el CER del OCR.
2. Documento con páginas repetidas (idénticas y re-escaneadas) y plantillas parecidas que NO lo son:
   precisión y recall de duplicadas.
3. ``--reales`` (opcional): lista JSON de rutas de páginas LIMPIAS reales (solo lectura): cuenta cuántas
   disparan algún aviso. Solo imprime conteos, jamás nombres ni contenidos.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from benchmark.calidad import sinteticas as S  # noqa: E402

CAUSAS = ["borrosa", "poca_resolucion", "ruidosa", "poco_contraste", "torcida", "girada",
          "cortada", "en_blanco"]


def casos_una_pagina() -> list[dict]:
    casos: list[dict] = []

    def add(nombre, img, verdad, texto=None, grupo=None):
        casos.append({"nombre": nombre, "img": img, "verdad": set(verdad), "texto": texto,
                      "grupo": grupo or nombre.split(":")[0]})

    for semilla in range(10, 18):
        base, esp = S.pagina(semilla)
        add(f"limpia:{semilla}", base, [], esp)
    for i, sigma in enumerate((3.0, 4.0, 5.0)):
        base, esp = S.pagina(20 + i)
        add(f"borrosa:{sigma}", S.borrosa(base, sigma), ["borrosa"], esp)
    for i, f in enumerate((0.3, 0.25, 0.2)):
        base, esp = S.pagina(30 + i)
        add(f"poca_resolucion:{f}", S.baja_resolucion(base, f), ["poca_resolucion"], esp)
    for i, sg in enumerate((16, 24, 32)):
        base, esp = S.pagina(40 + i)
        add(f"ruidosa:{sg}", S.ruidosa(base, sg, i), ["ruidosa"], esp)
    for i, r in enumerate((50, 40, 30)):
        base, esp = S.pagina(50 + i)
        add(f"poco_contraste:{r}", S.poco_contraste(base, r), ["poco_contraste"], esp)
    for i, g in enumerate((6, 10, 15)):
        base, esp = S.pagina(60 + i)
        add(f"torcida:{g}", S.torcida(base, g), ["torcida"], esp)
    for i, g in enumerate((90, 180, 270)):
        base, esp = S.pagina(70 + i)
        add(f"girada:{g}", S.girada(base, g), ["girada"], esp)
    for i, fr in enumerate((0.10, 0.115, 0.13)):
        base, esp = S.pagina(80 + i)
        add(f"cortada:izq{fr}", S.cortada(base, fr, "izquierda"), ["cortada"])
    base, _ = S.pagina(84)
    add("cortada:der0.3", S.cortada(base, 0.30, "derecha"), ["cortada"])
    for i, v in enumerate(("limpia", "ruido", "sombra", "perforaciones", "reverso")):
        for k in range(2):
            add(f"en_blanco:{v}{k}", S.en_blanco(90 + i * 3 + k, variante=v), ["en_blanco"])
    for k in range(3):
        add(f"sello_firma:{k}", S.con_sello_y_firma(100 + k), [])
    return casos


def _cer(esperado: list[str], leido: str) -> float:
    from rapidfuzz.distance import Levenshtein
    ref = " ".join(" ".join(esperado).split())
    hip = " ".join(leido.split())
    return Levenshtein.distance(ref, hip) / max(1, len(ref))


def _spearman(a: list[float], b: list[float]) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def _auc(positivos: list[float], negativos: list[float]) -> float | None:
    if not positivos or not negativos:
        return None
    gana = sum((p > n) + 0.5 * (p == n) for p in positivos for n in negativos)
    return gana / (len(positivos) * len(negativos))


def _escribir(img, carpeta: Path, nombre: str) -> Path:
    ruta = carpeta / (nombre.replace(":", "_").replace(".", "p") + ".png")
    ok, buf = cv2.imencode(".png", img)
    ruta.write_bytes(buf.tobytes())
    return ruta


def medir_una_pagina(ocr, carpeta: Path) -> dict:
    filas = []
    for c in casos_una_pagina():
        doc = ocr.analizar(_escribir(c["img"], carpeta, c["nombre"]), relaciones=False)
        p = doc.paginas[0]
        cal = p.calidad
        texto = "\n".join(l.texto for l in p.lineas)
        fila = {"caso": c["nombre"], "grupo": c["grupo"], "verdad": sorted(c["verdad"]),
                "puntaje": cal["puntaje"], "causas": cal["causas"], "grav": cal["gravedades"],
                "recomendacion": cal["recomendacion"], "en_blanco": cal["en_blanco"],
                "cer": _cer(c["texto"], texto) if c["texto"] else None}
        filas.append(fila)
    return {"filas": filas, **_agregar(filas)}


def _agregar(filas: list[dict]) -> dict:
    tabla = {}
    for causa in CAUSAS:
        tp = sum(1 for f in filas if causa in f["verdad"] and causa in f["causas"])
        fp = sum(1 for f in filas if causa not in f["verdad"] and causa in f["causas"])
        fn = sum(1 for f in filas if causa in f["verdad"] and causa not in f["causas"])
        tabla[causa] = {"tp": tp, "fp": fp, "fn": fn,
                        "precision": tp / (tp + fp) if tp + fp else None,
                        "recall": tp / (tp + fn) if tp + fn else None}
    limpias = [f for f in filas if f["grupo"] in ("limpia", "sello_firma")]
    con_cer = [f for f in filas if f["cer"] is not None]
    res = {"por_causa": tabla,
           "limpias_con_aviso": sum(1 for f in limpias if f["causas"] or f["recomendacion"] != "ok"),
           "limpias_total": len(limpias),
           "spearman_1menospuntaje_cer": _spearman([1 - f["puntaje"] for f in con_cer],
                                                   [f["cer"] for f in con_cer]) if len(con_cer) > 3 else None}
    # utilidad del puntaje frente al CER real del OCR (verdad: CER > 0.10 = mal leída)
    malas = [f for f in con_cer if f["cer"] > 0.10]
    buenas = [f for f in con_cer if f["cer"] <= 0.02]
    res["auc_cer_mayor_0.10"] = _auc([1 - f["puntaje"] for f in malas], [1 - f["puntaje"] for f in buenas])
    res["mal_leidas"] = len(malas)
    res["mal_leidas_con_aviso"] = sum(1 for f in malas if f["recomendacion"] != "ok")
    res["mal_leidas_re_escanear"] = sum(1 for f in malas if f["recomendacion"] == "re-escanear")
    res["bien_leidas"] = len(buenas)
    res["bien_leidas_sin_aviso"] = sum(1 for f in buenas if f["recomendacion"] == "ok")
    # recomendación: re-escanear para las de imagen graves, ok para limpias
    graves = [f for f in filas if set(f["verdad"]) & {"borrosa", "poca_resolucion", "ruidosa", "poco_contraste", "cortada"}]
    res["re_escanear_en_graves"] = sum(1 for f in graves if f["recomendacion"] == "re-escanear")
    res["graves_total"] = len(graves)
    res["omitir_en_blancas"] = sum(1 for f in filas if "en_blanco" in f["verdad"] and f["recomendacion"] == "omitir")
    res["blancas_total"] = sum(1 for f in filas if "en_blanco" in f["verdad"])
    return res


# ------------------------------------------------------------------------------ duplicadas

def documento_duplicadas() -> tuple[list[np.ndarray], dict[int, tuple[int, str]]]:
    """Páginas y verdad ``{posición: (origen, tipo)}``."""
    pags: list[np.ndarray] = []
    verdad: dict[int, tuple[int, str]] = {}
    for s in range(12):
        pags.append(S.pagina(200 + s)[0])
    # idénticas (copias exactas) y re-escaneadas de páginas distintas
    for origen in (1, 4, 7):
        pags.append(pags[origen].copy())
        verdad[len(pags) - 1] = (origen, "identica")
    for k, origen in enumerate((2, 5, 9)):
        pags.append(S.reescaneo(pags[origen], 300 + k))
        verdad[len(pags) - 1] = (origen, "mismo_contenido")
    # NO duplicadas: misma plantilla (título y marco) con otro texto, y mismas frases con otras cifras
    for k in range(3):
        pags.append(S.pagina(400 + k)[0])
    base_lineas = S.texto_de_relleno(500, 36)
    pags.append(S.pagina(0, lineas=base_lineas)[0])
    cambiadas = [f"{l} {1000 + 13 * i}" for i, l in enumerate(base_lineas)]
    pags.append(S.pagina(0, lineas=base_lineas, titulo="Informe de seguimiento")[0])  # idéntica a la anterior
    verdad[len(pags) - 1] = (len(pags) - 2, "identica")
    pags.append(S.pagina(0, lineas=cambiadas)[0])                                     # otras cifras: NO
    # hojas en blanco repetidas: no cuentan como duplicadas (tienen su propia marca)
    pags.append(S.en_blanco(1))
    pags.append(S.en_blanco(2))
    return pags, verdad


def medir_duplicadas(ocr, carpeta: Path) -> dict:
    from PIL import Image
    pags, verdad = documento_duplicadas()
    pdf = carpeta / "dup.pdf"
    imgs = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pags]
    imgs[0].save(pdf, save_all=True, append_images=imgs[1:], resolution=150)
    doc = ocr.analizar(pdf, relaciones=False)
    hallado = {d["pagina"]: (d["duplicada_de"], d["tipo"]) for d in doc.diagnostico["calidad"]["duplicadas"]}
    tp = sum(1 for k, v in verdad.items() if hallado.get(k, (None, None))[0] == v[0])
    tp_tipo = sum(1 for k, v in verdad.items() if hallado.get(k) == v)
    fp = [k for k in hallado if k not in verdad or hallado[k][0] != verdad[k][0]]
    return {"paginas": len(pags), "verdad": len(verdad), "hallados": len(hallado), "tp_origen": tp,
            "tp_origen_y_tipo": tp_tipo, "falsos_positivos": len(fp),
            "recall": tp / len(verdad), "precision": tp / max(1, len(hallado)),
            "detalle_fp": [(k, hallado[k]) for k in fp]}


def medir_reales(ocr, rutas_json: Path) -> dict:
    rutas = json.loads(rutas_json.read_text(encoding="utf-8"))
    n = avisos = 0
    causas: dict[str, int] = defaultdict(int)
    errores: dict[str, int] = defaultdict(int)
    for ruta in rutas:
        try:
            doc = ocr.analizar(ruta, relaciones=False)
        except Exception as exc:                    # cifrado, corrupto...: se cuenta, sin nombrar el archivo
            errores[type(exc).__name__] += 1
            continue
        for p in doc.paginas:
            n += 1
            c = p.calidad or {}
            if c.get("recomendacion") not in (None, "ok") or c.get("causas"):
                avisos += 1
                for causa in c.get("causas", []):
                    causas[causa] += 1
    return {"paginas": n, "con_aviso": avisos, "por_causa": dict(causas), "archivos_con_error": dict(errores)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida")
    ap.add_argument("--reales")
    ap.add_argument("--solo-reales", action="store_true")
    args = ap.parse_args()
    from legereocr import Legere
    resultado: dict = {}
    with tempfile.TemporaryDirectory() as tmp, Legere() as ocr:
        carpeta = Path(tmp)
        if not args.solo_reales:
            resultado["una_pagina"] = medir_una_pagina(ocr, carpeta)
            resultado["duplicadas"] = medir_duplicadas(ocr, carpeta)
        if args.reales:
            resultado["reales"] = medir_reales(ocr, Path(args.reales))
    if args.solo_reales:
        print("reales:", resultado["reales"])
        return 0
    u = resultado["una_pagina"]
    print("causa             tp fp fn  precision recall")
    for causa, t in u["por_causa"].items():
        pr = "  -  " if t["precision"] is None else f"{t['precision']:.2f}"
        rc = "  -  " if t["recall"] is None else f"{t['recall']:.2f}"
        print(f"{causa:17s} {t['tp']:2d} {t['fp']:2d} {t['fn']:2d}   {pr:>6s}  {rc:>6s}")
    print(f"limpias con aviso: {u['limpias_con_aviso']}/{u['limpias_total']}; "
          f"graves re-escanear: {u['re_escanear_en_graves']}/{u['graves_total']}; "
          f"blancas omitir: {u['omitir_en_blancas']}/{u['blancas_total']}; "
          f"spearman(1-puntaje, CER) = {u['spearman_1menospuntaje_cer']}")
    print(f"AUC(CER>0.10) = {u['auc_cer_mayor_0.10']}; mal leidas con aviso {u['mal_leidas_con_aviso']}/{u['mal_leidas']} "
          f"(re-escanear {u['mal_leidas_re_escanear']}); bien leidas sin aviso {u['bien_leidas_sin_aviso']}/{u['bien_leidas']}")
    print("duplicadas:", {k: v for k, v in resultado["duplicadas"].items() if k != "detalle_fp"},
          resultado["duplicadas"]["detalle_fp"])
    if "reales" in resultado:
        print("reales:", resultado["reales"])
    if args.salida:
        Path(args.salida).write_text(json.dumps(resultado, ensure_ascii=False, indent=1, default=list), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
