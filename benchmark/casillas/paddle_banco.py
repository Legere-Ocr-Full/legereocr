r"""Casillas marcadas: Legere frente a PaddleOCR (PP-OCRv5) y PP-StructureV3 sobre el MISMO banco sintético.

Pasos (el banco son PNG sintéticos con verdad por casilla; nada real):
  1. .venv\Scripts\python.exe -I benchmark\casillas\paddle_banco.py generar CARPETA [--paginas 8]
  2. VENV_PADDLE\Scripts\python.exe -X utf8 benchmark\casillas\paddle_banco.py paddle CARPETA
       (PaddleOCR + PPStructureV3, engine onnxruntime; escribe CARPETA\paddle.json con líneas, polígonos y markdown)
  3. .venv\Scripts\python.exe -I benchmark\casillas\paddle_banco.py medir CARPETA [--glifos]
       (tabla por motor/dpi/nivel; `--glifos` lista los primeros caracteres que Paddle emitió por clase)

Paddle no tiene estado de casilla: lo único que puede decir es si el reconocedor emitió un carácter en el sitio
de la casilla. Una casilla cuenta como «leída» si UNA línea de su OCR cubre el centro de la casilla y empieza por un
glifo; el glifo se clasifica en vacía / marcada con los diccionarios GLIFOS_VACIA / GLIFOS_MARCADA."""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DPIS = (150, 300)
NIVELES = ("limpio", "medio", "fuerte")

GLIFOS_VACIA = set("□☐◻▢○◯⬜口ロ")
GLIFOS_MARCADA = set("☑☒✓✔✗✘×✕✖■▪●◼⬛☓区図凶⊠⊗√✅❌")


def generar(carpeta: Path, paginas: int):
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import sintetico
    carpeta.mkdir(parents=True, exist_ok=True)
    banco = []
    for dpi in DPIS:
        for nivel in NIVELES:
            rng = random.Random(7000 + dpi)
            for i in range(paginas):
                img, verdad = sintetico.pagina(rng, dpi, nivel, formas=("cuadrada", "redonda"))
                nombre = f"c_{dpi}_{nivel}_{i:02d}.png"
                cv2.imwrite(str(carpeta / nombre), img)
                banco.append({"id": nombre, "dpi": dpi, "nivel": nivel, "verdad": verdad})
    (carpeta / "banco.json").write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "paginas,", sum(len(b["verdad"]) for b in banco), "casillas")


def _lineas(res):
    r = res.get("overall_ocr_res", res)
    polys = r.get("rec_polys") if r.get("rec_polys") is not None else r.get("dt_polys")
    return [{"t": t, "caja": [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]}
            for t, p in zip(r["rec_texts"], polys)]


def paddle(carpeta: Path, hilos: int):
    from paddleocr import PPStructureV3, PaddleOCR
    cfg = {"intra_op_num_threads": hilos, "enable_cpu_mem_arena": False}
    ocr = PaddleOCR(engine="onnxruntime", engine_config=cfg, use_doc_orientation_classify=False,
                    use_doc_unwarping=False, use_textline_orientation=False)
    est = PPStructureV3(engine="onnxruntime", engine_config=cfg, use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_formula_recognition=False, use_chart_recognition=False,
                        use_seal_recognition=False, use_table_recognition=False)
    banco = json.loads((carpeta / "banco.json").read_text(encoding="utf-8"))
    out, seg = {}, {"ocr": 0.0, "estructura": 0.0}
    for b in banco:
        ruta = str(carpeta / b["id"])
        t = time.perf_counter()
        r1 = list(ocr.predict(ruta))[0]
        seg["ocr"] += time.perf_counter() - t
        t = time.perf_counter()
        r2 = list(est.predict(ruta))[0]
        seg["estructura"] += time.perf_counter() - t
        out[b["id"]] = {"ocr": _lineas(r1), "estructura": _lineas(r2),
                        "markdown": r2.markdown.get("markdown_texts", "")}
        print(b["id"], flush=True)
    out["_segundos"] = seg
    (carpeta / "paddle.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


def _glifo_de(lineas, caja, otras_cajas):
    """Primer carácter de la línea que cubre el centro de la casilla (o None) y cómo se asignó."""
    cx, cy = (caja[0] + caja[2]) / 2, (caja[1] + caja[3]) / 2
    for ln in lineas:
        x0, y0, x1, y1 = ln["caja"]
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            cubiertas = [c for c in otras_cajas
                         if x0 <= (c[0] + c[2]) / 2 <= x1 and y0 <= (c[1] + c[3]) / 2 <= y1]
            if len(cubiertas) > 1:
                return None, "ambigua"
            t = ln["t"].lstrip()
            return (t[:1] if t else None), "ok"
    return None, "sin_linea"


def clase(g):
    if g is None:
        return "sin"
    if g in GLIFOS_VACIA:
        return "vacia"
    if g in GLIFOS_MARCADA:
        return "marcada"
    return "otro"


def casillas_iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def medir(carpeta: Path, glifos: bool):
    banco = json.loads((carpeta / "banco.json").read_text(encoding="utf-8"))
    pad = json.loads((carpeta / "paddle.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(RAIZ))
    import cv2
    from legereocr import casillas
    cont = Counter()
    hist = {m: {"vacia": Counter(), "marcada": Counter()} for m in ("ocr", "estructura")}
    for b in banco:
        img = cv2.imread(str(carpeta / b["id"]), cv2.IMREAD_GRAYSCALE)
        det = casillas.detectar_casillas(img)
        cajas = [v["caja"] for v in b["verdad"]]
        for v in b["verdad"]:
            marcada = v["estado"] != "vacia"
            mejor = max(((casillas_iou(v["caja"], c.caja), c) for c in det), key=lambda x: x[0],
                        default=(0, None))
            leg = mejor[1].estado if mejor[0] >= 0.5 else "sin"
            preds = {"legere": {"marcada": "marcada", "tachada": "marcada", "vacia": "vacia"}.get(leg, "sin")}
            for motor in ("ocr", "estructura"):
                g, _ = _glifo_de(pad[b["id"]][motor], v["caja"], cajas)
                preds[motor] = clase(g)
                if clase(g) in ("vacia", "marcada"):
                    hist[motor]["marcada" if marcada else "vacia"][g] += 1
            for k in (b["dpi"], "todo"):
                for niv in (b["nivel"], "todo"):
                    cont[("n", k, niv, marcada)] += 1
                    for motor, p in preds.items():
                        cont[(motor, k, niv, marcada, p)] += 1
    print("| motor | dpi | nivel | leída | acc binaria (de las leídas) | P marcada | R marcada | F1 marcada |")
    print("|---|---|---|---|---|---|---|---|")
    for motor in ("legere", "ocr", "estructura"):
        for dpi in (150, 300, "todo"):
            for niv in (*NIVELES, "todo"):
                n_m, n_v = cont[("n", dpi, niv, True)], cont[("n", dpi, niv, False)]
                if not n_m + n_v:
                    continue

                def g(marc, p):
                    return cont[(motor, dpi, niv, marc, p)]
                leidas = sum(g(m, p) for m in (True, False) for p in ("vacia", "marcada"))
                bien = g(True, "marcada") + g(False, "vacia")
                tp, fp = g(True, "marcada"), g(False, "marcada")
                prec = tp / max(1, tp + fp)
                rec = tp / max(1, n_m)
                f1 = 2 * prec * rec / max(1e-9, prec + rec)
                print(f"| {motor} | {dpi} | {niv} | {leidas / (n_m + n_v):.3f} | {bien / max(1, leidas):.3f} | "
                      f"{prec:.3f} | {rec:.3f} | {f1:.3f} |")
    print("segundos totales Paddle:", {k: round(v, 1) for k, v in pad["_segundos"].items()})
    if glifos:
        for motor, h in hist.items():
            print(motor, "glifos con casilla vacia:", h["vacia"].most_common(12))
            print(motor, "glifos con casilla marcada:", h["marcada"].most_common(12))
        otros = Counter()
        for b in banco:
            for ln in pad[b["id"]]["ocr"]:
                otros[ln["t"][:1]] += 1
        print("primeros caracteres de TODAS las líneas OCR:", otros.most_common(30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["generar", "paddle", "medir"])
    ap.add_argument("carpeta", type=Path)
    ap.add_argument("--paginas", type=int, default=8)
    ap.add_argument("--hilos", type=int, default=8)
    ap.add_argument("--glifos", action="store_true")
    a = ap.parse_args()
    if a.modo == "generar":
        generar(a.carpeta, a.paginas)
    elif a.modo == "paddle":
        paddle(a.carpeta, a.hilos)
    else:
        medir(a.carpeta, a.glifos)


main()
