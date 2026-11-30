"""Un PNG por (página, salida): original | Legere | Legere con verdad | mejor competidor, rotulado.

  python -I -X utf8 benchmark/banco_salidas/paneles.py --banco B --gen G --trabajo T --resultados R.json --salida DIR
         [--comp C] [--peores 10 | --todos] [--tipos a,b]

Los PNG van FUERA del repo (llevan texto de las páginas del banco; solo cifras en lo versionado). Por defecto se hacen
los paneles de los ``--peores`` casos de Legere por salida (la lista que pide el informe).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

import metricas as M  # noqa: E402

MD = M.cargar_medir()

ALTO_COLUMNA = 900
# métrica con que se ordenan los casos de cada salida (y se elige el mejor competidor): (nombre, sentido)
PRIMARIA = {"pdf_fiel": ("iou_palabras", 1), "pdf_presentable": ("ssim", 1), "pdf_transcrito": ("tinta_iou", 1),
            "word": ("tinta_iou", 1), "svg_mixto": ("tinta_iou", 1), "excel": ("celdas_f1", 1),
            "markdown": ("f1_palabras", 1), "html": ("f1_palabras", 1), "hocr": ("iou_lineas", 1), "alto": ("iou_lineas", 1), "layout": ("ed_orden", -1)}
ALTERNA = {"markdown": ("texto_ed", -1), "hocr": ("f1_palabras", 1), "alto": ("f1_palabras", 1),
           "layout": ("f1_palabras", 1), "excel": ("f1_palabras", 1)}


def valor_primario(tipo: str, mets: dict) -> tuple[float | None, str]:
    for nombre, _s in (PRIMARIA[tipo], ALTERNA.get(tipo, (None, 0))):
        if nombre and isinstance(mets.get(nombre), (int, float)):
            return float(mets[nombre]), nombre
    return None, ""


def sentido_de(tipo: str, nombre: str) -> int:
    for par in (PRIMARIA[tipo], ALTERNA.get(tipo)):
        if par and par[0] == nombre:
            return par[1]
    return 1


def peores_casos(resultados: dict, tipo: str, fila: str = "legere", n: int = 10) -> list[tuple[str, float, str]]:
    cand = []
    for pid, tipos in resultados["filas"].get(fila, {}).items():
        if tipo in tipos:
            v, nombre = valor_primario(tipo, tipos[tipo])
            if v is not None:
                cand.append((pid, v, nombre))
    if not cand:
        return []
    s = sentido_de(tipo, cand[0][2])
    cand.sort(key=lambda x: x[1] * s)
    return cand[:n]


# ------------------------------------------------------------------ columnas
def _fuente(tam: int):
    from PIL import ImageFont
    for f in ("arial.ttf", "DejaVuSans.ttf", "consola.ttf"):
        try:
            return ImageFont.truetype(f, tam)
        except OSError:
            continue
    return ImageFont.load_default()


def _a_alto(img: np.ndarray, alto: int) -> np.ndarray:
    import cv2
    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * alto / h)), alto), interpolation=cv2.INTER_AREA)


def _rotulo(img: np.ndarray, texto: str, color=(30, 30, 30)) -> np.ndarray:
    from PIL import Image, ImageDraw
    barra = Image.new("RGB", (img.shape[1], 54), (235, 235, 235))
    d = ImageDraw.Draw(barra)
    d.text((6, 4), texto[:70], fill=color, font=_fuente(18))
    arr = np.asarray(barra)[:, :, ::-1]
    return np.vstack([arr, img])


def _cajas_sobre(img: np.ndarray, leido: dict, sx: float, sy: float) -> np.ndarray:
    import cv2
    out = img.copy()
    for ln in leido["lineas"]:
        c = [int(ln["c"][0] * sx), int(ln["c"][1] * sy), int(ln["c"][2] * sx), int(ln["c"][3] * sy)]
        cv2.rectangle(out, (c[0], c[1]), (c[2], c[3]), (0, 120, 255), 2)
    for p in leido["palabras"]:
        c = [int(p["c"][0] * sx), int(p["c"][1] * sy), int(p["c"][2] * sx), int(p["c"][3] * sy)]
        cv2.rectangle(out, (c[0], c[1]), (c[2], c[3]), (0, 160, 0), 1)
    return out


def _texto_a_imagen(texto: str, ancho: int, alto: int) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (ancho, alto), (255, 255, 255))
    d = ImageDraw.Draw(im)
    f = _fuente(13)
    y = 4
    for ln in texto.splitlines():
        d.text((4, y), ln[:200], fill=(0, 0, 0), font=f)
        y += 15
        if y > alto - 15:
            break
    return np.asarray(im)[:, :, ::-1].copy()


def _motivo_vacio(fila: str, vraw: dict, tipo: str, mets: dict) -> str:
    """Por qué una columna no tiene imagen: nunca se deja en blanco sin decirlo."""
    if fila == "legere_verdad" and not (vraw.get("verdad_cajas") or vraw.get("variante") == "deg"):
        if vraw["banco"] == "omni":
            return "sin fila con verdad: OmniDocBench solo trae cajas de bloque, no de palabra ni de linea"
        return "sin fila con verdad: la pagina no trae cajas de palabra"
    if "error" in mets:
        return "error al medir: " + str(mets["error"])[:80]
    if tipo == "excel" and mets.get("n_a"):
        return "n/a: " + str(mets["n_a"])
    return "sin render de esta salida"


def _vacia(img: np.ndarray, motivo: str) -> np.ndarray:
    import textwrap
    base = np.full_like(img, 245)
    return _pegar(base, textwrap.wrap(motivo, max(20, base.shape[1] // 9)))


def _pegar(base: np.ndarray, lineas: list[str]) -> np.ndarray:
    from PIL import Image, ImageDraw
    im = Image.fromarray(base[:, :, ::-1])
    d = ImageDraw.Draw(im)
    f = _fuente(20)
    y = base.shape[0] // 3
    for ln in lineas:
        d.text((12, y), ln, fill=(90, 90, 90), font=f)
        y += 26
    return np.asarray(im)[:, :, ::-1].copy()


def columna(tipo: str, raiz: Path, trabajo: Path, fila: str, pid: str, img: np.ndarray, ww: float, hw: float) -> np.ndarray | None:
    carpeta = raiz / pid
    archivo = MD.buscar_archivo(carpeta, tipo)
    if not archivo.is_file():
        return None
    if tipo in ("hocr", "alto"):
        txt = archivo.read_text("utf-8", errors="replace")
        try:
            leido = M.leer_hocr(txt) if tipo == "hocr" else M.leer_alto(txt)
        except Exception:  # noqa: BLE001
            return None
        return _cajas_sobre(img, leido, ww / leido["dims"][0], hw / leido["dims"][1])
    if tipo == "layout":
        return _texto_a_imagen(archivo.read_text("utf-8", errors="replace"), int(ww), int(hw))
    png = trabajo / "render" / fila / pid / "png" / f"{tipo}.png"
    if png.is_file():
        return MD.leer_imagen(png)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--banco", type=Path, required=True)
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--comp", type=Path)
    ap.add_argument("--trabajo", type=Path, required=True)
    ap.add_argument("--resultados", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--peores", type=int, default=10)
    ap.add_argument("--todos", action="store_true")
    ap.add_argument("--tipos", default=",".join(MD.TIPOS))
    a = ap.parse_args()
    resultados = json.loads(a.resultados.read_text("utf-8"))
    filas = MD.descubrir_filas(a.gen, a.comp)
    comps = [f for f in filas if f not in ("legere", "legere_verdad")]
    a.salida.mkdir(parents=True, exist_ok=True)
    indice = {}
    for tipo in [t for t in a.tipos.split(",") if t in MD.TIPOS]:
        if a.todos:
            pids = [(p, v, n) for p, v, n in peores_casos(resultados, tipo, "legere", 10 ** 6)]
        else:
            pids = peores_casos(resultados, tipo, "legere", a.peores)
        indice[tipo] = []
        for pid, valor, nombre in pids:
            vraw = json.loads((a.banco / "verdad" / f"{pid}.json").read_text("utf-8"))
            _v, img, ww, hw = MD.preparar_verdad(vraw)
            cols = [("original", img)]
            for fila, rot in (("legere", "Legere"), ("legere_verdad", "Legere con verdad")):
                if fila in filas:
                    c = columna(tipo, filas[fila], a.trabajo, fila, pid, img, ww, hw)
                    m = resultados["filas"].get(fila, {}).get(pid, {}).get(tipo, {})
                    v, n = valor_primario(tipo, m)
                    if c is None:
                        c = _vacia(img, _motivo_vacio(fila, vraw, tipo, m))
                    cols.append((f"{rot}  {n}={v:.3f}" if v is not None else rot, c))
            mejor = None
            for fila in comps:
                m = resultados["filas"].get(fila, {}).get(pid, {}).get(tipo, {})
                v, n = valor_primario(tipo, m)
                if v is None:
                    continue
                if mejor is None or v * sentido_de(tipo, n) > mejor[1] * sentido_de(tipo, n):
                    mejor = (fila, v, n)
            if mejor:
                c = columna(tipo, filas[mejor[0]], a.trabajo, mejor[0], pid, img, ww, hw)
                cols.append((f"{mejor[0]}  {mejor[2]}={mejor[1]:.3f}", c if c is not None else _vacia(img, "sin render de esta salida")))
            piezas = [_rotulo(_a_alto(c, ALTO_COLUMNA), t) for t, c in cols]
            panel = np.hstack(piezas)
            destino = a.salida / f"{pid}__{tipo}.png"
            MD.guardar_png(destino, panel)
            indice[tipo].append({"pagina": pid, "metrica": nombre, "valor": round(valor, 4), "panel": destino.name})
    (a.salida / "indice_paneles.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1), "utf-8")
    print("paneles:", {t: len(v) for t, v in indice.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
