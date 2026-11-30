"""CER por idioma y modelo de reconocimiento sobre texto renderizado (Declaración Universal de Derechos Humanos).

Extractos de la Declaración Universal (UDHR, unicode-org/udhr; ver LICENSES.md) en ``textos.json``. Cada texto se renderiza con
Chrome headless (shaping y bidi correctos para árabe, devanagari, tamil, tailandés...) con fuentes
de Windows y se degrada en 3 niveles (limpia / media / fuerte). CER = distancia de Levenshtein /
largo del GT, SIN espacios ni saltos de línea (el ajuste de línea del navegador no es parte de la
lectura que se mide) y con normalización NFC.

    .venv\\Scripts\\python.exe -I -X utf8 benchmark\\idiomas\\medir.py --salida r.json [--idiomas ko,ru] [--trabajo DIR]

Requiere Chrome (ruta por defecto de Windows) y ``rapidfuzz`` (extra ``benchmark``). Con
``LEGERE_ARENA=0`` para RAM plana.
"""

from __future__ import annotations

import argparse
import html
import json
import subprocess
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
RTL = {"ar", "fa", "ur", "ps", "ug"}
NIVELES = ("limpia", "media", "fuerte")


def renderizar(texto: str, iso: str, fuente: str, destino: Path, trabajo: Path) -> np.ndarray:
    """Página BGR con el texto, renderizada por Chrome headless y recortada al contenido."""
    pagina = trabajo / f"{iso}.html"
    pagina.write_text(
        f"<!doctype html><html lang='{iso}' dir='{'rtl' if iso in RTL else 'ltr'}'><meta charset='utf-8'>"
        f"<body style=\"margin:40px;width:1100px;background:#fff;color:#111;font:30px/1.5 {fuente}\">"
        f"{html.escape(texto)}</body></html>", encoding="utf-8")
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
         "--window-size=1200,1500", f"--user-data-dir={trabajo / 'chrome'}",
         f"--screenshot={destino}", pagina.as_uri()],
        check=True, capture_output=True, timeout=120)
    img = cv2.imdecode(np.fromfile(str(destino), dtype=np.uint8), cv2.IMREAD_COLOR)
    filas = np.where((img < 200).any(axis=(1, 2)))[0]
    y1 = min(img.shape[0], int(filas[-1]) + 40)
    return img[:y1]


def degradar(img: np.ndarray, nivel: str) -> np.ndarray:
    """Degradaciones deterministas: limpia = intacta; media/fuerte = giro, desenfoque, ruido, JPEG, contraste."""
    if nivel == "limpia":
        return img
    rng = np.random.default_rng(7)
    angulo, sigma, ruido, calidad, contraste = (
        (1.2, 1.0, 10.0, 40, 0.85) if nivel == "media" else (2.5, 1.8, 22.0, 20, 0.65))
    alto, ancho = img.shape[:2]
    m = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
    r = cv2.warpAffine(img, m, (ancho, alto), borderValue=(255, 255, 255))
    r = cv2.GaussianBlur(r, (0, 0), sigma)
    r = r.astype(np.float32)
    r = 255 - (255 - r) * contraste
    r += rng.normal(0, ruido, r.shape)
    r = np.clip(r, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, calidad])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def normalizar(texto: str) -> str:
    return "".join(unicodedata.normalize("NFC", texto).split())


def cer(gt: str, hip: str) -> float:
    from rapidfuzz.distance import Levenshtein
    g, h = normalizar(gt), normalizar(hip)
    return Levenshtein.distance(g, h) / max(1, len(g))


def medir(idiomas: list[str], trabajo: Path, modelo_por: dict[str, str | None]) -> dict:
    from legereocr.api import Legere
    textos = json.loads((AQUI / "textos.json").read_text(encoding="utf-8"))
    trabajo.mkdir(parents=True, exist_ok=True)
    imagenes: dict[tuple[str, str], Path] = {}
    for iso in idiomas:
        base = renderizar(textos[iso]["texto"], iso, textos[iso]["fuente"], trabajo / f"{iso}.png", trabajo)
        for nivel in NIVELES:
            ruta = trabajo / f"{iso}_{nivel}.png"
            cv2.imencode(".png", degradar(base, nivel))[1].tofile(str(ruta))
            imagenes[(iso, nivel)] = ruta
    resultados: dict = {}
    motores: dict[str, Legere] = {}
    try:
        for iso in idiomas:
            # variantes: "<iso>" = camino por defecto de idioma=; "<iso>@<rec>" fuerza otro reconocedor
            for etiqueta, kw in _variantes(iso, modelo_por):
                clave = json.dumps(kw, sort_keys=True)
                if clave not in motores:
                    motores[clave] = Legere(**kw)
                for nivel in NIVELES:
                    doc = motores[clave].analizar(imagenes[(iso, nivel)])
                    hip = "\n".join(lin.texto for pag in doc.paginas for lin in pag.lineas)
                    resultados.setdefault(iso, {}).setdefault(etiqueta, {})[nivel] = {
                        "cer": round(cer(textos[iso]["texto"], hip), 5),
                        "muestra": hip[:60].replace("\n", " "),
                    }
                    print(f"{iso:3s} {etiqueta:22s} {nivel:7s} CER {resultados[iso][etiqueta][nivel]['cer']:.4f}",
                          flush=True)
    finally:
        for m in motores.values():
            m.cerrar()
    return resultados


def _variantes(iso: str, modelo_por: dict[str, str | None]):
    """(etiqueta, kwargs de Legere) por idioma: el camino de idioma= y, si se pide, el rec_latin 'antes'."""
    from legereocr.perfiles import rec_para_idioma
    try:
        rec = rec_para_idioma(iso)
    except ValueError:      # idioma que idioma= rechaza (p. ej. vi): solo se mide el rec_latin
        yield "rec_latin (sin idioma)", {}
        return
    yield f"idioma={iso}", {"idioma": iso}
    if iso == "es" or rec != "rec_latin":   # es: prueba de que no cambia
        yield "rec_latin (sin idioma)", {}
    extra = modelo_por.get(iso)
    if extra:
        yield f"rec={extra}", {"rec_modelo": extra}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--salida", required=True)
    ap.add_argument("--idiomas", default=None, help="códigos separados por coma (por defecto: todos)")
    ap.add_argument("--trabajo", default=str(AQUI / "_trabajo"))
    ap.add_argument("--extra", default="ru=rec_cyrillic,uk=rec_cyrillic,bg=rec_eslav",
                    help="comparativas rec forzado: iso=clave,...")
    a = ap.parse_args()
    textos = json.loads((AQUI / "textos.json").read_text(encoding="utf-8"))
    idiomas = a.idiomas.split(",") if a.idiomas else list(textos)
    extra = dict(p.split("=") for p in a.extra.split(",") if p)
    res = medir(idiomas, Path(a.trabajo), extra)
    Path(a.salida).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
