"""Datos del banco CJK con ruido: páginas del banco de líneas fijas (``cjk_banco``) degradadas con semillas distintas.

Condiciones: ``fuerte`` (la de ``medir.degradar``: giro 2.5, desenfoque 1.8, ruido 22, JPEG 20, contraste 0.65),
``fuerte0`` (igual pero SIN giro: las cajas verdaderas de la página limpia siguen valiendo, para medir el techo del
reconocedor) y ``media``. Cada página se degrada con ``SEMILLAS`` semillas.

    python benchmark/idiomas/cjkruido_datos.py DIRECTORIO_TRABAJO     # escribe banco.json con las rutas
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2, numpy as np
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import cjk_banco

SEMILLAS = (7, 11, 23)
PARAMS = {"fuerte": (2.5, 1.8, 22.0, 20, 0.65), "fuerte0": (0.0, 1.8, 22.0, 20, 0.65), "media": (1.2, 1.0, 10.0, 40, 0.85),
          "palida": (0.0, 0.8, 4.0, 70, 0.35), "palida2": (0.0, 0.8, 4.0, 70, 0.50),
          "palida3": (0.0, 0.8, 4.0, 70, 0.18), "palida4": (0.0, 1.2, 8.0, 50, 0.25)}


def degradar(img: np.ndarray, cond: str, semilla: int) -> np.ndarray:
    angulo, sigma, ruido, calidad, contraste = PARAMS[cond]
    rng = np.random.default_rng(semilla)
    alto, ancho = img.shape[:2]
    r = img
    if angulo:
        m = cv2.getRotationMatrix2D((ancho / 2, alto / 2), angulo, 1.0)
        r = cv2.warpAffine(img, m, (ancho, alto), borderValue=(255, 255, 255))
    r = cv2.GaussianBlur(r, (0, 0), sigma).astype(np.float32)
    r = 255 - (255 - r) * contraste
    r += rng.normal(0, ruido, r.shape)
    r = np.clip(r, 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode(".jpg", r, [cv2.IMWRITE_JPEG_QUALITY, calidad])[1], cv2.IMREAD_COLOR)


def main() -> None:
    trabajo = Path(sys.argv[1])
    paginas = cjk_banco.construir(trabajo / "limpias")
    out = []
    for p in paginas:
        img = cv2.imdecode(np.fromfile(p["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
        for cond in PARAMS:
            for s in SEMILLAS:
                ruta = trabajo / f"{p['id']}_{cond}_{s}.png"
                cv2.imencode(".png", degradar(img, cond, s))[1].tofile(str(ruta))
                out.append({**p, "id": f"{p['id']}_{cond}_{s}", "base": p["id"], "cond": cond, "semilla": s, "png": str(ruta)})
    (trabajo / "banco_ruido.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(out), "imágenes")

if __name__ == "__main__":
    main()
