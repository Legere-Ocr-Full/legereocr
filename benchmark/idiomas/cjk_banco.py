"""Banco CJK con líneas verdaderas: texto UDHR en líneas fijas (<br>), varias páginas por idioma y tamaño.

Cada página guarda las líneas GT y las bandas y de cada línea (proyección de filas sobre la página limpia),
de modo que se puede medir el TECHO del reconocedor (recortes verdaderos) sin detector ni orden.
"""
from __future__ import annotations
import html, json, subprocess, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import medir

AQUI = Path(__file__).resolve().parent
LINEA = 34          # caracteres por línea
TAMANOS = (22, 26, 30)


def construir(trabajo: Path, idiomas=("zh", "zh-tw", "ja")) -> list[dict]:
    textos = json.loads((AQUI / "textos.json").read_text(encoding="utf-8"))
    trabajo.mkdir(parents=True, exist_ok=True)
    paginas = []
    for iso in idiomas:
        t = "".join(textos[iso]["texto"].split())
        lineas = [t[i:i + LINEA] for i in range(0, len(t), LINEA)]
        for tam in TAMANOS:
            for k, grupo in enumerate((lineas[:7], lineas[7:])):
                if not grupo:
                    continue
                nombre = f"{iso}_{tam}_{k}"
                htm = trabajo / f"{nombre}.html"
                htm.write_text(
                    f"<!doctype html><html lang='{iso}'><meta charset='utf-8'><body style=\"margin:40px;width:1100px;"
                    f"background:#fff;color:#111;font:{tam}px/1.6 {textos[iso]['fuente']}\">"
                    + "".join(f"<div style='white-space:nowrap'>{html.escape(l)}</div>" for l in grupo) + "</body></html>",
                    encoding="utf-8")
                png = trabajo / f"{nombre}.png"
                subprocess.run([medir.CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                                "--force-device-scale-factor=1", "--window-size=1200,1500",
                                f"--user-data-dir={trabajo / 'chrome'}", f"--screenshot={png}", htm.as_uri()],
                               check=True, capture_output=True, timeout=120)
                img = cv2.imdecode(np.fromfile(str(png), dtype=np.uint8), cv2.IMREAD_COLOR)
                tinta = (img < 200).any(axis=2)
                filas = tinta.any(axis=1)
                bandas, ini = [], None
                for y, v in enumerate(filas):
                    if v and ini is None: ini = y
                    if not v and ini is not None:
                        bandas.append((ini, y)); ini = None
                if ini is not None: bandas.append((ini, len(filas)))
                if len(bandas) != len(grupo):
                    print("AVISO bandas", nombre, len(bandas), len(grupo))
                y1 = min(img.shape[0], bandas[-1][1] + 40)
                img = img[:y1]
                cajas = []
                for (a, b) in bandas:
                    xs = np.where(tinta[a:b].any(axis=0))[0]
                    cajas.append([int(xs[0]), a, int(xs[-1]) + 1, b])
                cv2.imencode(".png", img)[1].tofile(str(png))
                paginas.append({"id": nombre, "iso": iso, "tam": tam, "png": str(png), "lineas": grupo, "cajas": cajas})
    (trabajo / "banco.json").write_text(json.dumps(paginas, ensure_ascii=False), encoding="utf-8")
    return paginas

if __name__ == "__main__":
    p = construir(Path(sys.argv[1]))
    print(len(p), "páginas")
