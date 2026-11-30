"""Word con fondo oscuro (LEGERE_FONDO_OSCURO): falsos rellenos y texto ilegible, con tablas sinteticas de verdad conocida.

  python -I benchmark/invertido/verif_word.py generar DIR                 tablas sinteticas (cabecera con fondo/letra conocidos)
  python -I benchmark/invertido/verif_word.py correr LISTA.json DIR_DOCX  Word por pagina, sin y con fondo oscuro (intercalado)
  python -I benchmark/invertido/verif_word.py contar DIR_DOCX [--verdad LISTA.json]
  python -I benchmark/invertido/verif_word.py render DIR_DOCX DIR_PNG     LibreOffice (WSL) -> PDF -> PNG (pdfium)

``contar`` lee el docx: celdas con relleno oscuro (luminancia < 150), celdas con letra clara, y celdas con contraste
letra/relleno < 3 (WCAG, ilegible). Con verdad: falsos oscuros = celda cuya verdad es letra NEGRA y sale con relleno oscuro o
letra clara. Variables: LEGERE_MODELOS, LEGERE_WSL (ruta de wsl.exe).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

PAL = ("alpha beta gamma delta sigma omega kappa lambda theta zeta total amount price units region rate score "
       "margin volume weight status class group index level cost value").split()
# (nombre, fondo, letra, clase de verdad)
COMBOS = [("osc_negro", (25, 25, 25), (255, 255, 255), "oscuro_letra_clara"),
          ("osc_azul", (0, 40, 100), (255, 255, 255), "oscuro_letra_clara"),
          ("osc_rojo", (120, 20, 20), (255, 255, 255), "oscuro_letra_clara"),
          ("osc_gris", (60, 60, 60), (240, 240, 240), "oscuro_letra_clara"),
          ("osc_verde", (0, 90, 60), (255, 255, 255), "oscuro_letra_clara"),
          ("medio_blanca", (135, 135, 135), (255, 255, 255), "medio_letra_clara"),
          ("medio_gris_neg", (125, 125, 125), (0, 0, 0), "letra_negra"),
          ("medio_gris2_neg", (145, 145, 145), (0, 0, 0), "letra_negra"),
          ("medio_azul_neg", (100, 130, 190), (0, 0, 0), "letra_negra"),
          ("medio_naranja_neg", (190, 100, 60), (0, 0, 0), "letra_negra"),
          ("claro_gris", (200, 200, 200), (0, 0, 0), "letra_negra"),
          ("claro_amarillo", (255, 230, 120), (0, 0, 0), "letra_negra"),
          ("claro_celeste", (220, 230, 245), (0, 0, 0), "letra_negra"),
          ("sin_relleno", (255, 255, 255), (0, 0, 0), "letra_negra")]


def generar(a) -> int:
    from PIL import Image, ImageDraw, ImageFont
    fuente_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    a.dir.mkdir(parents=True, exist_ok=True)
    lista = []
    rng = random.Random(11)
    k = 0
    for rep in range(a.rep):
        for nombre, bg, fg, clase in COMBOS:
            dpi = rng.choice((150, 200, 300))
            W, H = int(8.27 * dpi), int(5.5 * dpi)
            im = Image.new("RGB", (W, H), (255, 255, 255))
            d = ImageDraw.Draw(im)
            px = round(rng.uniform(10, 13) * dpi / 72)
            f = ImageFont.truetype(str(fuente_dir / ("arialbd.ttf" if rng.random() < 0.5 else "arial.ttf")), px)
            f0 = ImageFont.truetype(str(fuente_dir / "arial.ttf"), px)
            x0, y0, cw, ch, nc, nf = int(0.7 * dpi), int(0.6 * dpi), int(1.6 * dpi), int(px * 2.4), 4, 5
            truth = []
            for r in range(nf):
                for c in range(nc):
                    xa, ya = x0 + c * cw, y0 + r * ch
                    fondo = bg if r == a.fila else ((245, 245, 245) if r % 2 == 0 and rep % 2 else (255, 255, 255))
                    d.rectangle([xa, ya, xa + cw, ya + ch], fill=fondo, outline=(0, 0, 0), width=max(1, dpi // 150))
                    t = f"{rng.choice(PAL)}{r}{c}x{k}"
                    d.text((xa + px // 2, ya + (ch - px) // 2 - 1), t, font=f if r == a.fila else f0, fill=fg if r == a.fila else (0, 0, 0))
                    if r == a.fila:
                        truth.append({"texto": t, "fondo": bg, "letra": fg, "clase": clase})
            ruta = a.dir / f"tabla_{k:03d}_{nombre}.png"
            im.save(ruta)
            lista.append({"clave": ruta.stem, "ruta": str(ruta), "combo": nombre, "clase": clase, "celdas": truth})
            k += 1
    (a.dir / "lista.json").write_text(json.dumps(lista), encoding="utf-8")
    print(len(lista), "paginas")
    return 0


def correr(a) -> int:
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR", "LEGERE_WSL")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    if a.paquete:
        sys.path.insert(0, str(Path(a.paquete).resolve()))
    from legereocr import Legere
    lista = json.loads(Path(a.lista).read_text(encoding="utf-8"))
    a.dir.mkdir(parents=True, exist_ok=True)
    kw = {"modelos_dir": os.environ["LEGERE_MODELOS"]} if os.environ.get("LEGERE_MODELOS") else {}
    lg = Legere(**kw)
    for i, it in enumerate(lista):
        for v in (("antes", "despues") if i % 2 == 0 else ("despues", "antes")):
            if v == "antes":
                os.environ["LEGERE_FONDO_OSCURO"] = "0"
            else:
                os.environ.pop("LEGERE_FONDO_OSCURO", None)
            try:
                lg.word(it["ruta"], a.dir / f"{it['clave']}__{v}.docx")
            except Exception as exc:  # noqa: BLE001
                print("error", it["clave"], v, type(exc).__name__, str(exc)[:80], flush=True)
        os.environ.pop("LEGERE_FONDO_OSCURO", None)
    print("fin", flush=True)
    return 0


def _lum(rgb):
    def c(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * c(rgb[0]) + 0.7152 * c(rgb[1]) + 0.0722 * c(rgb[2])


def _contraste(a, b):
    la, lb = sorted((_lum(a), _lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def _hex(h):
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def celdas_docx(ruta):
    import docx
    from docx.oxml.ns import qn
    d = docx.Document(str(ruta))
    out = []
    for t in d.tables:
        for fila in t.rows:
            for c in fila.cells:
                shd = c._tc.find(qn("w:tcPr"))
                fill = None
                if shd is not None and shd.find(qn("w:shd")) is not None:
                    v = shd.find(qn("w:shd")).get(qn("w:fill"))
                    fill = _hex(v) if v and v != "auto" else None
                color = None
                for p in c.paragraphs:
                    for r in p.runs:
                        if r.font.color is not None and r.font.color.rgb is not None:
                            color = tuple(r.font.color.rgb)
                out.append({"texto": c.text.strip(), "fill": fill, "color": color})
    return out


def contar(a) -> int:
    verdad = {}
    if a.verdad:
        for it in json.loads(Path(a.verdad).read_text(encoding="utf-8")):
            for c in it["celdas"]:
                verdad[c["texto"].lower()] = c
    res = {}
    for v in ("antes", "despues"):
        r = {"celdas": 0, "relleno_oscuro": 0, "letra_clara": 0, "ilegible": 0, "falso_oscuro": 0, "oscuros_bien": 0,
             "oscuros_perdidos": 0, "emparejadas": 0, "falso_letra_clara": 0, "relleno_claro_a_oscuro": 0}
        for f in sorted(Path(a.dir).glob(f"*__{v}.docx")):
            for c in celdas_docx(f):
                r["celdas"] += 1
                oscuro = c["fill"] is not None and _lum(c["fill"]) < 0.3 and (0.299 * c["fill"][0] + 0.587 * c["fill"][1] + 0.114 * c["fill"][2]) < 150
                clara = c["color"] is not None and sum(c["color"]) / 3 > 170
                r["relleno_oscuro"] += oscuro
                r["letra_clara"] += clara
                fondo = c["fill"] or (255, 255, 255)
                if c["texto"] and _contraste(fondo, c["color"] or (0, 0, 0)) < 3:
                    r["ilegible"] += 1
                t = verdad.get(c["texto"].lower())
                if t:
                    r["emparejadas"] += 1
                    if t["clase"] == "letra_negra":
                        r["falso_oscuro"] += oscuro
                        r["falso_letra_clara"] += clara
                    else:
                        r["oscuros_bien"] += oscuro and clara
                        r["oscuros_perdidos"] += not (oscuro and clara)
        res[v] = r
    print(json.dumps(res, indent=1))
    return 0


def render(a) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "banco_salidas"))
    import render as rd
    import pypdfium2 as pdfium
    a.png.mkdir(parents=True, exist_ok=True)
    items = [(f.stem, f) for f in sorted(Path(a.dir).glob("*.docx"))]
    pdfs = rd.a_pdf_libreoffice_lote(items, a.png)
    n = 0
    for clave, pdf in pdfs.items():
        if pdf and Path(pdf).exists():
            pdfium.PdfDocument(str(pdf))[0].render(scale=1.3).to_pil().convert("RGB").save(a.png / f"{clave}.png")
            n += 1
    print(n, "paginas renderizadas")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generar"); g.add_argument("dir", type=Path); g.add_argument("--rep", type=int, default=2); g.add_argument("--fila", type=int, default=0, help="fila con el fondo/letra de prueba (0 = cabecera)")
    c = sub.add_parser("correr"); c.add_argument("lista"); c.add_argument("dir", type=Path); c.add_argument("--paquete", default="")
    n = sub.add_parser("contar"); n.add_argument("dir"); n.add_argument("--verdad", default="")
    r = sub.add_parser("render"); r.add_argument("dir"); r.add_argument("png", type=Path)
    a = ap.parse_args()
    return {"generar": generar, "correr": correr, "contar": contar, "render": render}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
