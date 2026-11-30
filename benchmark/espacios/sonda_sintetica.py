"""Sonda sintética de LEGERE_ESPACIOS: construye líneas que deberían provocar inserciones MALAS (números con
interletra ancha, tipografía monoespaciada, títulos espaciados, versalitas, letra condensada/itálica, texto
vertical o rotado, RTL, mezcla con CJK) y cuenta inserciones buenas y malas contra el texto dibujado.

  python -X utf8 sonda_sintetica.py SALIDA.json [--umbral 1.5] [--perfil equilibrado] [--modelos DIR] [--guardar DIR]

Todo el texto es sintético (número de contrato 202600000926). Fuentes del sistema (carpeta Fonts de Windows).
Clasificación por línea (se compara sin espacios con lo dibujado; si la lectura no coincide, la línea no entra en
buenas/malas): buena = el espacio insertado existe en lo dibujado; mala = no existe.
"""
import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from PIL import Image, ImageDraw, ImageFont

FUENTES = os.environ.get("WINDIR", "C:/Windows") + "/Fonts/"
NUMEROS = ["1 000", "12 345 678", "1.234.567,89", "202600000926", "$ 3.280.000.000", "0123456789 0123456789",
           "100.000 200.000 300.000", "2026-10-23 15:30:45", "NIT 900.123.456-7", "TOTAL 25.000 IVA 4.750"]
PROSA = ["El contratista se obliga a entregar los bienes en la fecha pactada",
         "Valor total del contrato cuatro millones de pesos moneda corriente",
         "Se expide el presente certificado a solicitud del interesado",
         "Municipio de Ejemplo departamento de Santander Colombia"]
TITULOS = ["CONTRATO DE PRESTACION DE SERVICIOS", "C O N T R A T O", "OBJETO DEL CONTRATO", "Certificado de Disponibilidad"]
CJK = ["\u5408\u540c\u670d\u52a1\u534f\u8bae\u4e66", "\u7b2c\u4e00\u6761\u5408\u540c\u6807\u7684", "\u65e5\u672c\u8a9e\u306e\u6587\u66f8\u3067\u3059"]
MEZCLA = ["\u5408\u540c Contrato 2026 \u670d\u52a1", "Contrato \u5408\u540c No. 202600000926"]
RTL = ["\u05e9\u05d9\u05e8\u05d5\u05ea \u05d7\u05d5\u05d6\u05d4", "\u0627\u0644\u0639\u0642\u062f \u0631\u0642\u0645 202600000926 \u0644\u0644\u062e\u062f\u0645\u0627\u062a",
       "\u05e9\u05d9\u05e8\u05d5\u05ea \u05d7\u05d5\u05d6\u05d4 2026"]


def dibujar(texto, fuente, tam=34, track=0, ancho_x=1.0, rotar=0, vertical=False, versalitas=False, hueco=0):
    f = ImageFont.truetype(FUENTES + fuente, tam)
    if hueco:  # control positivo: dos campos de una sola caja separados por un vacío de ``hueco`` px (sin carácter espacio)
        a, b = texto.split("|")
        wa, wb = f.getlength(a), f.getlength(b)
        img = Image.new("L", (int(wa + hueco + wb) + 60, tam * 2), 255)
        d = ImageDraw.Draw(img)
        d.text((30, tam // 2), a, font=f, fill=0)
        d.text((30 + wa + hueco, tam // 2), b, font=f, fill=0)
        return img
    if vertical:
        img = Image.new("L", (tam + 40, int(len(texto) * tam * 1.15) + 40), 255)
        d = ImageDraw.Draw(img)
        y = 20
        for ch in texto:
            d.text((20, y), ch, font=f, fill=0)
            y += int(tam * 1.15)
        return img
    fs = ImageFont.truetype(FUENTES + fuente, int(tam * 0.78)) if versalitas else f
    piezas, x = [], 0.0
    for i, ch in enumerate(texto):
        fx = fs if (versalitas and i > 0 and texto[i - 1] != " ") else f
        piezas.append((x, ch, fx))
        x += fx.getlength(ch) + track
    img = Image.new("L", (int(x) + 60, tam * 2), 255)
    d = ImageDraw.Draw(img)
    for x0, ch, fx in piezas:
        d.text((30 + x0, tam // 2), ch, font=fx, fill=0)
    if ancho_x != 1.0:
        img = img.resize((max(int(img.width * ancho_x), 10), img.height), Image.LANCZOS)
    if rotar:
        img = img.rotate(rotar, expand=True, fillcolor=255)
    return img


def casos():
    out = []
    for fuente, fam in (("cour.ttf", "courier"), ("consola.ttf", "consolas"), ("arial.ttf", "arial"), ("times.ttf", "times")):
        for track in (0, 6, 12, 20):
            for t in NUMEROS:
                out.append(dict(grupo=f"numeros_{fam}_t{track}", texto=t, dib=dict(fuente=fuente, track=track)))
    for track in (0, 8, 16, 28):
        for t in TITULOS:
            out.append(dict(grupo=f"titulo_arial_t{track}", texto=t, dib=dict(fuente="arialbd.ttf", track=track)))
            out.append(dict(grupo=f"titulo_courier_t{track}", texto=t, dib=dict(fuente="courbd.ttf", track=track)))
    for t in TITULOS[:3] + PROSA[:2]:
        out.append(dict(grupo="versalitas", texto=t.upper() if t.isupper() else t.title(),
                        dib=dict(fuente="timesbd.ttf", versalitas=True)))
    for fuente, fam in (("ariali.ttf", "italica"), ("timesi.ttf", "italica_serif"), ("arial.ttf", "condensada")):
        for t in NUMEROS[:6] + PROSA:
            out.append(dict(grupo=fam, texto=t, dib=dict(fuente=fuente, ancho_x=0.6 if fam == "condensada" else 1.0)))
    for fuente in ("cour.ttf", "lucon.ttf"):
        for t in PROSA + NUMEROS[:5]:
            out.append(dict(grupo="maquina_" + fuente[:3], texto=t, dib=dict(fuente=fuente, track=2)))
    for t in PROSA:
        out.append(dict(grupo="prosa_normal", texto=t, dib=dict(fuente="arial.ttf")))
        out.append(dict(grupo="prosa_serif", texto=t, dib=dict(fuente="times.ttf")))
        for ang in (90, 180, 270):
            out.append(dict(grupo=f"rotada{ang}", texto=t, dib=dict(fuente="arial.ttf", rotar=ang)))
    for t in CJK:
        out.append(dict(grupo="cjk_vertical", texto=t, dib=dict(fuente="msyh.ttc", vertical=True)))
        out.append(dict(grupo="cjk_horizontal", texto=t, dib=dict(fuente="msyh.ttc", track=6)))
    for t in MEZCLA:
        out.append(dict(grupo="cjk_mezcla", texto=t, dib=dict(fuente="msyh.ttc", track=4)))
    for hueco in (30, 60, 100, 160):
        for t in ("TOTAL|25.000", "Valor|4.750.000", "Fecha|2026-10-23", "1|000", "NIT|900.123.456-7"):
            out.append(dict(grupo=f"control_hueco{hueco}", texto=t, dib=dict(fuente="arial.ttf", hueco=hueco)))
    for track in (10, 20):
        for t in PROSA[:3]:
            out.append(dict(grupo=f"prosa_espaciada_t{track}", texto=t, dib=dict(fuente="arial.ttf", track=track)))
    for t in ("Illinois illicit lillil WWW iii mmm", "1111 0000 l1l1 IIII", "Total.........25.000", "........ 25.000 ........",
              "(1) (2) (3) [a] [b] {c}", "f f i l i t t r r", "iiii WWWW iiii MMMM", "ii.ii.ii ll.ll.ll",
              "Rp 25.000 x1 Rp25.000", "- - - - 1.000 - - - -"):
        out.append(dict(grupo="estres_estrecho", texto=t, dib=dict(fuente="arial.ttf")))
        out.append(dict(grupo="estres_estrecho_serif", texto=t, dib=dict(fuente="times.ttf", track=1)))
    for t in RTL:
        out.append(dict(grupo="rtl", texto=t, dib=dict(fuente="arial.ttf", track=4)))
    return out


def fronteras(s):
    k, out = 0, set()
    for ch in s:
        if ch == " ":
            out.add(k)
        else:
            k += 1
    return out


def clasificar(off, on, dibujado):
    if off == on:
        return "igual"
    if off.replace(" ", "") != on.replace(" ", ""):
        return "ocr_distinto"
    nuevas = fronteras(on) - fronteras(off)
    if dibujado.replace(" ", "") != off.replace(" ", ""):
        return {"insertadas_sin_verdad": len(nuevas)}
    reales = fronteras(dibujado)
    return {"buenas": len(nuevas & reales), "malas": len(nuevas - reales)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--umbral", default="1.5")
    ap.add_argument("--perfil", default="equilibrado")
    ap.add_argument("--modelos", type=Path, default=None)
    ap.add_argument("--guardar", type=Path, default=None)
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere
    import legereocr
    print("paquete:", Path(legereocr.__file__).parent, flush=True)
    kw = {"perfil": a.perfil}
    modelos = a.modelos or os.environ.get("LEGERE_MODELOS")
    if modelos:
        kw["modelos_dir"] = str(modelos)
    lg = Legere(**kw)
    res = []
    carpeta = a.guardar or Path(tempfile.mkdtemp(prefix="sonda_esp_"))
    carpeta.mkdir(parents=True, exist_ok=True)
    for i, c in enumerate(casos()):
        img = dibujar(c["texto"], **c["dib"])
        ruta = carpeta / f"{i:03d}_{c['grupo']}.png"
        img.save(ruta)
        lect = {}
        for brazo, val in (("off", "0"), ("on", a.umbral)):
            os.environ["LEGERE_ESPACIOS"] = val
            pag = lg.analizar(ruta).paginas[0]
            lect[brazo] = " ".join(ln.texto for ln in pag.lineas if ln.texto)
        res.append(dict(grupo=c["grupo"], dibujado=c["texto"], off=lect["off"], on=lect["on"],
                        clase=clasificar(lect["off"], lect["on"], c["texto"])))
    a.salida.write_text(json.dumps(res, ensure_ascii=False, indent=0), encoding="utf-8")
    agg = defaultdict(lambda: defaultdict(int))
    for r in res:
        g, c = r["grupo"], r["clase"]
        agg[g]["n"] += 1
        if isinstance(c, str):
            agg[g][c] += 1
        else:
            for k, v in c.items():
                agg[g][k] += v
    for g, d in agg.items():
        print(g, dict(d))
    return 0


if __name__ == "__main__":
    sys.exit(main())
