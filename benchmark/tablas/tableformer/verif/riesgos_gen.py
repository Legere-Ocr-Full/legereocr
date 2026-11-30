"""Genera casos de riesgo sinteticos para TableFormer (todo sintetico, semilla fija)."""
import json, math, os, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

SAL = Path(sys.argv[1]); SAL.mkdir(parents=True, exist_ok=True)
AN = 1654
FUENTES = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
F = ImageFont.truetype(str(FUENTES / "arial.ttf"), 28)
FB = ImageFont.truetype(str(FUENTES / "arialbd.ttf"), 28)
LEX = "alfa bravo carta delta eco faro golfo hotel india julio kilo lima metro norte oscar papa quebec rio sierra tango union victor".split()
rnd = random.Random(7)

def val(c):
    if c == 0: return f"{rnd.randint(1, 999):03d}"
    if c % 2: return rnd.choice(LEX).upper() + " " + rnd.choice(LEX)
    return f"{rnd.randint(10, 99999):,}".replace(",", ".")

def html_de(filas):
    # filas: lista de listas de (texto, rowspan, colspan)
    h = ["<table><tbody>"]
    for f in filas:
        h.append("<tr>")
        for t, rs, cs in f:
            a = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
            h.append(f"<td{a}>{t}</td>")
        h.append("</tr>")
    h.append("</tbody></table>")
    return "".join(h)

def dibujar(filas, ncols, x0=120, alto_f=46, ancho_col=None, bordes=True, alto_pag=None, titulo=None):
    ancho_col = ancho_col or [(AN - 2 * x0) // ncols] * ncols
    y0 = 140 if titulo else 80
    n = len(filas)
    alto = alto_pag or (y0 + n * alto_f + 120)
    im = Image.new("RGB", (AN, alto), "white"); d = ImageDraw.Draw(im)
    if titulo: d.text((x0, 60), titulo, font=FB, fill="black")
    xs = [x0]
    for w in ancho_col: xs.append(xs[-1] + w)
    ocup = [[False] * ncols for _ in range(n)]
    for r, f in enumerate(filas):
        c = 0
        for t, rs, cs in f:
            while c < ncols and ocup[r][c]: c += 1
            if c >= ncols: break
            for rr in range(r, min(n, r + rs)):
                for cc in range(c, min(ncols, c + cs)): ocup[rr][cc] = True
            xa, xb = xs[c], xs[min(ncols, c + cs)]
            ya, yb = y0 + r * alto_f, y0 + (r + rs) * alto_f
            if bordes: d.rectangle([xa, ya, xb, yb], outline="black", width=2)
            d.text((xa + 10, ya + (yb - ya) // 2 - 16), t, font=FB if r == 0 else F, fill="black")
            c += cs
    return im

def plano(n_filas, ncols, titulo="Listado"):
    filas = [[(h, 1, 1) for h in ["CODIGO", "CONCEPTO", "VALOR", "ESTADO", "TOTAL", "REF"][:ncols]]]
    for _ in range(n_filas):
        filas.append([(val(c), 1, 1) for c in range(ncols)])
    return filas

casos = []
def guardar(nombre, im, html=None, **meta):
    p = SAL / (nombre + ".png"); im.save(p)
    casos.append({"id": nombre, "html": html, "meta": meta})

# A. enormes
for n in (60, 200, 400):
    filas = plano(n, 4)
    for bordes in (True, False):
        im = dibujar(filas, 4, bordes=bordes, titulo="Relacion de items")
        guardar(f"enorme_{n}_{'borde' if bordes else 'sin'}", im, html_de(filas), grupo="enorme", n_filas=n + 1)

# B. celdas combinadas
def combinada(k):
    f = [[("GRUPO", 1, 1), ("PERIODO 2025", 1, 2), ("PERIODO 2026", 1, 2)],
         [("", 1, 1), ("Q1", 1, 1), ("Q2", 1, 1), ("Q1", 1, 1), ("Q2", 1, 1)]]
    # la primera columna combina verticalmente
    f[0][0] = ("GRUPO", 2, 1); f[1] = [("Q1", 1, 1), ("Q2", 1, 1), ("Q1", 1, 1), ("Q2", 1, 1)]
    for g in range(k):
        f.append([(f"Rubro {g+1}", 2, 1), (val(2), 1, 1), (val(2), 1, 1), (val(2), 1, 1), (val(2), 1, 1)])
        f.append([(val(2), 1, 1), (val(2), 1, 1), (val(2), 1, 1), (val(2), 1, 1)])
    f.append([("TOTAL GENERAL", 1, 3), (val(2), 1, 1), (val(2), 1, 1)])
    return f
for k in (2, 5, 9):
    for bordes in (True, False):
        filas = combinada(k)
        guardar(f"combinada_{k}_{'borde' if bordes else 'sin'}", dibujar(filas, 5, bordes=bordes, titulo="Resumen por periodo"),
                html_de(filas), grupo="combinada")

# C. giradas: tabla mediana con borde / sin borde, rotada
base = plano(10, 5)
for bordes in (True, False):
    im0 = dibujar(base, 5, bordes=bordes, titulo="Tabla girada")
    for ang in (90, 180, 270):
        guardar(f"girada_{ang}_{'borde' if bordes else 'sin'}", im0.rotate(-ang, expand=True, fillcolor="white"), html_de(base), grupo="girada", angulo=ang)
    for ang in (-12, -5, 5, 12):
        guardar(f"inclinada_{ang}_{'borde' if bordes else 'sin'}", im0.rotate(ang, expand=False, fillcolor="white", resample=Image.BICUBIC), html_de(base), grupo="inclinada", angulo=ang)

# D. paginas sin tabla
def pagina_texto(nombre, lineas, col2=False):
    im = Image.new("RGB", (AN, 2339), "white"); d = ImageDraw.Draw(im)
    y = 120
    for i, l in enumerate(lineas):
        x = 120 if not col2 else (120 if i % 2 == 0 else 860)
        d.text((x, y), l, font=F, fill="black")
        if not col2 or i % 2: y += 44
    guardar(nombre, im, None, grupo="sin_tabla")
parr = [" ".join(rnd.choice(LEX) for _ in range(9)) + "." for _ in range(40)]
pagina_texto("sin_prosa", parr)
pagina_texto("sin_dos_columnas", parr, col2=True)
pagina_texto("sin_lista", ["- " + " ".join(rnd.choice(LEX) for _ in range(5)) for _ in range(40)])
pagina_texto("sin_formulario", [f"{rnd.choice(LEX).upper()}:  ____________________" for _ in range(30)])
pagina_texto("sin_indice", [f"{rnd.choice(LEX).title()} ........................ {rnd.randint(1, 300)}" for _ in range(35)])
pagina_texto("sin_firmas", ["Firma: ______________   Fecha: ___________", "Nombre: ______________   Cargo: ___________"] * 12)

(SAL / "casos.json").write_text(json.dumps(casos, ensure_ascii=False, indent=1), encoding="utf-8")
print(len(casos), "casos")
