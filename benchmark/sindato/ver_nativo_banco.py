"""Verificación independiente de la capa nativa: banco de PDF en ESPAÑOL de otros generadores.

    python -I -X utf8 benchmark/sindato/ver_nativo_banco.py SALIDA [--semillas N]

Generadores: reportlab, fpdf2 y PDF escritos a mano con pikepdf (un Tj por renglón, por palabra o con TJ).
Diseño propio (semillas 40000+): 1, 2 y 3 columnas de anchos distintos, columnas con calle y sin ella, prosa junto a
tabla o formulario, guiones de fin de renglón (palabras partidas), guiones reales (ex-ministro), guion al final de
columna y de página, y hojas con /Rotate 90/180/270 (de lado y de pie por matriz). Escribe ``verdad.json``:
``{pdf: [texto de cada página en orden de lectura]}``. Texto sintético; contrato SIEMPRE 202600000926.
"""
from __future__ import annotations

import os
import argparse
import json
import random
import sys
from pathlib import Path

LIBS = Path(os.environ.get("LEGERE_VER_NATIVO_LIBS", "ver_nativo/libs"))
if LIBS.exists():
    sys.path.insert(0, str(LIBS))

from reportlab.pdfbase.pdfmetrics import stringWidth  # noqa: E402

FUENTE, TAM, INTERLINEA = "Helvetica", 10.0, 12.5
ANCHO, ALTO = 595.0, 842.0

LEXICO = ("el la los las de del y en por para con sin sobre entre contrato número 202600000926 municipio señor señora "
          "niño año ñandú pequeño diseño compañía enseñanza administración contratación responsabilidad ingeniería "
          "construcción especificaciones extraordinariamente información modificación evaluación características "
          "obligaciones técnicas jurídicas económicas financieras ejecución supervisión interventoría garantía póliza "
          "cumplimiento anticipo plazo término vigencia cláusula parágrafo artículo según además también cuando donde "
          "será podrá deberá estará serán quién cuál más menos está éste ésta aquí allí hasta desde durante mediante "
          "proponente oferta propuesta presupuesto oficial valor total unitario cantidad unidad descripción ítem "
          "pesos colombianos moneda legal vigente anual mensual diaria obra civil eléctrica hidráulica sanitaria "
          "ex-ministro pre-contractual socio-económico físico-químico teórico-práctico norte-sur").split()
REALES = [w for w in LEXICO if "-" in w]
LARGAS = [w for w in LEXICO if len(w) >= 9 and "-" not in w and not w.isdigit()]


def ancho(t: str) -> float:
    return stringWidth(t, FUENTE, TAM)


def palabras(rng: random.Random, n: int, reales: bool = True) -> list[str]:
    out = []
    for _ in range(n):
        w = rng.choice(LARGAS) if rng.random() < 0.35 else rng.choice(LEXICO)
        if not reales and "-" in w:
            w = "obra"
        out.append(w)
    return out


def partir_en_lineas(ws: list[str], w_col: float, rng: random.Random, guionar: bool = True,
                     romper_reales: bool = False) -> list[tuple[str, str | None]]:
    """Reparte palabras en renglones de ancho w_col. Devuelve [(texto_renglon, palabra_entera_partida | None)]."""
    lineas: list[tuple[str, str | None]] = []
    actual = ""
    pend_partida: str | None = None
    for w in ws:
        cand = (actual + " " + w).strip()
        if ancho(cand) <= w_col:
            actual = cand
            continue
        cabe = None
        if guionar and len(w) >= 8 and (("-" not in w) or romper_reales):
            if "-" in w and romper_reales:
                k = w.index("-") + 1
                head = w[:k]
                if ancho((actual + " " + head).strip()) <= w_col:
                    cabe = k
            else:
                for k in range(len(w) - 3, 2, -1):
                    if ancho((actual + " " + w[:k] + "-").strip()) <= w_col:
                        cabe = k
                        break
        if cabe and actual:
            head = w[:cabe] + ("" if (w[:cabe].endswith("-")) else "-")
            lineas.append(((actual + " " + head).strip(), w))
            actual = w[cabe:]
        else:
            if actual:
                lineas.append((actual, None))
            actual = w
    if actual:
        lineas.append((actual, None))
    return lineas


def verdad_de_lineas(lineas: list[tuple[str, str | None]], reales_partidas: bool = True) -> str:
    """Texto verdad de un bloque de prosa: las palabras partidas vuelven enteras."""
    out: list[str] = []
    pend: str | None = None
    for texto, entera in lineas:
        ws = texto.split()
        if pend is not None:
            ws[0] = ws[0]            # la cola ya viene en ws[0]; se une abajo
        if pend is not None:
            cola = ws[0]
            out[-1] = out[-1][:-1] + cola if not out[-1].endswith("-") else out[-1]
            ws = ws[1:]
            pend = None
        out.extend(ws)
        if entera is not None:
            pend = entera
    return " ".join(out)


def unir(lineas: list[tuple[str, str | None]]) -> str:
    """Verdad del bloque: concatena renglones; la palabra partida («admi-» + «nistración») se une quitando el guion
    que se añadió, pero un guion REAL partido («ex-» + «ministro») conserva su guion."""
    ws: list[str] = []
    enlazar_real = enlazar_partida = False
    for texto, entera in lineas:
        t = texto.split()
        if t and (enlazar_real or enlazar_partida):
            if enlazar_partida:
                ws[-1] = ws[-1][:-1] + t[0]
            else:
                ws[-1] = ws[-1] + t[0]
            t = t[1:]
            enlazar_real = enlazar_partida = False
        ws.extend(t)
        if entera is not None:
            if "-" in entera:
                enlazar_real = True
            else:
                enlazar_partida = True
    return " ".join(ws)


class Pagina:
    def __init__(self, ancho_=ANCHO, alto_=ALTO):
        self.w, self.h = ancho_, alto_
        self.ops: list[tuple[float, float, str]] = []     # (x, y desde arriba de la línea base, texto)
        self.verdad: list[str] = []

    def prosa(self, x: float, w: float, y0: float, n_lineas: int, rng: random.Random, guionar=True,
              romper_reales=False, reales=True, ws: list[str] | None = None, cola: str | None = None):
        """Prosa en una columna; devuelve las palabras sobrantes si ws excede."""
        if ws is None:
            ws = palabras(rng, n_lineas * 9, reales)
        lineas = partir_en_lineas(ws, w, rng, guionar, romper_reales)[:n_lineas]
        # si el último renglón quedó partido sin cola, se quita el guion
        if lineas and lineas[-1][1] is not None and cola is None:
            lineas[-1] = (lineas[-1][0], lineas[-1][1])
        for i, (t, _) in enumerate(lineas):
            self.ops.append((x, y0 + i * INTERLINEA, t))
        return lineas

    def tabla(self, x: float, w: float, y0: float, filas: int, cols: int, rng: random.Random):
        cw = w / cols
        verdad = []
        for r in range(filas):
            fila = []
            for c in range(cols):
                t = " ".join(palabras(rng, rng.choice([1, 1, 2, 3]), reales=False))
                if c > 0 and rng.random() < 0.3:
                    t = str(rng.randint(10, 99999))
                self.ops.append((x + c * cw, y0 + r * INTERLINEA * 1.4, t))
                fila.append(t)
            verdad.append(" ".join(fila))
        return " ".join(verdad)

    def celdas(self, x: float, ancho_total: float, y0: float, filas: int, ncols: int, rng: random.Random,
               palabras_celda=(5, 9), hueco=6.0) -> str:
        """Tabla con celdas de varias palabras que se parten en renglones dentro de la celda. Verdad por filas."""
        g = 14.0
        cw = (ancho_total - g * (ncols - 1)) / ncols
        y = y0
        verdad = []
        for _ in range(filas):
            alto = 0
            fila = []
            for c in range(ncols):
                ws = palabras(rng, rng.randint(*palabras_celda), reales=False)
                ls = partir_en_lineas(ws, cw, rng, guionar=False)
                for i, (t, _e) in enumerate(ls):
                    self.ops.append((x + c * (cw + g), y + i * INTERLINEA, t))
                alto = max(alto, len(ls))
                fila.append(unir(ls))
            verdad.append(" ".join(fila))
            y += alto * INTERLINEA + hueco
        return " ".join(verdad)

    def formulario(self, x: float, w: float, y0: float, filas: int, rng: random.Random):
        verdad = []
        for r in range(filas):
            et = " ".join(palabras(rng, rng.choice([1, 2]), reales=False)) + ":"
            val = " ".join(palabras(rng, rng.choice([1, 2, 3]), reales=False))
            self.ops.append((x, y0 + r * INTERLINEA * 1.6, et))
            self.ops.append((x + w * 0.45, y0 + r * INTERLINEA * 1.6, val))
            verdad.append(et + " " + val)
        return " || ".join(verdad)


# ---------------------------------------------------------------- tipos de página
def pag_prosa(rng, cols: list[tuple[float, float]], N=52, **kw) -> Pagina:
    p = Pagina()
    n = N
    for (x, w) in cols:
        ls = p.prosa(x, w, 60, n, rng, **kw)
        p.verdad.append(unir(ls))
    return p


def construir(tipo: str, rng: random.Random, W: float = ANCHO, N: int = 52) -> Pagina:
    M = 50.0
    util = W - 2 * M
    if tipo == "c1":
        return pag_prosa(rng, [(M, util)], N=N)
    if tipo == "c2_24":
        w = (util - 24) / 2
        return pag_prosa(rng, [(M, w), (M + w + 24, w)], N=N)
    if tipo == "c2_8":                      # sin calle libre (< 2 alturas)
        w = (util - 8) / 2
        return pag_prosa(rng, [(M, w), (M + w + 8, w)], N=N)
    if tipo == "c2u":
        g = 30
        w1 = (util - g) * 0.62
        return pag_prosa(rng, [(M, w1), (M + w1 + g, util - g - w1)], N=N)
    if tipo == "c3u":
        g = 20
        r = util - 2 * g
        a, b = r * 0.45, r * 0.30
        return pag_prosa(rng, [(M, a), (M + a + g, b), (M + a + b + 2 * g, r - a - b)], N=N)
    if tipo == "c3_angosta":                # tres columnas angostas (renglones cortos: < 4 palabras)
        g = 18
        r = util - 2 * g
        w = r / 3 * 0.9
        return pag_prosa(rng, [(M, w), (M + w + g + 10, w), (M + 2 * (w + g) + 20, w)], N=N)
    if tipo in ("prosa_tabla", "prosa_form", "tabla_prosa"):
        p = Pagina()
        g = 28
        wp = util * 0.58
        wt = util - wp - g
        xp, xt = (M, M + wp + g)
        if tipo == "tabla_prosa":
            xp, xt = M + wt + g, M
        ls = p.prosa(xp, wp, 60, N - 2, rng)
        pv = unir(ls)
        tv = (p.tabla(xt, wt, 60, N // 2 - 4, 3, rng) if tipo != "prosa_form" else p.formulario(xt, wt, 60, N // 2 - 4, rng))
        tv = tv.replace(" || ", " ")
        p.verdad = [pv, tv] if tipo != "tabla_prosa" else [tv, pv]
        return p
    if tipo == "form_2col":                 # formulario a dos columnas de rótulo: valor
        p = Pagina()
        g = 24
        w = (util - g) / 2
        v1 = p.formulario(M, w, 60, N // 2 - 2, rng).split(" || ")
        v2 = p.formulario(M + w + g, w, 60, N // 2 - 2, rng).split(" || ")
        p.verdad = [" ".join(a + " " + b for a, b in zip(v1, v2))]      # filas de izquierda a derecha
        return p
    if tipo == "tabla_ancha":
        p = Pagina()
        ls = p.prosa(M, util, 60, 8, rng)
        pv = unir(ls)
        tv = p.tabla(M, util, 60 + 8 * INTERLINEA + 20, N // 2 + 2, 4, rng)
        p.verdad = [pv, tv]
        return p
    if tipo == "c2_desfase":                # segunda columna más abajo y con otro interlineado
        p = Pagina()
        g = 26
        w = (util - g) / 2
        p.verdad = [unir(p.prosa(M, w, 60, N, rng))]
        base = len(p.ops)
        ls = partir_en_lineas(palabras(rng, N * 9), w, rng)[: N - 5]
        for i, (t, _e) in enumerate(ls):
            p.ops.append((M + w + g, 66 + i * 11.0, t))
        p.verdad.append(unir(ls))
        return p
    if tipo == "c2_titulo_pie":             # título a todo lo ancho, dos columnas y número de página en la calle
        p = Pagina()
        g = 26
        w = (util - g) / 2
        tit = "CLÁUSULA PRIMERA OBJETO DEL CONTRATO NÚMERO 202600000926"
        p.ops.append((M, 50, tit))
        p.verdad = [tit, unir(p.prosa(M, w, 80, N - 4, rng)), unir(p.prosa(M + w + g, w, 80, N - 4, rng))]
        pie = "Página 3"
        p.ops.append((W / 2 - ancho(pie) / 2, 80 + (N - 4) * INTERLINEA + 10, pie))
        p.verdad.append(pie)
        return p
    if tipo in ("tabla_celdas3", "tabla_celdas2"):
        p = Pagina()
        nc = 3 if tipo.endswith("3") else 2
        p.verdad = [p.celdas(M, util, 60, 14 if N > 40 else 9, nc, rng)]
        return p
    if tipo == "guion_real":
        return pag_prosa(rng, [(M, util)], N=N, guionar=False, reales=True)
    if tipo == "guion_real_eol":
        return pag_prosa(rng, [(M, util * 0.5)], N=N, guionar=True, romper_reales=True)
    if tipo == "sin_guiones":
        return pag_prosa(rng, [(M, util)], N=N, guionar=False, reales=False)
    raise ValueError(tipo)


TIPOS = ["c1", "c2_24", "c2_8", "c2u", "c3u", "c3_angosta", "prosa_tabla", "prosa_form", "tabla_prosa", "form_2col",
         "tabla_ancha", "c2_desfase", "c2_titulo_pie", "tabla_celdas3", "tabla_celdas2", "guion_real", "guion_real_eol", "sin_guiones"]


# ---------------------------------------------------------------- escritores
def _cm_pie(rotar: int) -> str:
    return {90: "0 1 -1 0 595 0", 270: "0 -1 1 0 0 842", 180: "-1 0 0 -1 595 842"}[rotar]


def escribir_reportlab(p: Pagina, ruta: Path, rotar: int = 0, pie: bool = False):
    from reportlab.pdfgen import canvas
    if pie and rotar in (90, 270):
        W, H = ALTO, ANCHO
    else:
        W, H = ANCHO, ALTO
    c = canvas.Canvas(str(ruta), pagesize=(ANCHO, ALTO))
    if pie:
        a = _cm_pie(rotar).split()
        c.transform(*[float(v) for v in a])
        vw, vh = (W, H) if rotar != 180 else (ANCHO, ALTO)
    else:
        vh = ALTO
    c.setFont(FUENTE, TAM)
    for x, y, t in p.ops:
        c.drawString(x, vh - y, t)
    c.save()
    if rotar:
        import pikepdf
        with pikepdf.open(ruta, allow_overwriting_input=True) as pdf:     # reportlab intercambia la caja si rota
            pdf.pages[0].Rotate = rotar
            pdf.save(ruta)


def escribir_fpdf(p: Pagina, ruta: Path, rotar: int = 0):
    from fpdf import FPDF
    f = FPDF(unit="pt", format=(ANCHO, ALTO))
    f.set_auto_page_break(False)
    f.add_page()
    f.set_font("Helvetica", size=TAM)
    for x, y, t in p.ops:
        f.text(x, y, t)
    f.output(str(ruta))
    if rotar:
        import pikepdf
        with pikepdf.open(ruta, allow_overwriting_input=True) as pdf:
            pdf.pages[0].Rotate = rotar
            pdf.save(ruta)


def _esc(t: str) -> bytes:
    b = t.encode("cp1252")
    return b.replace(b"\\", b"\\\\").replace(b"(", b"\\(").replace(b")", b"\\)")


def escribir_raw(p: Pagina, ruta: Path, modo: str, rotar: int = 0, pie: bool = False):
    import pikepdf
    pdf = pikepdf.new()
    pdf.add_blank_page(page_size=(ANCHO, ALTO))
    pg = pdf.pages[0]
    f = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                             BaseFont=pikepdf.Name.Helvetica,
                                             Encoding=pikepdf.Name.WinAnsiEncoding))
    pg.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=f))
    out = [b""]
    if pie:
        out.append(_cm_pie(rotar).encode() + b" cm")
        vh = ALTO if rotar == 180 else ANCHO
    else:
        vh = ALTO
    out.append(b"BT /F1 %.1f Tf" % TAM)
    for x, y, t in p.ops:
        yy = vh - y
        if modo == "palabra":
            cur = x
            for w in t.split(" "):
                out.append(b"1 0 0 1 %.2f %.2f Tm (%s) Tj" % (cur, yy, _esc(w)))
                cur += ancho(w + " ")
        elif modo == "tj":
            ws = t.split(" ")
            arr = b" ".join(b"(%s)" % _esc(w) for w in ws)
            arr = arr.replace(b") (", b") -278 (")
            out.append(b"1 0 0 1 %.2f %.2f Tm [%s] TJ" % (x, yy, arr))
        else:
            out.append(b"1 0 0 1 %.2f %.2f Tm (%s) Tj" % (x, yy, _esc(t)))
    out.append(b"ET")
    pg.Contents = pdf.make_stream(b"\n".join(out))
    if rotar:
        pg.Rotate = rotar
    pdf.save(ruta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("salida")
    ap.add_argument("--semillas", type=int, default=3)
    a = ap.parse_args()
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    verdad: dict[str, list[str]] = {}
    meta: dict[str, dict] = {}
    escritores = ["rl", "fp", "raw_linea", "raw_palabra", "raw_tj"]
    n = 0
    for ti, tipo in enumerate(TIPOS):
        for s in range(a.semillas):
            semilla = 40000 + ti * 10 + s
            rng = random.Random(semilla)
            p = construir(tipo, rng)
            rng_l = random.Random(semilla)
            pl = construir(tipo, rng_l, W=ALTO, N=36)           # apaisada: para las hojas de pie con /Rotate 90/270
            for rot, pie in [(0, False), (90, False), (180, False), (270, False), (90, True), (270, True), (180, True)]:
                if rot and tipo not in ("c1", "c2u", "c3u", "prosa_tabla", "guion_real") or (rot and s > 0):
                    continue
                esc = escritores[(ti + s) % len(escritores)]
                if rot and esc == "fp":
                    esc = "rl"
                if pie and esc not in ("rl", "raw_linea", "raw_palabra", "raw_tj"):
                    esc = "rl"
                nombre = f"{tipo}_s{s}_{esc}_r{rot}{'p' if pie else ''}.pdf"
                q = pl if (pie and rot in (90, 270)) else p
                if esc == "rl":
                    escribir_reportlab(q, sal / nombre, rot, pie)
                elif esc == "fp":
                    escribir_fpdf(q, sal / nombre, rot)
                else:
                    escribir_raw(q, sal / nombre, esc.split("_")[1], rot, pie)
                verdad[nombre] = [" ".join(q.verdad)]
                meta[nombre] = dict(tipo=tipo, escritor=esc, rotar=rot, pie=pie)
                n += 1
    (sal / "verdad.json").write_text(json.dumps(verdad, ensure_ascii=False), encoding="utf8")
    (sal / "meta.json").write_text(json.dumps(meta), encoding="utf8")
    print(n, "PDF en", sal)


if __name__ == "__main__":
    main()
