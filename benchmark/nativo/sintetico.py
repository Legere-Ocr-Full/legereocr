"""Banco SINTÉTICO con verdad para páginas PDF nativas con la capa de texto desordenada.

Genera PDFs nativos (content stream escrito a mano, sin dependencias) donde el ORDEN
DE EMISIÓN del texto no coincide con el orden visual — lo que hacen los contratos de contratación pública
reales — y la verdad (pares etiqueta:valor, celdas de tabla) viaja en un JSON aparte.
Todo es sintético; el número de contrato es siempre 202600000926.

Casos (cada uno con tres órdenes de emisión: ``natural``, ``barajado``, ``columnas``):

* ``form``: formulario de pares «Etiqueta N: valor» en dos columnas.
* ``tabla_borde``: tabla con rejilla dibujada (líneas) y fusión nula.
* ``tabla_sin_borde``: la misma tabla sin líneas (solo alineación).
* ``mixta``: título + formulario + tabla con borde + párrafo.

Uso::

    python benchmark/nativo/sintetico.py generar DIR            # escribe pdf + gt json
    python benchmark/nativo/sintetico.py puntuar DIR LEG.json MU.json [--salida r.json]

``puntuar`` consume las salidas de ``medir_nativo.py --motor legere|mupdf --dir DIR``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import unicodedata
from pathlib import Path

ANCHO, ALTO = 595.0, 842.0
CONTRATO = "202600000926"
ETIQUETAS = ["Objeto", "Plazo", "Valor", "Entidad", "Modalidad", "Fecha", "Supervisor",
             "Ciudad", "Anticipo", "Garantia", "Cargo", "Rubro", "Vigencia", "Estado"]
VALORES = ["Servicios de apoyo", "Seis meses", "Dos millones", "Alcaldia Demo", "Directa",
           "Treinta de junio", "Persona Demo", "Ciudad Demo", "Cero", "Poliza uno",
           "Profesional", "Funcionamiento", "Anual", "Vigente"]
ENCABEZADOS = ["Item", "Descripcion", "Cantidad", "Unidad", "Total"]
PALABRAS = ["Papel", "Tinta", "Carpeta", "Lapiz", "Cinta", "Sobre", "Toner", "Grapa",
            "Cuaderno", "Borrador", "Regla", "Marcador"]


# ------------------------------ escritor PDF mínimo ------------------------------

def _esc(t: str) -> str:
    return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _texto_obj(x: float, y: float, t: str, tam: float = 10.0) -> str:
    return f"BT /F1 {tam} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({_esc(t)}) Tj ET"


def _linea_obj(x0: float, y0: float, x1: float, y1: float) -> str:
    return f"0.5 w {x0:.2f} {y0:.2f} m {x1:.2f} {y1:.2f} l S"


def escribir_pdf(ruta: Path, paginas: list[list[str]]) -> None:
    objs: list[bytes] = []

    def add(b: bytes) -> int:
        objs.append(b)
        return len(objs)

    add(b"")  # 1 catálogo (se rellena)
    add(b"")  # 2 páginas
    fuente = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                 b"/Encoding /WinAnsiEncoding >>")
    ids = []
    for ops in paginas:
        cuerpo = "\n".join(ops).encode("cp1252")
        c = add(b"<< /Length %d >>\nstream\n" % len(cuerpo) + cuerpo + b"\nendstream")
        p = add(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {ANCHO} {ALTO}] "
                f"/Resources << /Font << /F1 {fuente} 0 R >> >> /Contents {c} 0 R >>".encode())
        ids.append(p)
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = (f"<< /Type /Pages /Count {len(ids)} /Kids [" +
               " ".join(f"{i} 0 R" for i in ids) + "] >>").encode()
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for n, b in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{n} 0 obj\n".encode() + b + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for o in offs:
        out += f"{o:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").encode()
    ruta.write_bytes(bytes(out))


# ------------------------------ generadores de página ------------------------------

def _orden(items: list, modo: str, rng: random.Random, clave_col=None) -> list:
    """items = [(texto_obj, fila, col)]; modo: natural | barajado | columnas."""
    if modo == "barajado":
        r = list(items)
        rng.shuffle(r)
        return r
    if modo == "columnas":
        return sorted(items, key=lambda it: (it[2], it[1]))
    return sorted(items, key=lambda it: (it[1], it[2]))


def pagina_form(rng, modo, n_pares=10, y0=780.0, x0=50.0):
    ops_items, pares = [], []
    idx = rng.sample(range(len(ETIQUETAS)), min(n_pares, len(ETIQUETAS)))
    for k, j in enumerate(idx):
        col, fila = k % 2, k // 2
        x = x0 + col * 270
        y = y0 - fila * 26
        etq = f"{ETIQUETAS[j]} {k + 1}:"
        val = VALORES[j] if j else f"{VALORES[j]} {CONTRATO}"
        ops_items.append((_texto_obj(x, y, etq), fila, col * 2))
        ops_items.append((_texto_obj(x + 95, y, val), fila, col * 2 + 1))
        pares.append([etq.rstrip(":"), val])
    ops = [t for t, _, _ in _orden(ops_items, modo, rng)]
    return ops, {"pares": pares, "tablas": []}, y0 - (len(idx) // 2 + 1) * 26


def pagina_tabla(rng, modo, borde, n_filas=7, y0=700.0, x0=50.0):
    anchos = [40, 190, 70, 70, 90]
    xs = [x0]
    for a in anchos:
        xs.append(xs[-1] + a)
    alto_f = 22.0
    items, celdas, ops_fijos = [], [], []
    filas = [ENCABEZADOS]
    for r in range(n_filas):
        filas.append([str(r + 1), f"{rng.choice(PALABRAS)} {rng.choice(PALABRAS).lower()}",
                      str(rng.randint(1, 99)), rng.choice(["Unidad", "Caja", "Paquete"]),
                      f"{rng.randint(10, 999) * 100}"])
    for r, fila in enumerate(filas):
        y = y0 - r * alto_f
        for c, v in enumerate(fila):
            items.append((_texto_obj(xs[c] + 4, y - 15, v), r, c))
            celdas.append({"fila": r, "col": c, "texto": v})
    if borde:
        for r in range(len(filas) + 1):
            y = y0 - r * alto_f
            ops_fijos.append(_linea_obj(xs[0], y, xs[-1], y))
        for x in xs:
            ops_fijos.append(_linea_obj(x, y0, x, y0 - len(filas) * alto_f))
    ops = ops_fijos + [t for t, _, _ in _orden(items, modo, rng)]
    return ops, {"pares": [], "tablas": [{"celdas": celdas}]}, y0 - (len(filas) + 1) * alto_f


def pagina_mixta(rng, modo):
    ops = [_texto_obj(50, 810, f"CONTRATO DE PRESTACION No. {CONTRATO}", 14)]
    o1, gt1, y = pagina_form(rng, modo, 6, y0=770.0)
    o2, gt2, y = pagina_tabla(rng, modo, True, 5, y0=y - 10)
    parrafo = [_texto_obj(50, y - 20 - 14 * i, t) for i, t in enumerate(
        ["Las partes acuerdan los terminos descritos en el presente documento sintetico",
         "y declaran conocer el alcance de cada una de las clausulas aqui contenidas."])]
    if modo == "barajado":
        todo = o1 + o2 + parrafo
        rng.shuffle(todo)
        ops += todo
    else:
        ops += o1 + o2 + parrafo
    return ops, {"pares": gt1["pares"], "tablas": gt2["tablas"]}


def generar(dest: Path, paginas_por_caso: int = 8, semilla: int = 7) -> int:
    dest.mkdir(parents=True, exist_ok=True)
    rng = random.Random(semilla)
    n = 0
    for caso in ("form", "tabla_borde", "tabla_sin_borde", "mixta"):
        for modo in ("natural", "barajado", "columnas"):
            pags, gts = [], []
            for _ in range(paginas_por_caso):
                if caso == "form":
                    ops, gt, _ = pagina_form(rng, modo)
                elif caso == "tabla_borde":
                    ops, gt, _ = pagina_tabla(rng, modo, True)
                elif caso == "tabla_sin_borde":
                    ops, gt, _ = pagina_tabla(rng, modo, False)
                else:
                    ops, gt = pagina_mixta(rng, modo)
                pags.append(ops)
                gts.append(gt)
            nombre = f"{caso}__{modo}"
            escribir_pdf(dest / f"{nombre}.pdf", pags)
            (dest / f"{nombre}.gt.json").write_text(
                json.dumps({"caso": caso, "modo": modo, "paginas": gts}, indent=0),
                encoding="utf-8")
            n += 1
    return n


# ------------------------------ puntuación ------------------------------

def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t).strip().lower())


def _toks(t: str) -> list[str]:
    return re.findall(r"[^\W_]+", _norm(t))


def _contiguo(toks: list[str], frase: list[str]) -> bool:
    n = len(frase)
    return n > 0 and any(toks[i:i + n] == frase for i in range(len(toks) - n + 1))


def _campos_desde_texto(texto: str) -> list[tuple[str, str]]:
    """Lo que haría un consumidor sobre texto plano: regex «Etiqueta: valor» por línea."""
    pares = []
    for ln in texto.splitlines():
        for m in re.finditer(r"([^\W\d_][\w ]*?\s*\d*)\s*:\s*(.+?)(?=\s{2,}\S+\s*\d*\s*:|$)", ln):
            pares.append((_norm(m.group(1)), _norm(m.group(2))))
    return pares


def _f1_tabla(pred_tablas: list, gt_tablas: list) -> tuple[int, int, int]:
    """(aciertos, n_pred_celdas, n_gt_celdas) con asignación voraz GT→mejor predicha."""
    gts = [{(c["fila"], c["col"]): _norm(c["texto"]) for c in t["celdas"] if _norm(c["texto"])}
           for t in gt_tablas]
    preds = [{(r, c): _norm(v) for r, c, v in t if _norm(v)} for t in pred_tablas]
    usado, ac = set(), 0
    for g in gts:
        mejor, mj = 0, None
        for j, p in enumerate(preds):
            if j in usado:
                continue
            a = sum(1 for pos, v in p.items() if g.get(pos) == v)
            if a > mejor:
                mejor, mj = a, j
        if mj is not None:
            usado.add(mj)
            ac += mejor
    return ac, sum(len(p) for p in preds), sum(len(g) for g in gts)


def _f1(ac, pred, gt):
    p, r = ac / pred if pred else 0.0, ac / gt if gt else 0.0
    return round(2 * p * r / (p + r), 4) if p + r else 0.0


def puntuar(dir_: Path, leg: dict, mu: dict) -> dict:
    gts = sorted(dir_.glob("*.gt.json"))
    pdfs = sorted(dir_.glob("*.pdf"))
    agg: dict = {}
    for k, (pdf, gtp) in enumerate(zip(pdfs, gts)):
        gt = json.loads(gtp.read_text(encoding="utf-8"))
        clave = f"d{k:03d}"
        grupos = (f'{gt["caso"]}/{gt["modo"]}', f'{gt["modo"]}', "total")
        motores = {
            "legere": {r["i"]: r for r in leg.get(clave, []) if "i" in r},
            "mupdf": {r["i"]: r for r in mu.get(clave, []) if "i" in r},
        }
        for i, gpag in enumerate(gt["paginas"]):
            for mot, pags in motores.items():
                r = pags.get(i)
                if r is None or r.get("nativa") is False:
                    continue
                salidas = {"texto": r.get("texto", "")}
                if mot == "legere":
                    salidas["markdown"] = r.get("markdown", "")
                else:
                    salidas["texto+tablas"] = r.get("texto", "") + "\n" + "\n".join(
                        r.get("tablas_md", []))
                for sal, txt in salidas.items():
                    toks = _toks(txt)
                    n_p = len(gpag["pares"])
                    ok_p = sum(_contiguo(toks, _toks(a) + _toks(b)) for a, b in gpag["pares"])
                    filas_ok = filas_n = 0
                    for t in gpag["tablas"]:
                        por_fila: dict = {}
                        for c in t["celdas"]:
                            por_fila.setdefault(c["fila"], {})[c["col"]] = c["texto"]
                        for f in por_fila.values():
                            filas_n += 1
                            frase = [x for c in sorted(f) for x in _toks(f[c])]
                            filas_ok += _contiguo(toks, frase)
                    for g in grupos:
                        a = agg.setdefault(f"{mot}:{sal}", {}).setdefault(g, collections_dd())
                        a["pares"] += n_p
                        a["pares_ok"] += ok_p
                        a["filas"] += filas_n
                        a["filas_ok"] += filas_ok
                # campos y tablas (por motor)
                if mot == "legere":
                    cam = [(_norm(e).rstrip(":"), _norm(v)) for e, v in r.get("campos", [])]
                else:
                    cam = _campos_desde_texto(r.get("texto", ""))
                gt_c = {(_norm(a), _norm(b)) for a, b in gpag["pares"]}
                ok_c = len(gt_c & set(cam))
                ac, npred, ngt = _f1_tabla(r.get("tablas_celdas", []), gpag["tablas"])
                for g in grupos:
                    a = agg.setdefault(f"{mot}:estructura", {}).setdefault(g, collections_dd())
                    a["campos_gt"] += len(gt_c)
                    a["campos_pred"] += len(set(cam))
                    a["campos_ok"] += ok_c
                    a["celdas_ok"] += ac
                    a["celdas_pred"] += npred
                    a["celdas_gt"] += ngt
    res = {}
    for k, grupos in agg.items():
        res[k] = {}
        for g, a in sorted(grupos.items()):
            fila = {}
            if "pares" in a and a["pares"] and not k.endswith("estructura"):
                fila["pares_contiguos"] = round(a["pares_ok"] / a["pares"], 4)
            if a.get("filas") and not k.endswith("estructura"):
                fila["filas_integras"] = round(a["filas_ok"] / a["filas"], 4)
            if k.endswith("estructura"):
                if a["campos_gt"]:
                    p = a["campos_ok"] / a["campos_pred"] if a["campos_pred"] else 0.0
                    r_ = a["campos_ok"] / a["campos_gt"]
                    fila["campos_P"], fila["campos_R"] = round(p, 4), round(r_, 4)
                if a["celdas_gt"]:
                    fila["celdas_F1"] = _f1(a["celdas_ok"], a["celdas_pred"], a["celdas_gt"])
                    fila["celdas_pred"] = a["celdas_pred"]
            res[k][g] = fila
    return res


def collections_dd():
    import collections
    return collections.defaultdict(int)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generar")
    g.add_argument("dir", type=Path)
    g.add_argument("--paginas", type=int, default=8)
    p = sub.add_parser("puntuar")
    p.add_argument("dir", type=Path)
    p.add_argument("legere", type=Path)
    p.add_argument("mupdf", type=Path)
    p.add_argument("--salida", type=Path)
    a = ap.parse_args()
    if a.cmd == "generar":
        print(generar(a.dir, a.paginas), "PDFs en", a.dir)
        return
    res = puntuar(a.dir, json.loads(a.legere.read_text(encoding="utf-8")),
                  json.loads(a.mupdf.read_text(encoding="utf-8")))
    txt = json.dumps(res, indent=1, ensure_ascii=False)
    print(txt)
    if a.salida:
        a.salida.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
