"""Mide TEDS / TEDS-struct del módulo de tablas de Legere sobre bancos públicos.

Entrada: las muestras que deja ``preparar.py`` (``<muestras>/<banco>/gt.jsonl`` +
PNG). Para cada imagen (un recorte de UNA tabla, con un margen blanco
añadido para que el layout la vea como región de una página): OCR de Legere +
``extraer_tablas`` (layout + SLANet + líneas + consenso + alineación). Si hay
varias regiones gana la de mayor área; sin región → TEDS 0 (cuenta como
``no detectada``).

La salida es un ``.jsonl`` incremental (reanudable) y un resumen por banco y
partición. Reportar SOLO la partición ``prueba``; ``desarrollo`` es para mirar
fallos y decidir cambios.

Uso::

    python -I -X utf8 medir_externos.py --bancos fintabnet pubtabnet \\
        --particion prueba --perfil maximo --salida r.jsonl
"""

from __future__ import annotations

import argparse
import html as _html
import json
import os
import sys
import tempfile
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Señales del diagnóstico de ``pre/`` que se guardan por tabla (selector de estructura xl).
_DIAG_SELECTOR = frozenset({"brillo_medio", "contraste", "contraste_tinta", "nitidez", "ruido", "sombra",
                            "oscura", "lavada", "bajo_contraste", "borrosa", "ruidosa", "iluminacion_desigual",
                            "foto", "confianza_media", "confianza_calibrada_media", "prop_conf_baja", "dpi_efectivo"})

MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")
MUESTRAS = Path(os.path.join((os.environ.get("LEGERE_DESCARGAS") or sys.exit("Falta la variable de entorno LEGERE_DESCARGAS (carpeta local de datos escaneados).")), "muestras"))


def _num(v):
    """Número de una señal del diagnóstico (los booleanos como 0/1); ``None`` si no lo es."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return {"True": 1.0, "False": 0.0}.get(str(v))


def html_de_tabla(tabla) -> str:
    """HTML de una ``Tabla`` de Legere en orden de filas (th = td para la métrica)."""
    por_fila: dict[int, list] = {}
    for c in tabla.celdas:
        por_fila.setdefault(c.fila, []).append(c)
    partes = ["<table><tbody>"]
    for f in range(tabla.n_filas):
        partes.append("<tr>")
        for c in sorted(por_fila.get(f, []), key=lambda c: c.columna):
            at = ""
            if c.colspan > 1:
                at += f' colspan="{c.colspan}"'
            if c.rowspan > 1:
                at += f' rowspan="{c.rowspan}"'
            partes.append(f"<td{at}>{_html.escape(c.texto)}</td>")
        partes.append("</tr>")
    partes.append("</tbody></table>")
    return "".join(partes)


def _margen(img, frac: float = 0.08):
    """Imagen con margen y el tamaño del margen ``p`` (para la caja de la tabla)."""
    import cv2
    h, w = img.shape[:2]
    p = max(24, int(frac * max(h, w)))
    # color de fondo = mediana del borde (la foto puede no ser blanca)
    borde = img[[0, -1], :, :].reshape(-1, 3)
    fondo = [int(v) for v in __import__("numpy").median(borde, axis=0)]
    return cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=fondo), p


def _experimento_previo(img):
    """Experimentos de preprocesado del recorte (LEGERE_EXP_PRE): unsharp, nlm, bg, contraste (se combinan con +)."""
    modo = os.environ.get("LEGERE_EXP_PRE", "")
    if not modo:
        return img
    import cv2
    import numpy as np
    for paso in modo.split("+"):
        if paso == "unsharp":
            img = cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 2.0), -0.8, 0)
        elif paso == "nlm":
            img = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
        elif paso == "bg":
            gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
            fondo = cv2.GaussianBlur(fondo, (0, 0), 15)
            n = np.clip(gris.astype(np.float32) / np.maximum(fondo, 1) * 255, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(n, cv2.COLOR_GRAY2BGR)
        elif paso == "contraste":
            gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            lo, hi = np.percentile(gris, 2), np.percentile(gris, 98)
            n = np.clip((gris.astype(np.float32) - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(n, cv2.COLOR_GRAY2BGR)
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bancos", nargs="+", required=True)
    ap.add_argument("--particion", choices=["desarrollo", "prueba", "ambas"], default="prueba")
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--modo", choices=["pipeline", "region"], default="pipeline",
                    help="pipeline = Legere detecta la región (layout); "
                         "region = la imagen ES la tabla (solo estructura+texto)")
    ap.add_argument("--muestras", type=Path, default=MUESTRAS)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--escala", default="1",
                    help="reescala previa: un numero, o 'auto' = x2 si el lado mayor "
                         "mide < 1100 px (recortes de baja resolucion)")
    ap.add_argument("--ids", type=Path, default=None,
                    help="archivo con un id por linea: mide solo esos")
    ap.add_argument("--ajuste", action="append", default=[],
                    help="experimento: modulo.CONSTANTE=valor sobre legereocr.tablas.* "
                         "(p. ej. alineacion._FRACCION_FILAS_MODALES=0.5)")
    ap.add_argument("--con-giro", action="store_true",
                    help="modo region: deja que la orientacion de PAGINA gire el recorte (por defecto NO: "
                         "la imagen es una tabla derecha y un giro falso descuadra la caja y hunde la medida)")
    ap.add_argument("--max", type=int, default=0, help="tope por banco (0 = todas)")
    ap.add_argument("--etiqueta", default="", help="nota libre para el jsonl")
    a = ap.parse_args()

    os.environ.setdefault("LEGERE_ARENA", "0")
    import cv2
    import numpy as np

    from teds import cell_f1, jaccard_posiciones, teds
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere

    import importlib
    for ajuste in a.ajuste:
        destino, valor = ajuste.split("=", 1)
        modulo, nombre = destino.rsplit(".", 1)
        mod = importlib.import_module(f"legereocr.tablas.{modulo}")
        setattr(mod, nombre, type(getattr(mod, nombre))(valor))
    if a.modo == "region" and not a.con_giro:
        import legereocr.api as _api
        _api.decidir_orientacion = lambda *args, **kw: (0, {})
    ocr = Legere(perfil=a.perfil, modelos_dir=MODELOS)
    hechos = set()
    if a.salida.exists():
        for linea in a.salida.read_text(encoding="utf-8").splitlines():
            r = json.loads(linea)
            hechos.add((r["banco"], r["id"]))
    tmp = Path(tempfile.mkdtemp(prefix="ext_tabla_"))
    with a.salida.open("a", encoding="utf-8") as fh:
        for banco in a.bancos:
            carpeta = a.muestras / banco
            items = [json.loads(x) for x in
                     (carpeta / "gt.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            if a.particion != "ambas":
                items = [i for i in items if i["particion"] == a.particion]
            if a.ids:
                ids = set(a.ids.read_text(encoding="utf-8").split())
                items = [i for i in items if i["id"] in ids]
            if a.max:
                items = items[: a.max]
            for it in items:
                if (banco, it["id"]) in hechos:
                    continue
                img = cv2.imdecode(np.fromfile(str(carpeta / (it["id"] + ".png")), np.uint8),
                                   cv2.IMREAD_COLOR)
                ruta = tmp / "t.png"
                factor = (2.0 if max(img.shape[:2]) < 1100 else 1.0)                     if a.escala == "auto" else float(a.escala)
                if factor != 1.0:
                    img = cv2.resize(img, None, fx=factor, fy=factor,
                                     interpolation=cv2.INTER_CUBIC)
                img = _experimento_previo(img)
                con_margen, pad = _margen(img)
                cv2.imencode(".png", con_margen)[1].tofile(str(ruta))
                t0 = time.perf_counter()
                reg = {"modo": a.modo, "escala": a.escala, "banco": banco, "id": it["id"], "particion": it["particion"],
                       "meta": it.get("meta", {}), "etiqueta": a.etiqueta}
                try:
                    cruda = next(iter(ingesta.iterar_paginas(ruta)))
                    pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                    if imagen is None and (pagina.diagnostico or {}).get("error"):
                        reg["reintento_por"] = pagina.diagnostico["error"][:80]
                        cruda = next(iter(ingesta.iterar_paginas(ruta)))
                        pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
                    reg["orient"] = (pagina.diagnostico or {}).get("orientacion_grados", 0)
                    reg["diag"] = {k: _num(v) for k, v in (pagina.diagnostico or {}).items()
                                   if k in _DIAG_SELECTOR and _num(v) is not None}
                    reg["calidad"] = (pagina.calidad or {}).get("puntaje")
                    if a.modo == "region":
                        hi, wi = imagen.shape[:2]
                        sy, sx = hi / con_margen.shape[0], wi / con_margen.shape[1]
                        h0, w0 = img.shape[:2]
                        caja = (pad * sx, pad * sy, (pad + w0) * sx, (pad + h0) * sy)
                        t1 = mod_tablas.extraer_tabla_en_region(
                            pagina, imagen, caja, modelos_dir=MODELOS)
                        tablas = [t1] if t1 is not None else []
                    else:
                        tablas = mod_tablas.extraer_tablas(pagina, imagen, modelos_dir=MODELOS)
                except Exception as e:                      # un fallo no tumba la corrida
                    tablas, reg["error"] = [], f"{type(e).__name__}: {e}"[:200]
                if tablas:
                    t = max(tablas, key=lambda t: (t.region[2] - t.region[0]) * (t.region[3] - t.region[1]))
                    h = html_de_tabla(t)
                    reg.update(detectada=True, n_tablas=len(tablas), dudosa=bool(t.dudosa),
                               motivo=t.motivo_dudosa,
                               consenso=(t.verificacion or {}).get("consenso"),
                               dims=[t.n_filas, t.n_columnas],
                               teds=teds(h, it["html"]), teds_struct=teds(h, it["html"], True),
                               cell=cell_f1(h, it["html"]),
                               estructura_jaccard=jaccard_posiciones(h, it["html"]), html_pred=h)
                else:
                    reg.update(detectada=False, teds=0.0, teds_struct=0.0,
                               cell=cell_f1("", it["html"]), estructura_jaccard=0.0)
                reg["s"] = round(time.perf_counter() - t0, 2)
                reg["html_gt"] = it["html"]
                fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                fh.flush()
                print(banco, it["id"][:40], f"TEDS={reg['teds']:.3f} S={reg['teds_struct']:.3f} "
                      f"cell-F1={reg['cell']['f1']:.3f}", f"{reg['s']}s", flush=True)
    resumen(a.salida)


def resumen(salida: Path) -> None:
    filas = [json.loads(x) for x in salida.read_text(encoding="utf-8").splitlines() if x.strip()]
    claves = sorted({(r["banco"], r["particion"]) for r in filas})
    for banco, part in claves:
        g = [r for r in filas if r["banco"] == banco and r["particion"] == part]
        n = len(g)
        cell = [r["cell"]["f1"] for r in g if "cell" in r]
        jac = [r["estructura_jaccard"] for r in g if "estructura_jaccard" in r]
        extra = (f" cell-F1={sum(cell)/len(cell):.4f} Jaccard={sum(jac)/len(jac):.4f}" if cell else "")
        print(f"{banco:18s} {part:10s} n={n:4d} TEDS={sum(r['teds'] for r in g)/n:.4f} "
              f"TEDS-struct={sum(r['teds_struct'] for r in g)/n:.4f}{extra} "
              f"detectadas={sum(r['detectada'] for r in g)/n:.3f} "
              f"dudosas={sum(bool(r.get('dudosa')) for r in g)/n:.3f}")


if __name__ == "__main__":
    main()
