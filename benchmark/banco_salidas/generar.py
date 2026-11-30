"""Genera TODAS las salidas de Legere para cada página del banco, en dos filas:

  legere   el Documento de Legere (OCR real);
  verdad   el Documento construido desde la VERDAD (texto y cajas de la verdad) pasado a los MISMOS escritores:
           su distancia al ideal es el error PROPIO del escritor (OCR perfecto); legere - verdad lo pone el OCR.

Salida: ``SALIDA/<fila>/<pagina>/<tipo>.<ext>`` (el mismo formato que las filas de la competencia):
  pdf_fiel.pdf  pdf_presentable.pdf  pdf_transcrito.pdf  word.docx  svg_mixto.svg  excel.xlsx
  markdown.md   hocr.html            alto.xml            layout.txt        (+ ``_info.json`` con tiempos y errores)

La fila ``verdad`` solo existe en las páginas con cajas de verdad (sintético limpio y degradado —con las cajas de su
gemelo limpio—, XFUND, CORD). Se hace
sustituyendo, en la ingesta, las líneas OCR por las de la verdad (camino de páginas con capa de texto nativa
de ``api._pagina_nativa``, marcadas luego como ``ocr`` para que los escritores las traten como tales).

Uso (corrida pesada: bajo el tope de memoria; el comando completo está en LEEME.md):
  python -I -X utf8 benchmark/banco_salidas/generar.py --banco DIR --salida DIR [--filas legere,verdad]
         [--solo id1,id2] [--particion ajuste|prueba] [--repo RUTA | --rama NOMBRE] [--tipos a,b] [--reutilizar]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

RAIZ_AQUI = Path(__file__).resolve().parents[2]
TIPOS = ["pdf_fiel", "pdf_presentable", "pdf_transcrito", "word", "svg_mixto", "excel", "markdown", "hocr",
         "alto", "layout"]
ESTADO = {"verdad": False}   # la sustitución solo actúa mientras se genera la fila «verdad»
EXT = {"pdf_fiel": "pdf", "pdf_presentable": "pdf", "pdf_transcrito": "pdf", "word": "docx", "svg_mixto": "svg",
       "excel": "xlsx", "markdown": "md", "hocr": "html", "alto": "xml", "layout": "txt"}


def _resolver_repo(args) -> Path:
    if args.repo:
        return Path(args.repo).resolve()
    if args.rama:
        out = subprocess.run(["git", "-C", str(RAIZ_AQUI), "worktree", "list", "--porcelain"],
                             capture_output=True, text=True, check=True).stdout
        ruta = None
        for bloque in out.split("\n\n"):
            datos = dict(ln.split(" ", 1) for ln in bloque.splitlines() if " " in ln)
            if datos.get("branch", "").endswith("/" + args.rama):
                ruta = datos["worktree"]
        if not ruta:
            sys.exit(f"La rama {args.rama} no está en ningún worktree: crea uno (git worktree add) o usa --repo.")
        return Path(ruta)
    return RAIZ_AQUI


def _argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--banco", type=Path, required=True, help="carpeta con manifiesto.json y verdad/ (banco.py)")
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--filas", default="legere,verdad")
    ap.add_argument("--solo", default="")
    ap.add_argument("--particion", choices=["ajuste", "prueba"])
    ap.add_argument("--tipos", default=",".join(TIPOS))
    ap.add_argument("--repo", help="repo con el paquete legereocr a medir (por defecto, el de este script)")
    ap.add_argument("--rama", help="rama de git que esté en un worktree (alternativa a --repo)")
    ap.add_argument("--reutilizar", action="store_true", help="no regenera lo que ya existe")
    return ap.parse_args(argv)


# ------------------------------------------------------------------ fila «verdad»
def instalar_verdad(registro: dict[str, dict]) -> None:
    """Las páginas cuya ruta esté en ``registro`` entran con las líneas de la verdad en vez de pasar por el OCR."""
    import legereocr.api as api
    from legereocr import ingesta
    from legereocr.ingesta.pdf import LineaNativa, PalabraNativa

    iterar_original = ingesta.iterar_paginas

    def iterar(ruta, *a, **k):
        crudas = iterar_original(ruta, *a, **k)
        verdad = registro.get(str(Path(ruta).resolve())) if ESTADO["verdad"] else None
        if verdad is None:
            return crudas
        return _con_verdad(crudas, verdad)

    def _con_verdad(crudas, verdad):
        for cruda in crudas:
            k = cruda.escala_carga * 72.0 / (cruda.dpi_efectivo or 72)
            lineas = []
            for ln in verdad["lineas"]:
                ps = tuple(PalabraNativa(texto=verdad["palabras"][i]["t"],
                                         caja_pt=tuple(v * k for v in verdad["palabras"][i]["c"]))
                           for i in ln["p"])
                lineas.append(LineaNativa(texto=ln["t"], caja_pt=tuple(v * k for v in ln["c"]), palabras=ps))
            cruda.texto_nativo = "\n".join(ln.texto for ln in lineas)
            cruda.lineas_nativas = lineas
            cruda._verdad = True
            yield cruda

    procesar_original = api.Legere._procesar_pagina

    def procesar(self, cruda, devolver_imagen=False, hotwords=None, imagen_nativas=False):
        if not getattr(cruda, "_verdad", False):
            return procesar_original(self, cruda, devolver_imagen, hotwords, imagen_nativas)
        res = procesar_original(self, cruda, True, hotwords, True)
        pagina, imagen = res
        pagina.origen_texto = "ocr"
        pagina.diagnostico["verdad"] = True
        return (pagina, imagen) if devolver_imagen else pagina

    ingesta.iterar_paginas = iterar
    api.Legere._procesar_pagina = procesar
    os.environ["LEGERE_NATIVO_DESGUIONAR"] = "0"


def verdad_de_pagina(v: dict, banco: Path) -> dict | None:
    """Verdad con cajas de palabra que entra a la fila «verdad»: la propia, o, en el degradado del sintético, la de su
    gemelo limpio (misma página del PDF fuente, mismas dimensiones; el degradado solo añade ruido, desenfoque, un giro
    de hasta 0.7 grados y JPEG). Si no hay ninguna, None (OmniDocBench solo trae cajas de bloque y SmartDoc/UVDoc no
    traen cajas: construir una fila «con verdad» de ahí sería inventar las líneas)."""
    if v.get("verdad_cajas"):
        return v
    if v.get("variante") == "deg" and v["id"].endswith("_deg"):
        gemelo = banco / "verdad" / (v["id"][:-4] + "_limpio.json")
        if gemelo.is_file():
            g = json.loads(gemelo.read_text("utf-8"))
            if g.get("verdad_cajas"):
                return {**g, "imagen": v["imagen"]}
    return None


# ------------------------------------------------------------------ escritura de una página
def _medir(info: dict, clave: str, fn) -> None:
    t0 = time.perf_counter()
    try:
        fn()
        info[clave] = {"seg": round(time.perf_counter() - t0, 2)}
    except Exception as exc:  # noqa: BLE001
        info[clave] = {"error": f"{type(exc).__name__}: {exc}"[:200], "seg": round(time.perf_counter() - t0, 2)}
        traceback.print_exc(limit=2)


def _ruta(carpeta: Path, tipo: str) -> Path:
    return carpeta / f"{tipo}.{EXT[tipo]}"


def generar(ocr, ruta: Path, carpeta: Path, tipos: list[str], reutilizar: bool) -> dict:
    import legereocr.api as api
    from legereocr.salidas.alto import alto
    from legereocr.salidas.excel import documento_a_excel
    from legereocr.salidas.hocr import hocr
    from legereocr.salidas.layout_texto import layout_texto
    from legereocr.salidas.markdown import markdown
    from legereocr.salidas.pdf_transcrito import pdf_transcrito
    from legereocr.salidas.svg import svg as escribir_svg
    from legereocr.salidas.tablas_doc import tablas_de_pagina
    from legereocr.salidas.word import documento_a_word

    carpeta.mkdir(parents=True, exist_ok=True)
    info: dict = {}
    falta = [t for t in tipos if not (reutilizar and _ruta(carpeta, t).is_file())]
    if not falta:
        return info

    def tiene(*nombres):
        return any(t in falta for t in nombres)

    # 1) texto: un análisis con las regiones de layout y las tablas (como ``legere markdown --tablas``)
    if tiene("markdown", "hocr", "alto", "layout"):
        holder: dict = {}

        def analizar():
            from legereocr import foliacion
            from legereocr.post import union_paginas
            doc = ocr.analizar(ruta, regiones=True, tablas=True)
            foliacion.anotar_documento(doc)
            union_paginas.anotar_documento(doc)
            holder["doc"] = doc

        _medir(info, "analisis", analizar)
        doc = holder.get("doc")
        if doc is not None:
            if "markdown" in falta:
                _medir(info, "markdown", lambda: _ruta(carpeta, "markdown").write_text(markdown(doc), "utf-8"))
            if "hocr" in falta:
                _medir(info, "hocr", lambda: _ruta(carpeta, "hocr").write_text(hocr(doc), "utf-8"))
            if "alto" in falta:
                _medir(info, "alto", lambda: _ruta(carpeta, "alto").write_text(alto(doc), "utf-8"))
            if "layout" in falta:
                _medir(info, "layout", lambda: _ruta(carpeta, "layout").write_text(layout_texto(doc), "utf-8"))
            info["n_lineas"] = sum(len(p.lineas) for p in doc.paginas)

    # 2) PDF fiel y presentable: sus propios pases (como el producto)
    if "pdf_fiel" in falta:
        _medir(info, "pdf_fiel", lambda: ocr.pdf_buscable(ruta, _ruta(carpeta, "pdf_fiel"), modo="fiel"))
    if "pdf_presentable" in falta:
        _medir(info, "pdf_presentable",
               lambda: ocr.pdf_buscable(ruta, _ruta(carpeta, "pdf_presentable"), modo="presentable"))

    # 3) reconstrucciones: un pase con la imagen corregida, como ``pdf_transcrito``, ``word``, ``svg`` y ``excel``
    if tiene("pdf_transcrito", "word", "svg_mixto", "excel"):
        try:
            doc, imagenes = ocr._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True,
                                                siempre_imagen=True)
        except Exception as exc:  # noqa: BLE001
            info["pase_reconstruccion"] = {"error": f"{type(exc).__name__}: {exc}"[:200]}
            return info
        with imagenes:
            api._anotar_documento(doc, ruta, None, reescribe=True)
            if "pdf_transcrito" in falta:
                _medir(info, "pdf_transcrito", lambda: pdf_transcrito(
                    doc, _ruta(carpeta, "pdf_transcrito"), imagenes=imagenes or None, indice=None,
                    idioma=ocr._idioma, dominio=ocr._dominio, cifrado=None))
            if "word" in falta:
                _medir(info, "word", lambda: documento_a_word(
                    doc, _ruta(carpeta, "word"), imagenes or None, modelos_dir=ocr._modelos_dir, perfil=ocr._perfil))
            if "svg_mixto" in falta:
                def hacer_svg():
                    archivos = escribir_svg(doc, _ruta(carpeta, "svg_mixto"), imagenes, modo="mixto", tol=0.1, ibp=6,
                                            niveles="rejilla", relleno="medido", pre=None, calibrar_nivel=False,
                                            plazo=None)
                    info["svg_archivos"] = [Path(a).name for a in archivos]
                _medir(info, "svg_mixto", hacer_svg)
            if "excel" in falta:
                def hacer_excel():
                    tablas = {p.indice: tablas_de_pagina(p, imagenes.get(p.indice)) for p in doc.paginas}
                    documento_a_excel(doc, _ruta(carpeta, "excel"), tablas)
                _medir(info, "excel", hacer_excel)
    return info


def main(argv=None) -> int:
    args = _argumentos(argv)
    repo = _resolver_repo(args)
    sys.path.insert(0, str(repo))
    os.environ.setdefault("LEGERE_ARENA", "0")
    principal = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or repo)
    os.environ.setdefault("LEGERE_MODELOS", str(principal / "modelos"))
    import legereocr
    if Path(legereocr.__file__).resolve().parents[1] != repo:
        sys.exit(f"legereocr se importó de {legereocr.__file__}, no de {repo}")
    from legereocr import Legere

    manifiesto = json.loads((args.banco / "manifiesto.json").read_text("utf-8"))
    solo = set(filter(None, args.solo.split(",")))
    paginas = [m for m in manifiesto if (not solo or m["id"] in solo)
               and (not args.particion or m["particion"] == args.particion)]
    filas = args.filas.split(",")
    tipos = [t for t in args.tipos.split(",") if t in TIPOS]
    verdades = {m["id"]: json.loads((args.banco / "verdad" / f"{m['id']}.json").read_text("utf-8")) for m in paginas}
    if "verdad" in filas:
        registro = {}
        for v in verdades.values():
            vv = verdad_de_pagina(v, args.banco)
            if vv is not None:
                registro[str(Path(v["imagen"]).resolve())] = vv
        instalar_verdad(registro)
    ocr = Legere()
    try:
        for fila in filas:
            for m in paginas:
                v = verdades[m["id"]]
                if fila == "verdad" and verdad_de_pagina(v, args.banco) is None:
                    continue
                carpeta = args.salida / fila / m["id"]
                ESTADO["verdad"] = fila == "verdad"
                t0 = time.perf_counter()
                info = generar(ocr, Path(m["imagen"]), carpeta, tipos, args.reutilizar)
                previa = {}
                if (carpeta / "_info.json").is_file():
                    previa = json.loads((carpeta / "_info.json").read_text("utf-8"))
                previa.update(info)
                previa["repo_version"] = legereocr.__version__
                (carpeta / "_info.json").write_text(json.dumps(previa, ensure_ascii=False, indent=1), "utf-8")
                errores = [k for k, x in info.items() if isinstance(x, dict) and "error" in x]
                print(f"{fila:7s} {m['id']:34s} {time.perf_counter() - t0:6.1f}s errores={errores}", flush=True)
    finally:
        ocr.cerrar()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
