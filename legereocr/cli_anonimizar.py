"""Subcomando ``legere anonimizar``: quema datos personales y verifica que no quede residuo.

Vive aparte de ``cli.py``; ``cli.construir_parser`` solo llama a ``registrar``. Los valores jamás se imprimen:
la consola y el informe llevan índices y conteos. Pasar valores por ``--valor`` los deja en el historial de la
shell y en la lista de procesos: para datos reales, ``--valores ARCHIVO`` (o ``-`` = stdin).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _cli():
    from legereocr import cli
    return cli


def _leer(ruta: str) -> str:
    from legereocr import limites
    if ruta == "-":
        return sys.stdin.read()
    p = Path(ruta)
    limites.verificar_bytes(p.stat().st_size, origen="archivo de valores")
    return p.read_text(encoding="utf-8-sig")


def _valores_de(ruta: str) -> list[str]:
    """JSON (lista, o extracción clave → valor anidada) o texto plano (un valor por línea)."""
    from legereocr import anclaje
    contenido = _leer(ruta)
    try:
        datos = json.loads(contenido)
    except ValueError:
        return [v.strip() for v in contenido.splitlines() if v.strip()]
    if isinstance(datos, list):
        return [str(v) for v in datos if isinstance(v, (str, int, float)) and str(v).strip()]
    if isinstance(datos, dict):
        return [str(v) for _, v in anclaje.aplanar_extraccion(datos) if isinstance(v, (str, int, float))]
    return [str(datos)]


def _claves(datos, args):
    from legereocr._ingles import traducir_claves
    return traducir_claves(datos, getattr(args, "json_keys", "es"))


def _anclajes_de(ruta: str) -> list:
    from legereocr._ingles import claves_a_espanol_json
    datos = claves_a_espanol_json(json.loads(_leer(ruta)))     # acepta la salida de 'locate --json-keys en'
    if isinstance(datos, dict) and isinstance(datos.get("resultados"), dict):
        return list(datos["resultados"].values())         # legere ubicar --extraccion
    if isinstance(datos, dict):
        return [datos]
    if isinstance(datos, list):
        return [d for d in datos if isinstance(d, dict)]
    return []


def _caja(texto: str) -> tuple[int, tuple[float, ...]]:
    cli = _cli()
    partes = texto.replace(";", ",").split(",")
    try:
        pagina, *coords = int(partes[0]), *(float(v) for v in partes[1:])
    except ValueError as exc:
        raise cli.ErrorUso("--caja espera PAG,x0,y0,x1,y1 (página desde 1, px de la imagen corregida)") from exc
    if len(coords) != 4 or pagina < 1:
        raise cli.ErrorUso("--caja espera PAG,x0,y0,x1,y1 (página desde 1, px de la imagen corregida)")
    return pagina - 1, tuple(coords)


def _escribir(ruta: str, contenido: str) -> None:
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    Path(ruta).write_text(contenido, encoding="utf-8")


def _cmd_anonimizar(args) -> int:
    cli = _cli()
    from legereocr import anclaje
    from legereocr import anonimizar as anon

    valores = list(args.valor or [])
    if args.valores:
        valores += _valores_de(args.valores)
    anclajes = _anclajes_de(args.anclajes) if args.anclajes else []
    cajas = [_caja(c) for c in args.caja or []]
    if not (valores or anclajes or cajas or args.detector):
        raise cli.ErrorUso("indique qué ocultar: --valor/--valores, --anclajes, --caja o --detector")
    if not (args.salida or args.json or args.texto):
        raise cli.ErrorUso("indique al menos una salida: -o SALIDA.pdf, --json o --texto")
    documento = None
    if args.documento:
        if args.modo == "presentable":
            raise cli.ErrorUso("--documento solo con --modo fiel (presentable necesita las imágenes corregidas)")
        try:
            documento = anclaje.cargar_documento_json(args.documento)
        except (OSError, ValueError) as exc:
            raise cli.ErrorUso(f"no se puede leer el documento JSON: {type(exc).__name__}") from exc
    relleno = (255, 255, 255) if args.relleno == "blanco" else (0, 0, 0)
    ocr = cli._crear_legere(args)
    informe = None
    try:
        res = ocr.anonimizar(args.ruta, args.salida, valores=valores, anclajes=anclajes, cajas=cajas,
                             detectores=args.detector or (), modo=args.modo, mrc_lite=args.mrc, pdfa=args.pdfa,
                             documento=documento, password=args.password, reocr=not args.sin_reocr,
                             exigir_verificacion=not args.conservar_fallida, dpi=args.dpi, relleno=relleno)
        informe = res.informe
    except anon.AnonimizacionError as exc:
        if args.informe:
            _escribir(args.informe, json.dumps(_claves(exc.informe, args), ensure_ascii=False, indent=2))
        print(f"legere: {exc}", file=sys.stderr)
        for r in exc.informe.get("verificacion", {}).get("residuos", [])[:20]:
            print(f"  residuo {r['tipo']} (página {r['pagina']}): {r['detalle']}", file=sys.stderr)
        return 1
    finally:
        ocr.cerrar()
    if args.json:
        _escribir(args.json, json.dumps(_claves(cli._documento_json(res.documento), args), ensure_ascii=False, indent=2))
    if args.texto:
        _escribir(args.texto, anon.texto_plano(res.documento))
    if args.informe:
        _escribir(args.informe, json.dumps(_claves(informe, args), ensure_ascii=False, indent=2))
    v = informe["verificacion"]
    print(f"zonas quemadas: {informe['zonas']} en {informe['paginas_afectadas']} páginas; "
          f"palabras retiradas: {informe.get('palabras_retiradas', 0)}; "
          f"valores no ubicados: {len(informe['valores_no_ubicados'])}", file=sys.stderr)
    print("verificación: " + ", ".join(f"{k}={e}" for k, e in v["comprobaciones"].items())
          + (" — SIN residuos" if v["ok"] else f" — {len(v['residuos'])} RESIDUOS"), file=sys.stderr)
    return 0 if v["ok"] else 1


def registrar(subcomandos, comunes, motor) -> None:
    from legereocr._ingles import (VALORES_DETECTOR, VALORES_RELLENO, modo_es, opcion_claves_json, opcion_cli,
                                   subcomando_cli)
    from legereocr.anonimizar import DETECTORES
    p = subcomando_cli(
        subcomandos, "anonimizar", parents=[comunes, motor],
        help="burn personal data into a PDF/image (pixels, not a rectangle on top) and verify residues",
        description="Rebuilds the document as a NEW PDF: the zones are burned into the pixels, their text "
                    "leaves the invisible layer and the JSON, and nothing from the original is copied "
                    "(metadata, annotations, attachments, forms, JavaScript, thumbnails, revisions). "
                    "Then it verifies the output (extracted text, structure, pixels and re-OCR). Exit "
                    "code 1 if residues remain (and the output is not published). Values are never printed.")
    p.add_argument("ruta", metavar="PATH", help="source PDF or image")
    opcion_cli(p, "--salida", "-o", metavar="OUTPUT.pdf", default=None, help="anonymized PDF")
    opcion_cli(p, "--valor", action="append", metavar="VALUE",
               help="value to hide (repeatable; it stays in the shell history: prefer --values)")
    opcion_cli(p, "--valores", metavar="FILE", default=None,
               help="values to hide: JSON (list or extraction) or text, one per line; '-' = stdin")
    opcion_cli(p, "--anclajes", metavar="FILE.json", default=None, help="JSON output of 'legere locate'")
    opcion_cli(p, "--caja", action="append", metavar="PAGE,x0,y0,x1,y1",
               help="explicit zone in px of the corrected image (page from 1; repeatable)")
    opcion_cli(p, "--detector", action="append", metavar="NAME",
               type=lambda v: VALORES_DETECTOR.get(v, v),
               help=f"opt-in detector (repeatable): {', '.join(DETECTORES)}, 'all' ('todos') or one from the domain")
    opcion_cli(p, "--documento", metavar="DOC.json", default=None,
               help="JSON of 'legere ocr --json' of the same source: avoids repeating the OCR (faithful mode only)")
    opcion_cli(p, "--modo", type=modo_es, choices=("fiel", "presentable"), default="fiel",
               metavar="{faithful,presentable}",
               help="faithful (fiel): original geometry re-rasterized; presentable: corrected image")
    p.add_argument("--mrc", action="store_true", help="MRC-lite (presentable only)")
    p.add_argument("--pdfa", action="store_true", help="mark as PDF/A-2B")
    p.add_argument("--dpi", type=float, default=None, help="DPI of the re-render in faithful mode (default: the OCR one)")
    opcion_cli(p, "--relleno", type=lambda v: VALORES_RELLENO.get(v, v), choices=("negro", "blanco"),
               default="negro", metavar="{black,white}", help="color of the burned zones")
    p.add_argument("--json", metavar="OUTPUT.json", default=None, help="anonymized document as JSON")
    opcion_claves_json(p)
    opcion_cli(p, "--texto", metavar="OUTPUT.txt", default=None, help="anonymized text (for an LLM)")
    opcion_cli(p, "--informe", metavar="REPORT.json", default=None, help="anonymization report (no values)")
    opcion_cli(p, "--sin-reocr", action="store_true",
               help="no re-OCR of the output during verification (faster)")
    opcion_cli(p, "--conservar-fallida", action="store_true",
               help="publish the output even if verification finds residues (exit code 1 anyway)")
    p.set_defaults(funcion=_cmd_anonimizar)
