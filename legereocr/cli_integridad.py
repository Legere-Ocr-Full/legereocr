"""Subcomandos de CLI de anclaje e integridad: ``legere ubicar``, ``legere verificar`` y ``--manifiesto``.

Vive aparte de ``cli.py`` para no engordarlo; ``cli.construir_parser`` solo llama a ``registrar`` y
``agregar_opciones_manifiesto``. Las importaciones de ``cli`` son perezosas (``cli`` importa este módulo).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _cli():
    from legereocr import cli
    return cli


def agregar_opciones_manifiesto(parser) -> None:
    """``--manifest [PATH]``, ``--manifest-paths`` y ``--manifest-key`` (``--manifiesto*``) en un subcomando que produce archivos."""
    from legereocr._ingles import opcion_cli
    opcion_cli(parser, "--manifiesto", nargs="?", const="auto", default=None, metavar="PATH",
               help="write the integrity manifest (sha256 of the original and of the output, models, "
                    "profile, date); without PATH: <output>.manifiesto.json. Checked with 'legere verify'")
    opcion_cli(parser, "--manifiesto-rutas", action="store_true",
               help="include absolute paths in the manifest (by default only file names)")
    opcion_cli(parser, "--manifiesto-clave", metavar="FILE", default=None,
               help="sign the manifest with HMAC-SHA256 using the key in this file (it is not printed)")


def exigir_manifiesto_viable(args, hay_salida: bool) -> None:
    if getattr(args, "manifiesto", None) is not None and not hay_salida:
        raise _cli().ErrorUso("--manifiesto necesita una salida en archivo (use --json SALIDA.json)")


def manifiesto_si_pedido(args, origen, salidas, parametros: dict | None = None) -> None:
    """Escribe el manifiesto de esta ejecución si se pidió ``--manifiesto``."""
    if getattr(args, "manifiesto", None) is None:
        return
    from legereocr import manifiesto
    from legereocr.api import Legere
    clave = manifiesto.leer_clave(args.manifiesto_clave) if getattr(args, "manifiesto_clave", None) else None
    destino = None if args.manifiesto == "auto" else args.manifiesto
    with Legere(perfil=args.perfil, modelos_dir=args.modelos) as ocr:
        ruta = manifiesto.manifiesto_para(ocr, origen, salidas, parametros=parametros, destino=destino,
                                          rutas_absolutas=getattr(args, "manifiesto_rutas", False), clave=clave)
    print(f"legere: manifiesto escrito en {ruta}", file=sys.stderr)


# ------------------------------------------------------------------ ubicar


def _cmd_ubicar(args) -> int:
    cli = _cli()
    from legereocr import anclaje
    if not args.valor and not args.extraccion:
        raise cli.ErrorUso("indique --valor VALOR (repetible) o --extraccion ARCHIVO.json")
    if not 0 < args.umbral <= 1:                       # antes de pagar el OCR; NaN también falla
        raise cli.ErrorUso(f"--umbral debe estar en (0, 1], no {args.umbral}")
    entrada = Path(args.ruta)
    if entrada.suffix.lower() == ".json":
        try:
            documento = anclaje.cargar_documento_json(entrada)
        except (OSError, ValueError) as exc:
            raise cli.ErrorUso(f"no se puede leer el documento JSON: {exc}") from exc
    else:
        documento = cli._analizar(args)
    indice = anclaje.indexar(documento)
    resultados: dict = {}
    if args.valor:
        for i, v in enumerate(args.valor):
            resultados[f"valor[{i}]" if len(args.valor) > 1 else "valor"] = anclaje.ubicar(
                indice, v, args.tipo, umbral=args.umbral)
    if args.extraccion:
        try:
            if args.extraccion == "-":
                datos = json.loads(sys.stdin.read())
            else:
                from legereocr import limites
                ruta = Path(args.extraccion)
                limites.verificar_bytes(ruta.stat().st_size, origen="extracción")
                datos = json.loads(ruta.read_text(encoding="utf-8"))
            lote = anclaje.ubicar_lote(indice, datos, umbral=args.umbral)
        except (OSError, ValueError) as exc:
            raise cli.ErrorUso(f"extracción inválida: {exc}") from exc
        resultados.update(lote.resultados)
    res = anclaje.ResultadoAnclaje(resultados)
    if args.resumen:
        for k, a in resultados.items():
            donde = ""
            if a.coincidencias:
                c = a.coincidencias[0]
                donde = f" pág {c.pagina + 1} línea {c.linea}" + (" (dudosa)" if c.dudosa else "")
            extra = " ambiguo" if a.ambiguo else ""
            print(f"{a.estado:<10} {a.puntaje:.2f} {k}{donde}{extra}")
        return cli.CODIGO_OK
    from legereocr._ingles import traducir_claves
    contenido = json.dumps(traducir_claves(res.a_dict(), getattr(args, "json_keys", "es")),
                           ensure_ascii=False, indent=1)
    if args.json and args.json != "-":
        destino = Path(args.json)
        cli._carpeta_de_salida_valida(destino, "--json")
        destino.write_text(contenido + "\n", encoding="utf-8", newline="\n")
        print(f"legere: anclaje escrito en {destino}", file=sys.stderr)
    else:
        print(contenido)
    return cli.CODIGO_OK


# ------------------------------------------------------------------ verificar


def _cmd_verificar(args) -> int:
    cli = _cli()
    from legereocr import manifiesto
    try:
        clave = manifiesto.leer_clave(args.clave) if args.clave else None
        v = manifiesto.verificar(args.manifiesto, base=args.base, origen=args.origen,
                                 modelos_dir=args.modelos, clave=clave)
    except (OSError, manifiesto.ManifiestoError) as exc:
        raise cli.ErrorUso(str(exc)) from exc
    if args.json:
        from legereocr._ingles import traducir_claves
        print(json.dumps(traducir_claves(v.a_dict(), getattr(args, "json_keys", "es")), ensure_ascii=False, indent=1))
    else:
        for i in v.items:
            det = f" ({i['detalle']})" if i["detalle"] else ""
            print(f"{i['estado']:<13} {i['rol']:<7} {i['nombre']}{det}")
        print(f"huella del manifiesto: {'ok' if v.huella_ok else 'NO COINCIDE'}; firma: {v.firma}")
        print("INTEGRO" if v.ok else "NO ÍNTEGRO")
    return cli.CODIGO_OK if v.ok else cli.CODIGO_PROCESO


def registrar(subcomandos, comunes, motor, seleccion) -> None:
    from legereocr._ingles import VALORES_TIPO_VALOR, opcion_claves_json, opcion_cli, subcomando_cli
    from legereocr.anclaje import TIPOS, UMBRAL_DEFECTO
    p = subcomando_cli(
        subcomandos, "ubicar", parents=[comunes, motor, seleccion],
        help="where a value is in the document (or that it is not): audits what an LLM said",
        description="Anchors values (text, number, date, code) in the document: page, line, box in px of the "
                    "corrected image and in pt of the PDF, OCR confidence; or 'ausente'. PATH may be a "
                    "PDF/image (OCR is run) or the JSON of 'legere ocr --json' (no OCR). Outputs JSON unless "
                    "--summary.")
    p.add_argument("ruta", metavar="PATH", help="PDF, image or canonical JSON of 'legere ocr --json'")
    opcion_cli(p, "--valor", action="append", metavar="VALUE", help="value to locate (repeatable)")
    opcion_cli(p, "--extraccion", metavar="FILE.json", default=None,
               help="extraction JSON key -> value (nesting allowed); '-' = stdin")
    opcion_cli(p, "--tipo", type=lambda v: VALORES_TIPO_VALOR.get(v, v), choices=TIPOS, default=None,
               metavar="{text,number,date,code}", help="type of --value (inferred by default); the Spanish "
               "names texto/numero/fecha/codigo are also accepted")
    opcion_cli(p, "--umbral", type=float, default=UMBRAL_DEFECTO, metavar="P",
               help="minimum score to not be 'ausente' (0.80)")
    p.add_argument("--json", metavar="OUTPUT.json", default=None, help="write the result to this file")
    opcion_claves_json(p)
    opcion_cli(p, "--resumen", action="store_true", help="brief table instead of the JSON")
    p.set_defaults(funcion=_cmd_ubicar)

    v = subcomando_cli(
        subcomandos, "verificar", parents=[comunes],
        help="verify an integrity manifest against the files on disk",
        description="Recomputes the sha256 of the original, of every output and of the models and compares "
                    "them with the manifest. Exit code 0 if everything matches, 1 if something is altered "
                    "or missing.")
    v.add_argument("manifiesto", metavar="MANIFEST", help=".manifiesto.json file")
    opcion_cli(v, "--base", metavar="DIR", default=None,
               help="folder of the outputs (default: that of the manifest)")
    opcion_cli(v, "--origen", metavar="PATH", default=None,
               help="path of the original if it is not next to the manifest")
    opcion_cli(v, "--modelos", metavar="DIR", default=None, help="models folder to re-verify them")
    opcion_cli(v, "--clave", metavar="FILE", default=None, help="HMAC key to check the signature")
    v.add_argument("--json", action="store_true", help="result as JSON")
    opcion_claves_json(v)
    v.set_defaults(funcion=_cmd_verificar)
