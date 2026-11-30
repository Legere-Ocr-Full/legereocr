"""``python -m legereocr.servicio``: arranca el servicio HTTP."""

from __future__ import annotations

import argparse
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    from legereocr.servicio.config import ConfigError, Configuracion

    p = argparse.ArgumentParser(prog="legere-servicio", description="LegereOCR as an HTTP service with a queue.")
    from legereocr._ingles import nombre_perfil_es, opcion_cli
    p.add_argument("--host", help="listen address (default 127.0.0.1; outside loopback it requires a token)")
    opcion_cli(p, "--puerto", type=int, metavar="PORT", help="listen port")
    opcion_cli(p, "--trabajadores", type=int, metavar="N", help="processes with loaded models")
    opcion_cli(p, "--cola", type=int, metavar="N",
               help="waiting jobs admitted besides the running ones")
    opcion_cli(p, "--plazo", type=int, metavar="SECONDS", help="execution seconds per job")
    opcion_cli(p, "--perfil", type=nombre_perfil_es, metavar="{auto,light,balanced,accurate}",
               help="auto|light|balanced|accurate (or minimo|equilibrado|maximo)")
    opcion_cli(p, "--modelos", metavar="DIR", help="folder with the ONNX models")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, stream=sys.stderr,
                        format="%(asctime)s legere-servicio %(levelname)s %(message)s")
    try:
        cfg = Configuracion.desde_entorno(host=args.host, puerto=args.puerto, trabajadores=args.trabajadores,
                                          cola=args.cola, plazo=args.plazo, perfil=args.perfil,
                                          modelos=args.modelos)
    except ConfigError as exc:
        print(f"legere-servicio: {exc}", file=sys.stderr)
        return 2
    try:
        from legereocr.servicio.app import servir
    except ImportError as exc:
        print(f"legere-servicio: falta el extra [servicio] ({exc.name}); pip install starlette uvicorn",
              file=sys.stderr)
        return 2
    servir(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
