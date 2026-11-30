"""Fuzzing de robustez de la ingesta (auditoría A2, entrada no confiable).

Muta bytes al azar de archivos VÁLIDOS y sintéticos (PNG, JPEG, TIFF, BMP, WebP y PDF) y
pasa cada mutante por la ingesta de Legere en un SUBPROCESO con tiempo máximo. Clasifica:

- ``aceptado``: se decodificó (imagen) o se rasterizaron todas sus páginas (PDF);
- ``rechazado``: excepción tipada (``IngestaError`` y sus hijas, como ``SeguridadError``);
- ``excepcion``: otra excepción de Python (no tipada: es un hallazgo menor);
- ``crash``: el proceso murió sin excepción de Python (código de salida anómalo);
- ``cuelgue``: pasó del tiempo máximo.

Los mutantes de ``crash``, ``cuelgue`` y ``excepcion`` se guardan en
``benchmark/seguridad/_torturas/fuzz/`` (gitignorado) para reproducirlos. Todo es sintético.

Uso (siempre bajo tope de memoria; el tope del job alcanza a cada hijo)::

    python -I benchmark/con_tope.py --gb 4 -- ^
        .venv/Scripts/python.exe -I benchmark/seguridad/fuzz/fuzz_entrada.py --n 600 --semilla 1 --minutos 25
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import sys
import tempfile
import time
import zlib
from collections import Counter
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
DIR_HALLAZGOS = RAIZ / "benchmark" / "seguridad" / "_torturas" / "fuzz"
VALORES_INTERESANTES = (0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF)


def _imagen_texto(ancho: int = 160, alto: int = 60):
    import numpy as np
    from PIL import Image, ImageDraw

    img = Image.new("L", (ancho, alto), 255)
    ImageDraw.Draw(img).text((6, 20), "CONTRATO 202600000926", fill=0)
    return img, np.asarray(img)


def semillas() -> dict[str, bytes]:
    """Archivos válidos y pequeños de cada formato admitido."""
    import pikepdf

    img, _ = _imagen_texto()
    salida = {}
    for nombre, formato, extra in (("png", "PNG", {}), ("jpg", "JPEG", {"quality": 80}),
                                   ("tif", "TIFF", {"compression": "tiff_lzw"}),
                                   ("bmp", "BMP", {}), ("webp", "WEBP", {"lossless": True})):
        buf = io.BytesIO()
        img.convert("RGB").save(buf, formato, **extra)
        salida[nombre] = buf.getvalue()

    contenido = (b"BT /F1 12 Tf 20 150 Td (CONTRATO 202600000926) Tj ET\n"
                 b"q 80 0 0 30 20 60 cm /Im0 Do Q\n0 0 m 100 100 l S\n")
    with pikepdf.new() as doc:
        doc.add_blank_page(page_size=(200, 200))
        pagina = doc.pages[0]
        fuente = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                    BaseFont=pikepdf.Name.Helvetica)
        crudo = bytes(range(256)) * 3
        imagen = pikepdf.Stream(doc, zlib.compress(crudo), Type=pikepdf.Name.XObject,
                                Subtype=pikepdf.Name.Image, Width=32, Height=24,
                                ColorSpace=pikepdf.Name.DeviceGray, BitsPerComponent=8,
                                Filter=pikepdf.Name.FlateDecode)
        pagina.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=fuente),
                                              XObject=pikepdf.Dictionary(Im0=imagen))
        flujo = pikepdf.Stream(doc, zlib.compress(contenido))
        flujo.Filter = pikepdf.Name.FlateDecode
        pagina.Contents = doc.make_indirect(flujo)
        buf = io.BytesIO()
        doc.save(buf, compress_streams=False, object_stream_mode=pikepdf.ObjectStreamMode.disable)
        salida["pdf"] = buf.getvalue()
    return salida


def mutar(datos: bytes, rnd: random.Random) -> bytes:
    """De 1 a 8 mutaciones; la mitad cae en los primeros 512 bytes (cabeceras)."""
    b = bytearray(datos)
    for _ in range(rnd.randint(1, 8)):
        if not b:
            b.extend(rnd.randbytes(8))
        tope = min(len(b), 512) if rnd.random() < 0.5 else len(b)
        i = rnd.randrange(tope)
        op = rnd.randrange(6)
        if op == 0:
            b[i] ^= 1 << rnd.randrange(8)
        elif op == 1:
            b[i] = rnd.choice(VALORES_INTERESANTES)
        elif op == 2:
            b[i:i] = rnd.randbytes(rnd.randint(1, 16))
        elif op == 3:
            del b[i:i + rnd.randint(1, 16)]
        elif op == 4:
            j = rnd.randrange(len(b))
            b[i:i] = b[j:j + rnd.randint(1, 64)]
        else:
            b[i:i + 4] = rnd.choice((b"\xff\xff\xff\x7f", b"\x00\x00\x00\x00", b"\x7f\xff\xff\xff",
                                     b"9999", b"-1 0"))
    return bytes(b)


def procesar_uno(ruta: str) -> int:
    """Modo hijo: 0 aceptado, 3 rechazo tipado, 4 excepción no tipada."""
    sys.path.insert(0, str(RAIZ))
    try:
        from legereocr.ingesta.pdf import IngestaError
        if ruta.endswith(".pdf"):
            from legereocr.ingesta.pdf import iterar_paginas_pdf
            for pagina in iterar_paginas_pdf(ruta, dpi=72):
                _ = pagina.imagen.shape
        else:
            from legereocr.ingesta.imagenes import leer_imagen_y_dpi
            leer_imagen_y_dpi(ruta)
    except IngestaError:
        return 3
    except Exception as e:  # noqa: BLE001 - se clasifica, no se oculta
        print(f"{type(e).__name__}: {str(e)[:160]}", file=sys.stderr)
        return 4
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=300, help="mutantes por formato")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--salida", type=Path, default=None, help="JSON con el resumen")
    ap.add_argument("--minutos", type=float, default=0.0,
                    help="presupuesto de tiempo (0 = sin tope); el resumen se escribe cada 20 mutantes")
    ap.add_argument("--uno", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.uno:
        return procesar_uno(args.uno)

    rnd = random.Random(args.semilla)
    conteo: Counter = Counter()
    tiempos: dict[str, list[float]] = {}
    hallazgos = []
    inicio = time.monotonic()
    hechos = 0

    def resumen() -> dict:
        return {
            "semilla": args.semilla, "n_por_formato": args.n, "timeout_s": args.timeout,
            "minutos": round((time.monotonic() - inicio) / 60, 1), "mutantes": hechos,
            "conteo": {f"{e}/{c}": v for (e, c), v in sorted(conteo.items())},
            "t_max_s": {e: round(max(v), 2) for e, v in tiempos.items()},
            "t_p50_s": {e: round(sorted(v)[len(v) // 2], 2) for e, v in tiempos.items()},
            "hallazgos": hallazgos,
        }

    def escribir() -> None:
        if args.salida:
            args.salida.write_text(json.dumps(resumen(), ensure_ascii=False, indent=1), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="legere_fuzz_") as tmp:
        bases = semillas()
        for ext, base in bases.items():
            control = Path(tmp) / f"semilla.{ext}"
            control.write_bytes(base)
            r = subprocess.run([sys.executable, "-I", __file__, "--uno", str(control)],
                               capture_output=True, text=True, timeout=args.timeout)
            conteo[(ext, "semilla_aceptada" if r.returncode == 0 else "SEMILLA_RECHAZADA")] += 1
        # los formatos se turnan: con presupuesto de tiempo, todos reciben mutantes
        for k, ext in ((k, e) for k in range(args.n) for e in bases):
            if args.minutos and time.monotonic() - inicio > 60 * args.minutos:
                break
            base = bases[ext]
            mutante = mutar(base, rnd)
            ruta = Path(tmp) / f"m_{k}.{ext}"
            ruta.write_bytes(mutante)
            t0 = time.perf_counter()
            try:
                r = subprocess.run([sys.executable, "-I", __file__, "--uno", str(ruta)],
                                   capture_output=True, text=True, timeout=args.timeout)
                clase = {0: "aceptado", 3: "rechazado", 4: "excepcion"}.get(r.returncode, "crash")
                detalle = (r.stderr or "").strip().splitlines()[-1:] if clase != "aceptado" else []
            except subprocess.TimeoutExpired:
                clase, detalle = "cuelgue", []
            dt = time.perf_counter() - t0
            conteo[(ext, clase)] += 1
            tiempos.setdefault(ext, []).append(dt)
            if clase in ("excepcion", "crash", "cuelgue"):
                DIR_HALLAZGOS.mkdir(parents=True, exist_ok=True)
                destino = DIR_HALLAZGOS / f"{clase}_{args.semilla}_{ext}_{k}.{ext}"
                destino.write_bytes(mutante)
                hallazgos.append({"archivo": destino.name, "clase": clase,
                                  "codigo": None if clase == "cuelgue" else r.returncode,
                                  "detalle": detalle[0][:200] if detalle else ""})
            hechos += 1
            if hechos % 20 == 0:
                escribir()
    escribir()
    fin = resumen()
    print(json.dumps({k: fin[k] for k in ("minutos", "mutantes", "conteo", "t_max_s")},
                     ensure_ascii=False))
    print(f"hallazgos: {len(hallazgos)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
