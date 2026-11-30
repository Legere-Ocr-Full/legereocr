"""Tamano instalado (MB) de una distribucion y de TODAS sus dependencias transitivas, en el venv del interprete.

  <venv>/python -I benchmark/comparativa/tamano_instalado.py paddleocr [otra_dist ...] [--sin NOMBRE ...]

Suma los archivos listados en el RECORD de cada distribucion (lo que pip instalo, sin cache ni pyc de usuario).
Para una instalacion editable (legereocr), el propio paquete se cuenta aparte con --codigo RUTA.
Sin distribuciones: todo el venv. Imprime JSON: total_mb, n_dists y las 8 distribuciones mas pesadas.
"""
import argparse
import json
import re
from importlib import metadata
from pathlib import Path


def nombre(req: str) -> str | None:
    if "extra ==" in req or "extra==" in req:
        return None
    m = re.match(r"[A-Za-z0-9_.\-]+", req)
    return re.sub(r"[-_.]+", "-", m.group(0)).lower() if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dists", nargs="*", help="vacio = TODAS las distribuciones del venv (menos pip/psutil/setuptools)")
    ap.add_argument("--sin", nargs="*", default=[])
    ap.add_argument("--codigo", type=Path, default=None, help="carpeta del paquete editable a sumar")
    a = ap.parse_args()
    norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()  # noqa: E731
    visto: dict[str, float] = {}
    cola = [norm(d) for d in a.dists]
    if not cola:
        cola = [norm(d.metadata["Name"]) for d in metadata.distributions()]
        a.sin = [*a.sin, "pip", "psutil", "setuptools", "wheel"]
    excl = {norm(x) for x in a.sin}
    while cola:
        n = cola.pop()
        if n in visto or n in excl:
            continue
        try:
            d = metadata.distribution(n)
        except metadata.PackageNotFoundError:
            visto[n] = 0.0
            continue
        total = 0
        for f in d.files or []:
            p = Path(d.locate_file(f))
            try:
                if p.is_file() and not str(f).endswith(".pyc"):
                    total += p.stat().st_size
            except OSError:
                pass
        visto[n] = total / 2**20
        for r in d.requires or []:
            q = nombre(r)
            if q:
                cola.append(q)
    extra = 0.0
    if a.codigo:
        extra = sum(f.stat().st_size for f in a.codigo.rglob("*") if f.is_file() and f.suffix != ".pyc") / 2**20
    pesadas = sorted(visto.items(), key=lambda kv: -kv[1])[:8]
    print(json.dumps({"total_mb": round(sum(visto.values()) + extra, 1), "codigo_propio_mb": round(extra, 1),
                      "n_dists": len(visto), "mas_pesadas": [(k, round(v, 1)) for k, v in pesadas]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
