"""Cell-F1 del banco sintético (``benchmark/tablas/medir.py``, banco vigilado) con la estructura de TableFormer.

    TF_PYTHON=... DOCLING_ARTIFACTS_PATH=... python -I -X utf8 medir_sintetico_tf.py [--modo-tf fast|accurate] --salida r.json
Mismo OCR, mismas imágenes y mismo cruce que ``medir.py``; solo cambia quien da la rejilla (proceso aparte con torch).
Sin ``--modo-tf`` mide el módulo tal cual (equivale a ``medir.py``). Bajo ``benchmark/con_tope.py --gb 8``.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo-tf", choices=["fast", "accurate"], default=None)
    ap.add_argument("--salida", type=Path, default=None)
    a = ap.parse_args()
    import legereocr.tablas as mod_tablas
    cliente = None
    if a.modo_tf:
        from cliente_tf import EstructuraTableFormer
        cliente = EstructuraTableFormer(a.modo_tf)
        orig = mod_tablas.ExtractorTablas.__init__

        def _init(self, *args, **kw):
            orig(self, *args, **kw)
            self._estructura = cliente

        mod_tablas.ExtractorTablas.__init__ = _init
    import medir
    medir.medir(a.salida)
    if cliente is not None:
        print("llamadas TF", cliente.llamadas, "s en el modelo", round(cliente.segundos, 1))
        cliente.cerrar()


if __name__ == "__main__":
    main()
