"""PaddleOCR (config 'servidor' o 'mejor') sobre los 13 casos de benchmark/validacion/casos13.

Mismo criterio de acierto que ``probar.py`` (``propiedades.cumple`` sobre la lectura unida por espacios).
Los recortes son REALES: solo se imprime PASA/FALLA por id, nunca la lectura.

  .venv-paddle\\Scripts\\python.exe benchmark\\fase0\\correr_paddle_casos.py [--config servidor|mejor|espejo]
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("FLAGS_use_mkldnn", "0")
AQUI = Path(__file__).resolve().parent
CASOS = AQUI.parent / "validacion" / "casos13"
sys.path.insert(0, str(CASOS))
sys.path.insert(0, str(AQUI))
from propiedades import cumple  # noqa: E402
import correr_paddle as cp      # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="v6", choices=sorted(cp.CONFIGS))
    a = ap.parse_args()
    cfg = cp.CONFIGS[a.config]
    ocr = cp.construir_ocr(cfg, mkldnn=os.environ.get("PP_MKLDNN") == "1")
    datos = json.loads((CASOS / "casos.json").read_text(encoding="utf-8"))
    pasan = 0
    resumen = {}
    for caso in datos["casos"]:
        ruta, tmp = cp.capar_lado_largo(str(CASOS / caso["archivo"]), cfg["cap_lado_px"])
        try:
            res = ocr.predict(ruta)
        finally:
            if tmp:
                os.unlink(ruta)
        lineas = []
        for pag in res or []:
            lineas += (pag.get("rec_texts") if isinstance(pag, dict) else []) or []
        lectura = " ".join(t for t in lineas if t)
        ok = bool(cumple(caso["esperado"], lectura))
        pasan += ok
        resumen[caso["id"]] = ok
        print(f"{'PASA ' if ok else 'FALLA'}  {caso['id']}", flush=True)
    print(f"\nPaddle {a.config}: {pasan}/{len(datos['casos'])} casos pasan.")
    print(json.dumps(resumen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
