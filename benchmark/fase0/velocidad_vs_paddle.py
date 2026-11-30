"""s/pag de Legere o PaddleOCR sobre una muestra fija de 20 imagenes del corpus fase 0 (1 de cada ~9).

  python benchmark/fase0/velocidad_vs_paddle.py legere --perfil maximo [--modelos RUTA]
  <venv-paddle>/python benchmark/fase0/velocidad_vs_paddle.py paddle --config servidor [--dir-corpus RUTA]

Calienta con 2 pasadas sobre la 1a imagen (no cuentan), mide wall por imagen, imprime media/mediana y la
carga del sistema. Solo cifras (sin texto).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))


def muestra(dir_corpus: Path) -> list[Path]:
    man = json.loads((dir_corpus / "manifest.json").read_text(encoding="utf-8"))
    todas = []
    for it in man["items"]:
        for v in ("limpia", "leve", "media", "fuerte"):
            if v in it["variantes"]:
                todas.append(dir_corpus / it["variantes"][v]["archivo"])
    return todas[::9][:20]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("motor", choices=["legere", "paddle"])
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--modelos", default=None)
    ap.add_argument("--config", default="servidor")
    ap.add_argument("--dir-corpus", type=Path, default=AQUI / "corpus")
    a = ap.parse_args()
    imgs = muestra(a.dir_corpus)
    tiempos = []
    if a.motor == "legere":
        for k in [k for k in os.environ if k.startswith("LEGERE_")]:
            del os.environ[k]
        from legereocr import Legere
        import legereocr
        print("paquete:", Path(legereocr.__file__).parent)
        lg = Legere(perfil=a.perfil, modelos_dir=a.modelos) if a.modelos else Legere(perfil=a.perfil)
        for _ in range(2):
            lg.analizar(imgs[0])
        for p in imgs:
            t = time.perf_counter()
            lg.analizar(p)
            tiempos.append(time.perf_counter() - t)
    else:
        os.environ.setdefault("FLAGS_use_mkldnn", "0")
        import correr_paddle as cp
        cfg = cp.CONFIGS[a.config]
        ocr = cp.construir_ocr(cfg, mkldnn=os.environ.get("PP_MKLDNN") == "1")
        for _ in range(2):
            ocr.predict(str(imgs[0]))
        for p in imgs:
            ruta, tmp = cp.capar_lado_largo(str(p), cfg["cap_lado_px"])
            t = time.perf_counter()
            ocr.predict(ruta)
            tiempos.append(time.perf_counter() - t)
            if tmp:
                os.unlink(ruta)
    print(json.dumps({"motor": a.motor, "perfil_o_config": a.perfil if a.motor == "legere" else a.config,
                      "n": len(tiempos), "media_s": round(statistics.fmean(tiempos), 3),
                      "mediana_s": round(statistics.median(tiempos), 3),
                      "min_s": round(min(tiempos), 3), "max_s": round(max(tiempos), 3),
                      "mkldnn": os.environ.get("PP_MKLDNN") == "1" if a.motor == "paddle" else None}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
