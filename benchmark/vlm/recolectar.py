"""Recolecta lecturas crudas del VLM sobre páginas GT limpias para afinar la comparación sin volver a pagar el VLM.

    python benchmark/vlm/recolectar.py --url http://127.0.0.1:8460 --paginas 18 --max 10 \
        --salida benchmark/validacion/vlm/crudo.json

Guarda (gitignorado) por renglón consultado: texto del rec, respuesta cruda del VLM y segundos. Reanuda si existe.
"""
import argparse
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--modelos", default="modelos")
    ap.add_argument("--paginas", type=int, default=18)
    ap.add_argument("--max", type=int, default=10)
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    from legereocr import Legere, ingesta
    from legereocr.consenso import vlm as V
    legere = Legere(perfil=a.perfil, modelos_dir=a.modelos)
    cliente = V.ClienteVLM(a.url, timeout=300)
    corpus = RAIZ / "benchmark/fase0/corpus"
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    sal = Path(a.salida)
    out = json.loads(sal.read_text(encoding="utf-8")) if sal.exists() else {"paginas": {}}
    for item in manifest["items"][:a.paginas]:
        if item["id"] in out["paginas"]:
            continue
        ruta = corpus / item["variantes"]["limpia"]["archivo"]
        cruda = next(iter(ingesta.iterar_paginas(str(ruta))))
        pagina, img = legere._procesar_pagina(cruda, devolver_imagen=True)
        n = int(pagina.diagnostico.get("n_dudosas", 0) or 0)
        buenas = pagina.lineas[:len(pagina.lineas) - n]
        cand = []
        for i, ln in enumerate(buenas):
            c = V.campos_criticos(ln.texto or "")
            if c:
                cand.append((-V.prioridad(ln, c), i))
        cand.sort()
        regs = []
        for _, i in cand[:a.max]:
            png = V._recortar(img, buenas[i].caja)
            if png is None:
                continue
            t = time.perf_counter()
            try:
                crudo = cliente.leer(png)
            except V.ErrorVLM as e:
                crudo = None
                print("ERROR", e, flush=True)
            regs.append({"i": i, "rec": buenas[i].texto, "vlm_crudo": crudo, "s": round(time.perf_counter() - t, 1)})
        out["paginas"][item["id"]] = {"n_candidatos": len(cand), "regs": regs}
        print(item["id"], len(cand), len(regs), sum(r["s"] for r in regs), flush=True)
        sal.parent.mkdir(parents=True, exist_ok=True)
        sal.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
