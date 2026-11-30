"""Listas de trabajo del corpus GT fase 0 para los runners de la comparativa (formato de preparar_xfund.py).

  python -I benchmark/comparativa/preparar_muestra.py SALIDA.json [--paso 9 --max 20] [--reparto K --de N]

Sin opciones: las 172 imagenes. `--paso 9 --max 20`: la muestra de velocidad (1 de cada 9, 20 imagenes; la de
velocidad_vs_paddle.py). `--reparto K --de N`: solo las imagenes con indice % N == K (para N procesos).
"""
import argparse
import json
from pathlib import Path

CORPUS = Path(__file__).resolve().parents[1] / "fase0" / "corpus"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("salida", type=Path)
    ap.add_argument("--paso", type=int, default=1)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("--reparto", type=int, default=0)
    ap.add_argument("--de", type=int, default=1)
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    a = ap.parse_args()
    man = json.loads((a.corpus / "manifest.json").read_text(encoding="utf-8"))
    todas = []
    for it in man["items"]:
        for v in ("limpia", "leve", "media", "fuerte"):
            var = it["variantes"].get(v)
            if var:
                todas.append({"clave": f"{it['id']}__{v}", "id": it["id"], "nivel": v,
                              "ruta": str(a.corpus / var["archivo"]), "gt": it["gt"]})
    sel = todas[:: a.paso]
    if a.max:
        sel = sel[: a.max]
    sel = [t for i, t in enumerate(sel) if i % a.de == a.reparto]
    a.salida.write_text(json.dumps(sel, ensure_ascii=False), encoding="utf-8")
    print(len(sel), "imagenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
