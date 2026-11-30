"""Resume una carpeta de ``verif_comparar.py``: disparos, identidad de las que no disparan y costo B/A (solo conteos y cifras).

    python -I -X utf8 benchmark/recibos/verif_resumen.py CARPETA [banco ...]

Costo = cociente de la suma de tiempos B/A en las páginas que NO dispararon (las dos primeras de cada banco se descartan:
arranque de modelos), más mediana de los cocientes por página y el p90. Para las que dispararon: confianza A/B y CER de
B contra A.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main() -> None:
    raiz = Path(sys.argv[1])
    bancos = sys.argv[2:] or sorted(p.name for p in raiz.iterdir() if p.is_dir())
    for b in bancos:
        rs = [json.loads(f.read_text(encoding="utf8")) for f in sorted((raiz / b).glob("*.json"))]
        err = sum("error" in r for r in rs)
        ok = [r for r in rs if "error" not in r]
        dis = [r for r in ok if r["directo"]]
        no = [r for r in ok if not r["directo"]][2:]
        nat = sum(r["orig"] == "nativo" for r in ok)
        idem = sum(r["identico"] for r in ok if not r["directo"])
        linea = f"{b}: {len(rs)} págs, error {err}, nativas {nat}, disparó {len(dis)}, no disparó e idénticas {idem}/{len(ok) - len(dis)}"
        if no:
            rat = [r["seg_b"] / max(r["seg_a"], 1e-9) for r in no]
            linea += (f"; B/A suma {sum(r['seg_b'] for r in no) / sum(r['seg_a'] for r in no):.3f}, mediana {statistics.median(rat):.3f}, "
                      f"p90 {sorted(rat)[int(0.9 * len(rat))]:.3f}")
        print(linea)
        for r in dis:
            print(f"    disparo: conf A {r['conf_a']:.3f} -> B {r['conf_b']:.3f}, chars {r['chars_a']} -> {r['chars_b']}, "
                  f"cer_ab {r['cer_ab']:.3f}, {r['alto']}x{r['ancho']}, t B/A {r['seg_b'] / max(r['seg_a'], 1e-9):.2f}")


if __name__ == "__main__":
    main()
