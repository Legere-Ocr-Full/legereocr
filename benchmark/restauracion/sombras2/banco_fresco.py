r"""Banco FRESCO de sombras (PRUEBA de sombras2): mismas familias que ``sombras/banco_sombras.py`` pero con semillas nuevas (91000+)
y paginas del GT que no estan ni en AJUSTE ni en PRUEBA de la serie anterior. Se mira UNA vez.
Uso: python -I -X utf8 banco_fresco.py --salida DIR [--reps 2]      (LEGERE_CORPUS_GT = corpus del repo principal)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "sombras"))
import banco_sombras as B  # noqa: E402

PAGINAS = ["gt_003", "gt_007", "gt_011", "gt_015", "gt_024", "gt_036"]
SEMILLA = 91000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    man = {i["id"]: i for i in json.loads((B.CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    banco = []
    for ip, pid in enumerate(PAGINAS):
        gris = cv2.imdecode(np.fromfile(str(B.CORPUS / man[pid]["variantes"]["limpia"]["archivo"]), np.uint8),
                            cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        for ic, cond in enumerate(B.CONDICIONES):
            for rep in range(a.reps):
                rng = np.random.default_rng(SEMILLA + rep * 1000 + ip * 100 + ic)
                out, sombra, info = B.degradar(gris, cond, rng)
                d = a.salida / cond
                d.mkdir(parents=True, exist_ok=True)
                nom = f"{pid}_{rep}"
                cv2.imencode(".png", out)[1].tofile(str(d / f"{nom}.png"))
                if sombra is not None:
                    cv2.imencode(".png", np.clip(sombra * 255, 0, 255).astype(np.uint8))[1].tofile(str(d / f"{nom}_sombra.png"))
                banco.append({"id": f"{nom}__{cond}", "cond": cond, "conjunto": "fresca", "base": pid, "img": str(d / f"{nom}.png"),
                              "gt": str(B.CORPUS / man[pid]["gt"]), "info": {k: round(float(v), 3) for k, v in info.items()}})
    (a.salida / "banco.json").write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imagenes")


if __name__ == "__main__":
    main()
