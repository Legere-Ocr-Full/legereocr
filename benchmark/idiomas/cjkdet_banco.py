"""Banco de la tarea cjkdet: fuerte, fuerte0, media, palida4 (degradadas del banco de líneas fijas), limpio y XFUND zh/ja.

Reutiliza ``banco_ruido.json`` (fuerte/fuerte0/media), las páginas limpias y ``banco_xfund.json`` de ``cjkruido_*``; genera
``palida4`` con las mismas semillas. Parte AJUSTE/PRUEBA por página base (las 3 semillas de una base van juntas).

    python benchmark/idiomas/cjkdet_banco.py TRABAJO_CJKRUIDO TRABAJO_NUEVO
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cjkruido_datos as D


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    ruido = json.loads((src / "banco_ruido.json").read_text(encoding="utf-8"))
    limpias = json.loads((src / "limpias" / "banco.json").read_text(encoding="utf-8"))
    out = [dict(b) for b in ruido if b["cond"] in ("fuerte", "fuerte0", "media")]
    for p in limpias:
        img = cv2.imdecode(np.fromfile(p["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
        for s in D.SEMILLAS:
            ruta = dst / f"{p['id']}_palida4_{s}.png"
            cv2.imencode(".png", D.degradar(img, "palida4", s))[1].tofile(str(ruta))
            out.append({**p, "id": f"{p['id']}_palida4_{s}", "base": p["id"], "cond": "palida4", "semilla": s, "png": str(ruta)})
        out.append({**p, "base": p["id"], "cond": "limpio", "semilla": 0})
    bases = sorted({b["base"] for b in out if b["cond"] != "xfund"})
    parte = {b: ("ajuste" if i % 2 == 0 else "prueba") for i, b in enumerate(bases)}
    for b in out:
        b["parte"] = parte[b["base"]]
    for b in json.loads((src / "banco_xfund.json").read_text(encoding="utf-8")):
        b["parte"] = "prueba"
        out.append(b)
    (dst / "banco.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(Counter((b["cond"], b["parte"]) for b in out))

if __name__ == "__main__":
    main()
