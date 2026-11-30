"""Lista de trabajo XFUND zh/ja (val, primeras N páginas) en el formato de ``cjkruido_e0`` (``--banco``).

    LEGERE_XFUND_CJK=<carpeta con zh.val.json, ja.val.json e imgs/> python benchmark/idiomas/cjkruido_xfund.py SALIDA.json [N]
La verdad es el texto de los segmentos en el orden del archivo; ``cond`` = ``xfund``.
"""
import json, os, sys
from pathlib import Path

base = Path(os.environ["LEGERE_XFUND_CJK"])
n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
out = []
for lang in ("zh", "ja"):
    d = json.loads((base / f"{lang}.val.json").read_text(encoding="utf-8"))
    for doc in d["documents"][:n]:
        f = doc["img"]["fname"]
        ruta = next((c for c in (base / "imgs" / f, *(base / "imgs").rglob(f)) if Path(c).exists()), None)
        gt = "".join(w["text"] for seg in doc["document"] for w in seg["words"])
        out.append({"id": f"{lang}__{f}", "iso": lang, "base": f"{lang}__{f}", "cond": "xfund", "png": str(ruta), "lineas": [gt]})
Path(sys.argv[1]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
print(len(out))
