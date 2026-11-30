"""Lista de trabajo de XFUND (val) para los runners: [{clave,id,nivel,ruta,gt,palabras}].

XFUND (Microsoft, CC BY-NC-SA 4.0; https://github.com/doc-analysis/XFUND, release v1.0) son formularios
escaneados con verdad por palabra en 7 idiomas. Se usan los latinos (es, pt, fr, it, de), split `val`
(50 documentos por idioma). Los datos viven en una carpeta local de datos FUERA del repo; aqui solo se
lee. Uso:

  python -I benchmark/publico/preparar_xfund.py DIR_JSON DIR_IMAGENES SALIDA.json [--langs es pt ...] [--n N]

DIR_JSON tiene <lang>.val.json; DIR_IMAGENES los <lang>_val_<k>.jpg extraidos.
`gt` = palabras en el orden del archivo (no es orden de lectura garantizado: la metrica principal es
por bolsa de palabras, ver puntuar_xfund.py).
"""
import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_json", type=Path)
    ap.add_argument("dir_imgs", type=Path)
    ap.add_argument("salida", type=Path)
    ap.add_argument("--langs", nargs="+", default=["es", "pt", "fr", "it", "de"])
    ap.add_argument("--n", type=int, default=0, help="maximo de documentos por idioma (0 = todos)")
    a = ap.parse_args()
    trabajo = []
    for lang in a.langs:
        d = json.loads((a.dir_json / f"{lang}.val.json").read_text(encoding="utf-8"))
        docs = d["documents"][: a.n or None]
        for doc in docs:
            palabras = [w["text"] for seg in doc["document"] for w in seg["words"] if w["text"].strip()]
            ruta = a.dir_imgs / doc["img"]["fname"]
            if not ruta.exists():
                raise SystemExit(f"falta {ruta}")
            trabajo.append({"clave": f"{lang}__{doc['img']['fname']}",
                            "id": doc["img"]["fname"], "nivel": lang, "ruta": str(ruta),
                            "gt": " ".join(palabras), "palabras": palabras})
    a.salida.write_text(json.dumps(trabajo, ensure_ascii=False), encoding="utf-8")
    print(len(trabajo), "documentos;", sum(len(t["palabras"]) for t in trabajo), "palabras GT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
