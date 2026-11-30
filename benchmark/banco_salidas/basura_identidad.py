"""Identidad del Word: en las paginas donde no se aparta nada, el .docx con y sin la regla debe ser igual (document.xml y medios).
Uso: python basura_identidad.py WORD.jsonl CARPETA_DOCX"""
import hashlib, json, sys, zipfile
from pathlib import Path


def firma(ruta):
    h = hashlib.sha256()
    with zipfile.ZipFile(ruta) as z:
        for n in sorted(z.namelist()):
            if n.startswith("docProps/"):
                continue                                  # fechas de creacion
            h.update(n.encode()); h.update(z.read(n))
    return h.hexdigest()


def main():
    wd = [json.loads(l) for l in Path(sys.argv[1]).read_text("utf8").splitlines() if l.strip()]
    car = Path(sys.argv[2]); iguales = distintas = 0; malas = []
    for w in wd:
        if w["mov"]:
            continue
        if firma(car / f"{w['id']}_0.docx") == firma(car / f"{w['id']}_1.docx"):
            iguales += 1
        else:
            distintas += 1; malas.append(w["id"])
    print(f"paginas sin apartados {iguales + distintas}: iguales {iguales}, distintas {distintas}", malas[:10])


if __name__ == "__main__":
    main()
