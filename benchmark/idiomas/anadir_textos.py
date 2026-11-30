r"""Añade a ``textos.json`` los idiomas nuevos (oct-2026) desde XML locales de unicode-org/udhr.

    python -I -X utf8 benchmark\idiomas\anadir_textos.py CARPETA_UDHR_XML

Cada XML se descarga a mano (HTTPS, ``data/udhr/udhr_<cod>.xml``) a una carpeta local de datos.
Texto: título + preámbulo + artículos hasta pasar de ~450 caracteres, cortando en párrafo.
"""
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

NS = "{http://efele.net/udhr}"
# iso de Legere -> (código udhr, iso de la fuente de referencia para tomar la fuente tipográfica)
NUEVOS = {
    "oc": ("oci_1", "es"), "ro": ("ron_2006", "es"), "ms": ("mly_latn", "es"), "ku": ("kmr", "es"),
    "sr-latn": ("srp_latn", "es"), "kaa": ("kaa", "ru"), "sah": ("sah", "ru"), "tyv": ("tyv", "ru"),
    "kbd": ("kbd", "ru"), "ady": ("ady", "ru"), "mai": ("mai", "hi"), "bho": ("bho", "hi"),
    "mah": ("mah", "es"),
}


def texto(ruta: Path, minimo: int = 450) -> str:
    raiz = ET.parse(ruta).getroot()
    partes = [raiz.findtext(NS + "title") or ""]
    for p in raiz.iter(NS + "para"):
        if len(" ".join(partes)) >= minimo:
            break
        partes.append("".join(p.itertext()).strip())
    return re.sub(r"\s+", " ", " ".join(x for x in partes if x)).strip()


def main() -> int:
    carpeta = Path(sys.argv[1])
    ruta = Path(__file__).resolve().parent / "textos.json"
    t = json.loads(ruta.read_text(encoding="utf-8"))
    for iso, (cod, ref) in NUEVOS.items():
        t[iso] = {"udhr": cod, "fuente": t[ref]["fuente"], "texto": texto(carpeta / f"udhr_{cod}.xml")}
        print(iso, len(t[iso]["texto"]))
    ruta.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
