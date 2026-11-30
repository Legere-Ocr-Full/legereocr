"""Genera ``legereocr/salidas/_afm_times.py`` (anchos AFM de Times en sus cuatro estilos) desde los AFM que
trae matplotlib (Adobe Core 14, (c) 1985-1990 Adobe Systems Incorporated; aviso y condiciones en
``licencias/Adobe-AFM.txt``). Solo se corre al regenerar la tabla."""
from __future__ import annotations

import os
import unicodedata
from pathlib import Path

import matplotlib
from matplotlib._afm import AFM

ARCHIVOS = {"R": "ptmr8a.afm", "B": "ptmb8a.afm", "I": "ptmri8a.afm", "BI": "ptmbi8a.afm"}
ACENTOS = {"ACUTE": "acute", "GRAVE": "grave", "CIRCUMFLEX": "circumflex", "DIAERESIS": "dieresis",
           "TILDE": "tilde", "CEDILLA": "cedilla", "RING ABOVE": "ring"}
ESPECIALES = {"°": "degree", "º": "ordmasculine", "ª": "ordfeminine", "¿": "questiondown", "¡": "exclamdown",
              "€": "Euro", "–": "endash", "—": "emdash", "·": "periodcentered", "“": "quotedblleft",
              "”": "quotedblright", "‘": "quoteleft", "’": "quoteright", "•": "bullet", "§": "section",
              "©": "copyright", "®": "registered", "±": "plusminus", "×": "multiply", "÷": "divide",
              "£": "sterling", "¥": "yen", "¢": "cent", "«": "guillemotleft", "»": "guillemotright",
              "…": "ellipsis", "µ": "mu", "¶": "paragraph", "ß": "germandbls"}


def nombre(c: str) -> str | None:
    if c in ESPECIALES:
        return ESPECIALES[c]
    try:
        n = unicodedata.name(c)
    except ValueError:
        return None
    if not n.startswith("LATIN"):
        return None
    partes = n.split(" WITH ")
    if len(partes) != 2 or partes[1] not in ACENTOS:
        return None
    letra = partes[0].split()[-1]
    letra = letra.lower() if "SMALL" in partes[0] else letra.upper()
    return letra + ACENTOS[partes[1]]


def main() -> None:
    base = Path(matplotlib.get_data_path()) / "fonts" / "afm"
    extras_c = [chr(o) for o in range(160, 256)] + list(ESPECIALES)
    salida = ['"""Anchos AFM (milésimas de em) de Times-Roman/Bold/Italic/BoldItalic: ASCII 32..126 y latín frecuente.',
              'GENERADO por ``scripts/generar_afm_tipografia.py``; no editar a mano."""', "",
              "TIMES_ASCII = {"]
    por_estilo = {}
    for est, arch in ARCHIVOS.items():
        with open(base / arch, "rb") as fh:
            afm = AFM(fh)
        asc = [int(afm.get_width_char(o)) for o in range(32, 127)]
        ext = {}
        for c in extras_c:
            nom = nombre(c)
            if nom:
                try:
                    ext[c] = int(afm.get_width_from_char_name(nom))
                except KeyError:
                    pass
        por_estilo[est] = (asc, ext)
    for est, (asc, _) in por_estilo.items():
        salida.append(f'    "{est}": {asc!r},')
    salida.append("}")
    salida.append("TIMES_EXTRA = {")
    for est, (_, ext) in por_estilo.items():
        salida.append(f'    "{est}": {ext!r},')
    salida.append("}")
    destino = Path(__file__).resolve().parents[1] / "legereocr" / "salidas" / "_afm_times.py"
    destino.write_text("\n".join(salida) + "\n", encoding="utf-8")
    print("ok", destino.name, {e: len(v[1]) for e, v in por_estilo.items()})


if __name__ == "__main__":
    main()
