"""La referencia docs/CONFIGURACION.md y las variables LEGERE_* del código no se desincronizan."""

import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
DOC = RAIZ / "docs" / "CONFIGURACION.md"
PATRON = re.compile(r"LEGERE_[A-Z0-9_]*")


def _variables(texto: str) -> set[str]:
    # el prefijo suelto («LEGERE_») no es una variable
    return {v for v in PATRON.findall(texto) if v != "LEGERE_"}


def _variables_codigo() -> set[str]:
    encontradas: set[str] = set()
    for ruta in (RAIZ / "legereocr").rglob("*.py"):
        encontradas |= _variables(ruta.read_text(encoding="utf-8"))
    return encontradas


def test_cada_variable_del_codigo_esta_documentada():
    documentadas = _variables(DOC.read_text(encoding="utf-8"))
    faltan = sorted(_variables_codigo() - documentadas)
    assert not faltan, f"variables sin documentar en docs/CONFIGURACION.md: {faltan}"


def test_cada_variable_documentada_existe_en_el_codigo():
    sobran = sorted(_variables(DOC.read_text(encoding="utf-8")) - _variables_codigo())
    assert not sobran, f"variables de docs/CONFIGURACION.md que el código no lee: {sobran}"
