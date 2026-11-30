"""El inventario ``docs/INVENTARIO.md`` se genera del código (``scripts/inventario.py``) y no se desincroniza."""

import importlib.util
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
INVENTARIO = RAIZ / "docs" / "INVENTARIO.md"
PATRON = re.compile(r"LEGERE_[A-Z0-9_]*")


def _cargar_script():
    spec = importlib.util.spec_from_file_location("inventario_script", RAIZ / "scripts" / "inventario.py")
    modulo = importlib.util.module_from_spec(spec)
    sys.modules["inventario_script"] = modulo
    spec.loader.exec_module(modulo)
    return modulo


def _variables(texto: str) -> set[str]:
    # el prefijo suelto («LEGERE_») no es una variable
    return {v for v in PATRON.findall(texto) if v != "LEGERE_"}


def test_inventario_al_dia():
    """Regenerar el inventario no da diferencias: si falla, correr ``python scripts/inventario.py``."""
    generado = _cargar_script().generar()
    actual = INVENTARIO.read_text(encoding="utf-8").replace("\r\n", "\n")
    assert actual == generado, "docs/INVENTARIO.md no está al día: ejecute `python scripts/inventario.py`"


def test_modo_comprobar_del_script_da_cero():
    assert _cargar_script().main(["--comprobar"]) == 0


def test_cada_variable_del_codigo_figura_en_el_inventario():
    en_codigo: set[str] = set()
    for ruta in (RAIZ / "legereocr").rglob("*.py"):
        en_codigo |= _variables(ruta.read_text(encoding="utf-8"))
    en_inventario = {m for m in re.findall(r"`(LEGERE_[A-Z0-9_]+)`", INVENTARIO.read_text(encoding="utf-8"))}
    faltan = sorted(en_codigo - en_inventario)
    assert not faltan, f"variables del código ausentes de docs/INVENTARIO.md: {faltan}"


def test_el_inventario_no_lleva_rutas_del_equipo():
    texto = INVENTARIO.read_text(encoding="utf-8")
    assert not re.search(r"\b[A-Za-z]:[\\/]", texto), "rutas absolutas en docs/INVENTARIO.md"


def test_el_inventario_trae_las_cuatro_listas():
    texto = INVENTARIO.read_text(encoding="utf-8")
    for titulo in ("## 1. Variables", "## 2. Comandos de la CLI", "## 3. API pública",
                   "## 4. Servicio HTTP, MCP, programas y extras"):
        assert titulo in texto, titulo
