"""Regenera ``legereocr/_ingles_tipos.py`` (alias de campo en inglés de los tipos públicos) desde
``legereocr/_ingles.py`` y las anotaciones de los dataclass.

Uso: ``python scripts/generar_ingles_tipos.py``. Se corre al añadir un campo a un tipo público y a su
entrada en ``CAMPOS`` (el test ``test_api_ingles_completitud`` falla hasta que se haga).
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from legereocr._ingles import CAMPOS, DINAMICOS, METODOS_TIPOS  # noqa: E402

FUENTES = {"legereocr/tipos.py": "tipos", "legereocr/tablas/__init__.py": "tablas", "legereocr/lote.py": "lote"}
ORDEN = ["Palabra", "Linea", "Bloque", "Campo", "Formula", "Transformacion", "Pagina", "Documento",
         "ResultadoLote", "Celda", "Figura", "Tabla"]


def anotaciones() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """{clase: {campo: anotación}} y {clase: módulo}."""
    campos: dict[str, dict[str, str]] = {}
    modulo: dict[str, str] = {}
    for ruta, mod in FUENTES.items():
        arbol = ast.parse((RAIZ / ruta).read_text(encoding="utf8"))
        for nodo in arbol.body:
            if isinstance(nodo, ast.ClassDef) and nodo.name in CAMPOS:
                modulo[nodo.name] = mod
                campos[nodo.name] = {
                    n.target.id: ast.unparse(n.annotation) for n in nodo.body
                    if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    return campos, modulo


def main() -> None:
    campos, modulo = anotaciones()
    sal = ['"""Alias de campo en inglés de los tipos públicos (GENERADO por scripts/generar_ingles_tipos.py).',
           '',
           'Mixins SIN anotaciones de campo (una anotación los volvería campos del dataclass): solo ``property``',
           'con getter y setter que delegan en el campo español. ``fields()``, ``asdict()``, la igualdad,',
           'pickle y ``copy`` no cambian. NO editar a mano: la fuente es ``legereocr/_ingles.py``.',
           '"""',
           '',
           'from __future__ import annotations',
           '',
           'from typing import TYPE_CHECKING',
           '',
           'if TYPE_CHECKING:',
           '    from legereocr.lote import ResultadoLote  # noqa: F401',
           '    from legereocr.tablas import Celda, Figura, Tabla  # noqa: F401',
           '    from legereocr.tipos import (Bloque, Campo, Documento, Linea, Pagina, Palabra,  # noqa: F401',
           '                                 Transformacion)',
           '',
           '__all__ = [' + ", ".join(f'"_{c}En"' for c in ORDEN) + ']']
    for clase in ORDEN:
        sal += ['', '', f'class _{clase}En:', f'    """Nombres en inglés de ``{clase}``."""', '', '    __slots__ = ()']
        for es, en in CAMPOS[clase].items():
            ann = campos[clase].get(es)
            if ann is None:
                raise SystemExit(f"{clase}.{es} no está anotado en el código fuente")
            sal += ['', '    @property', f'    def {en}(self) -> {ann}:', f'        return self.{es}', '',
                    f'    @{en}.setter', f'    def {en}(self, valor: {ann}) -> None:',
                    f'        self.{es} = valor']
        for es, (en, ann) in DINAMICOS.get(clase, {}).items():
            sal += ['', '    @property', f'    def {en}(self) -> {ann}:', f'        return self.{es}  # type: ignore[attr-defined]', '',
                    f'    @{en}.setter', f'    def {en}(self, valor: {ann}) -> None:',
                    f'        self.{es} = valor  # type: ignore[attr-defined]']
        for es, en in METODOS_TIPOS.get(clase, {}).items():
            sal += ['', f'    def {en}(self) -> str:', f'        """Equivale a ``{es}()``."""',
                    f'        return self.{es}()']
    (RAIZ / "legereocr" / "_ingles_tipos.py").write_text("\n".join(sal) + "\n", encoding="utf8")
    print("ok", len(sal), "líneas")


if __name__ == "__main__":
    main()
