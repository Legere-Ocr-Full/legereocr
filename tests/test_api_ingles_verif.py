"""Verificación independiente de la API en inglés de Python: alias de los atributos dinámicos de Pagina y mensajes."""
import pytest

from legereocr import Legere
from legereocr.tipos import Pagina, Transformacion


def _pagina():
    return Pagina(indice=0, ancho=10, alto=20, transformacion=Transformacion(), lineas=[])


def test_tables_alias_de_tablas_dinamico():
    p = _pagina()
    assert not hasattr(p, "tables") and not hasattr(p, "tablas")
    with pytest.raises(AttributeError):
        p.tables
    p.tablas = ["T"]
    assert p.tables == ["T"]
    p.tables = ["U"]
    assert p.tablas == ["U"]


@pytest.mark.parametrize("es,en", [("figuras", "figures"), ("regiones", "regions"), ("graficos", "charts")])
def test_otros_alias_dinamicos(es, en):
    p = _pagina()
    setattr(p, es, [1])
    assert getattr(p, en) == [1]
    setattr(p, en, [2])
    assert getattr(p, es) == [2]


def test_alias_dinamicos_no_entran_en_asdict():
    import dataclasses
    p = _pagina()
    p.tablas = ["T"]
    assert "tables" not in dataclasses.asdict(p) and "tablas" not in dataclasses.asdict(p)


def test_perfil_invalido_menciona_los_nombres_ingleses():
    with pytest.raises(ValueError, match="light, balanced, accurate"):
        Legere(profile="fast")


def test_docstring_del_constructor_no_nombra_fast():
    assert '"fast"' not in Legere.__init__.__doc__
