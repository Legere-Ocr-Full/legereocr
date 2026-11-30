"""Completitud de la API en inglés, por introspección.

Si añades un método, un parámetro o un campo público y este test falla: mapea el nombre en
``legereocr/_ingles.py`` (y, para campos, corre ``python scripts/generar_ingles_tipos.py``).
"""

from __future__ import annotations

import dataclasses
import inspect

import pytest

import legereocr
import legereocr.lote as lote
import legereocr.salidas as salidas
import legereocr.tablas as tablas
import legereocr.tipos as tipos
from legereocr import _ingles as T
from legereocr.api import Legere, _LegereNucleo
from legereocr.perfiles import Perfil

TIPOS = {c.__name__: c for c in (tipos.Palabra, tipos.Linea, tipos.Bloque, tipos.Campo, tipos.Formula,
                                 tipos.Transformacion, tipos.Pagina, tipos.Documento, lote.ResultadoLote,
                                 tablas.Celda, tablas.Figura, tablas.Tabla)}
# Nombres de método/propiedad de los tipos que ya son inglés (o neutros) y no necesitan alias.
NEUTROS_TIPOS = {"html", "markdown", "csv", "ok"}


def _publicos_nucleo() -> list[str]:
    return sorted(n for n in vars(_LegereNucleo) if not n.startswith("_")) + ["__enter__", "__exit__"]


def _metodos_con_firma() -> list[str]:
    salida = []
    for n in _publicos_nucleo():
        v = vars(_LegereNucleo)[n]
        if isinstance(v, (staticmethod, classmethod)) or inspect.isfunction(v):
            salida.append(n)
    return salida


def _inyectiva(tabla: dict[str, str]) -> bool:
    return len(set(tabla.values())) == len(tabla)


def test_tablas_inyectivas():
    for nombre in ("CLASES", "EXCEPCIONES", "METODOS", "PARAMETROS", "OVERRIDES", "PERFILES", "SALIDAS"):
        assert _inyectiva(getattr(T, nombre)), f"{nombre} no es inyectiva"
    for clase, tabla in T.CAMPOS.items():
        assert _inyectiva(tabla), clase
    # cada nombre español de campo se traduce igual en todos los tipos (mapa plano consistente)
    plano: dict[str, str] = {}
    for tabla in T.CAMPOS.values():
        for es, en in tabla.items():
            assert plano.setdefault(es, en) == en, f"{es!r} se traduce distinto en dos tipos"


@pytest.mark.parametrize("nombre", _publicos_nucleo())
def test_todo_metodo_publico_de_legere_tiene_nombre_en_ingles(nombre):
    assert nombre in T.METODOS, f"{nombre!r} no está en METODOS: mapéalo en legereocr/_ingles.py"
    en = T.METODOS[nombre]
    assert hasattr(Legere, en), f"Legere.{en} no existe"
    if en != nombre:
        assert nombre in vars(_LegereNucleo)                               # el español sigue ahí
        assert getattr(Legere, nombre) is getattr(_LegereNucleo, nombre)    # y sin tocar


@pytest.mark.parametrize("nombre", _metodos_con_firma())
def test_parametros_de_cada_metodo(nombre):
    if nombre.startswith("__"):       # protocolo de contexto: no cambia
        return
    es = inspect.signature(getattr(_LegereNucleo, nombre))
    en_nombre = T.METODOS[nombre]
    en = inspect.signature(getattr(Legere, en_nombre))
    es_params = [p for p in es.parameters.values() if p.name != "self"]
    en_params = {p.name: p for p in en.parameters.values() if p.name != "self"}
    esperados = []
    for p in es_params:
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        assert T.parametro_en(nombre, p.name), f"{nombre}({p.name}) sin nombre en inglés en PARAMETROS"
        esperados.append(T.parametro_en(nombre, p.name))
    if en_nombre == nombre:        # word / excel: aceptan los españoles Y los ingleses por palabra clave
        for e in esperados:
            assert e in en_params, f"{nombre}: falta el parámetro inglés {e!r}"
        return
    assert [n for n, p in en_params.items() if p.kind is not inspect.Parameter.VAR_KEYWORD] == esperados
    for p in es_params:
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        pen = en_params[T.parametro_en(nombre, p.name)]
        assert T.modo_es(pen.default) == p.default, f"{nombre}.{p.name}: defecto distinto"
        assert pen.kind == p.kind


def test_constructor_acepta_todos_los_parametros_en_ingles():
    es = inspect.signature(_LegereNucleo.__init__)
    en = inspect.signature(Legere.__init__)
    for p in es.parameters.values():
        if p.name == "self" or p.kind is inspect.Parameter.VAR_KEYWORD:
            continue
        assert p.name in T.PARAMETROS
        assert p.name in en.parameters and T.PARAMETROS[p.name] in en.parameters
    nombres_es = [n for n in es.parameters if es.parameters[n].kind is not inspect.Parameter.VAR_KEYWORD]
    assert list(en.parameters)[:len(nombres_es)] == nombres_es      # el orden posicional no cambió


def test_overrides_cubren_todos_los_campos_de_perfil():
    campos = {f.name for f in dataclasses.fields(Perfil)}
    assert campos <= set(T.OVERRIDES), f"sin nombre inglés: {sorted(campos - set(T.OVERRIDES))}"


@pytest.mark.parametrize("nombre", sorted(TIPOS))
def test_todo_campo_de_tipo_publico_tiene_nombre_en_ingles(nombre):
    clase = TIPOS[nombre]
    propios = {f.name for f in dataclasses.fields(clase)}
    for f in dataclasses.fields(clase):
        if f.name in T.SIN_CAMBIO.get(nombre, ()):
            continue
        assert f.name in T.CAMPOS[nombre], f"{nombre}.{f.name} sin nombre inglés: mapea en _ingles.CAMPOS"
        en = T.CAMPOS[nombre][f.name]
        assert isinstance(getattr(clase, en), property), f"{nombre}.{en} no es property (regenera el mixin)"
        assert en not in propios, "el alias pisaría un campo"
    for extra in set(T.CAMPOS[nombre]) | set(T.SIN_CAMBIO.get(nombre, ())):
        assert extra in propios, f"{nombre}.{extra} ya no existe"


@pytest.mark.parametrize("nombre", sorted(TIPOS))
def test_metodos_de_tipos(nombre):
    clase = TIPOS[nombre]
    propios = {n for n, v in vars(clase).items()
               if not n.startswith("_") and (callable(v) or isinstance(v, property))}
    for n in propios:
        assert n in T.METODOS_TIPOS.get(nombre, {}) or n in NEUTROS_TIPOS, \
            f"{nombre}.{n} sin nombre inglés (METODOS_TIPOS)"
    for es, en in T.METODOS_TIPOS.get(nombre, {}).items():
        assert callable(getattr(clase, en)) and callable(getattr(clase, es))


def test_clases_y_excepciones_exportadas():
    modulos = (legereocr, tipos, tablas, lote, legereocr.api, legereocr.ingesta)
    for es, en in {**T.CLASES, **T.EXCEPCIONES}.items():
        juntos = [m for m in modulos if hasattr(m, es) and hasattr(m, en)]
        assert juntos, f"{es} / {en} no se exportan juntos"
        for m in juntos:
            assert getattr(m, es) is getattr(m, en)


def test_funciones_de_salidas():
    for es, en in T.SALIDAS.items():
        assert callable(getattr(salidas, es)) and callable(getattr(salidas, en)), (es, en)
    sin_mapear = set(salidas.__all__) - set(T.SALIDAS) - set(T.SALIDAS.values())
    assert not sin_mapear, f"funciones públicas de salidas sin nombre inglés: {sorted(sin_mapear)}"


def test_salidas_gotcha_devuelve_la_funcion():
    from legereocr.salidas import pdf_buscable, searchable_pdf    # el módulo homónimo no tapa a la función
    assert inspect.isfunction(pdf_buscable) and inspect.isfunction(searchable_pdf)
