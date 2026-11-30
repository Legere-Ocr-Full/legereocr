"""Traducción local opcional (extra ``traducir``): Opus-MT tc-big es<->en sobre ONNX Runtime, sin torch.

``import legereocr`` NO carga este paquete; ``Legere.traducir`` y ``legere traducir`` lo importan al usarse.
Uso directo::

    from legereocr.traduccion import Traductor
    with Traductor("es", "en", glosario={"acta de inicio": "start record"}) as t:
        print(t.traducir("El acta de inicio se firmó el 12/03/2026.").texto)
"""
from __future__ import annotations

__all__ = ["ErrorTraduccion", "Glosario", "Traductor"]


def __getattr__(nombre: str):
    if nombre == "Traductor":
        from legereocr.traduccion.traductor import Traductor
        return Traductor
    if nombre == "ErrorTraduccion":
        from legereocr.traduccion.marian import ErrorTraduccion
        return ErrorTraduccion
    if nombre == "Glosario":
        from legereocr.traduccion.proteccion import Glosario
        return Glosario
    raise AttributeError(nombre)
