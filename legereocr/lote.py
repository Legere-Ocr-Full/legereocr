"""Procesamiento por lotes: las páginas de VARIOS archivos comparten el pool de workers.

Un documento de una sola página ocupa un solo worker, así que un bucle
``for ruta in rutas: ocr.analizar(ruta)`` deja libres ``workers - 1`` hilos.
``iterar_lote`` aplana las páginas de todos los archivos en un único flujo que
alimenta al pool (ventana de ``workers`` páginas en vuelo, orden de entrada) y
reagrupa los resultados por archivo:

* Resultados SIEMPRE en el orden de ``rutas`` (un ``ResultadoLote`` por ruta).
* Errores aislados por archivo: un archivo inexistente, de formato no
  soportado, corrupto o cifrado produce un ``ResultadoLote`` con ``error`` y
  los demás siguen. Los errores de entorno (modelos ausentes, falta de
  ``pyctcdecode`` con beam pedido) NO se aíslan: son iguales para todo el lote
  y se propagan (fallar rápido y claro).
* RAM plana: las páginas se rinden perezosamente y el resultado de un archivo
  sale en cuanto termina su última página.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from legereocr import __version__, ingesta, limites
from legereocr._ingles_tipos import _ResultadoLoteEn
from legereocr.tipos import Documento, Pagina

_log = logging.getLogger("legereocr.lote")


@dataclass
class ResultadoLote(_ResultadoLoteEn):
    """Resultado de UN archivo del lote: ``documento`` o ``error`` (nunca ambos)."""

    ruta: str
    documento: Documento | None = None
    error: Exception | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


_PAGINA, _FIN, _FALLO, _PARCIAL = "pagina", "fin", "fallo", "parcial"


def _aplanar(rutas: list, paginas: slice | None, password: str | None) -> Iterator[tuple]:
    """Flujo ``(indice_archivo, tipo, carga)``: páginas crudas de cada archivo, luego su ``_FIN``.

    Un fallo de ingesta (al abrir o a mitad del archivo) emite ``_FALLO`` y pasa al
    siguiente archivo; así el pool jamás ve una excepción de la FUENTE. Cada archivo tiene
    su propio reloj (``LEGERE_MAX_SEGUNDOS``): vencido, emite ``_PARCIAL`` antes de su ``_FIN``.
    """
    for i, ruta in enumerate(rutas):
        presupuesto = limites.PresupuestoTiempo()
        try:
            for cruda in presupuesto.filtrar(ingesta.iterar_paginas(ruta, paginas=paginas,
                                                                    password=password)):
                yield i, _PAGINA, cruda
        except Exception as exc:
            yield i, _FALLO, exc
        else:
            if presupuesto.agotado:
                yield i, _PARCIAL, presupuesto
            yield i, _FIN, None


def iterar_lote(legere, rutas: Iterable[str | Path], *, paginas: slice | None = None,
                password: str | None = None, hotwords: list[str] | None = None,
                relaciones: bool = True, tablas: bool = False) -> Iterator[ResultadoLote]:
    """Genera un ``ResultadoLote`` por ruta, en orden, repartiendo las páginas en el pool.

    Ver ``Legere.analizar_lote`` (mismos parámetros que ``analizar``; ``paginas`` y
    ``password`` se aplican a todos los archivos).
    """
    from functools import partial

    from legereocr import api
    from legereocr import relaciones as capa_relacional

    legere._verificar_abierto()
    lista = [str(r) for r in rutas]
    con_tablas = api._tablas_activas(tablas)
    combinadas = legere._combinar_hotwords(hotwords)
    if con_tablas:
        procesar_pagina = partial(legere._procesar_pagina, devolver_imagen=True,
                                  hotwords=combinadas or None, imagen_nativas=True)
    else:
        procesar_pagina = partial(legere._procesar_pagina, hotwords=combinadas or None, nativa=True)

    def procesar(item):
        i, tipo, carga = item
        if tipo != _PAGINA:
            return item
        return i, tipo, procesar_pagina(carga)

    def cerrar(i: int, acumuladas: list[Pagina]) -> ResultadoLote:
        doc = Documento(paginas=acumuladas, ruta=lista[i], version_pipeline=__version__)
        api._marcar_parcial(doc)
        try:
            if api._relaciones_activas(relaciones):
                capa_relacional.extraer(doc)
                legere._aplicar_dominio_campos(doc)
            if con_tablas:
                from legereocr.tablas import aritmetica
                aritmetica.anotar_documento(doc)
        except Exception as exc:
            _log.warning("%s: postproceso del documento fallido: %s", lista[i], exc)
            return ResultadoLote(lista[i], error=exc)
        return ResultadoLote(lista[i], documento=doc)

    acumuladas: list[Pagina] = []
    resultados = legere._pool.mapear(_aplanar(lista, paginas, password), procesar,
                                     sin_plaza=lambda item: item[1] != _PAGINA)
    try:
        for resultado in resultados:
            if isinstance(resultado, (api.ModelosFaltantesError, ImportError)):
                raise resultado
            if isinstance(resultado, Exception):    # inalcanzable: _procesar_pagina captura todo
                raise resultado
            i, tipo, carga = resultado
            if tipo == _PAGINA:
                if con_tablas:
                    pagina, imagen = carga
                    if imagen is not None and (pagina.origen_texto != "nativo"
                                               or legere._modelos_tablas_presentes()):
                        legere._adjuntar_tablas(pagina, imagen)
                    carga = pagina
                acumuladas.append(carga)
            elif tipo == _PARCIAL:
                acumuladas.append(api._pagina_tiempo_agotado(carga))
            elif tipo == _FALLO:
                acumuladas = []
                yield ResultadoLote(lista[i], error=carga)
            else:
                documento, acumuladas = cerrar(i, acumuladas), []
                yield documento
    finally:
        resultados.close()   # lote abandonado a medias: el pool se apaga ya, no cuando pase el recolector


BatchResult = ResultadoLote   # nombre en inglés: la MISMA clase
