"""Lectura uniforme de variables de entorno ``LEGERE_*`` (booleanas y numéricas).

Un solo criterio para todo el paquete:

* booleano: ``1/true/on/sí/si/yes`` activa y ``0/false/off/no`` desactiva (sin distinguir mayúsculas ni
  espacios); vacío o ausente da el valor por defecto; cualquier otro valor avisa UNA vez y da el defecto.
* entero y real: valor finito y dentro de rango; si no, avisa una vez y da el defecto.

Módulo sin dependencias internas (se importa desde cualquier parte sin ciclos).
"""
from __future__ import annotations

import logging
import math
import os

_log = logging.getLogger("legereocr.entorno")
_AVISADOS: set[tuple[str, str]] = set()

_SI = frozenset({"1", "true", "on", "sí", "si", "yes"})
_NO = frozenset({"0", "false", "off", "no"})


def _avisar(var: str, crudo: str, defecto) -> None:
    clave = (var, crudo)
    if clave in _AVISADOS:
        return
    _AVISADOS.add(clave)
    _log.warning("%s=%r no es válido; se usa el valor por defecto (%r)", var, crudo, defecto)


def booleano(var: str, defecto: bool = False) -> bool:
    """Lee ``var`` como bandera. Ver el criterio en la cabecera del módulo."""
    crudo = os.environ.get(var)
    if crudo is None:
        return defecto
    v = crudo.strip().lower()
    if not v:
        return defecto
    if v in _SI:
        return True
    if v in _NO:
        return False
    _avisar(var, crudo.strip(), defecto)
    return defecto


def entero(var: str, defecto: int, minimo: int | None = None, maximo: int | None = None) -> int:
    """Lee ``var`` como entero dentro de [minimo, maximo]; inválido o fuera de rango avisa y da el defecto."""
    crudo = os.environ.get(var)
    if crudo is None or not crudo.strip():
        return defecto
    try:
        v = int(crudo.strip())
    except ValueError:
        _avisar(var, crudo.strip(), defecto)
        return defecto
    if (minimo is not None and v < minimo) or (maximo is not None and v > maximo):
        _avisar(var, crudo.strip(), defecto)
        return defecto
    return v


def real(var: str, defecto: float, minimo: float | None = None, maximo: float | None = None) -> float:
    """Lee ``var`` como real finito dentro de [minimo, maximo]; inválido o fuera de rango avisa y da el defecto."""
    crudo = os.environ.get(var)
    if crudo is None or not crudo.strip():
        return defecto
    try:
        v = float(crudo.strip())
    except ValueError:
        _avisar(var, crudo.strip(), defecto)
        return defecto
    if not math.isfinite(v) or (minimo is not None and v < minimo) or (maximo is not None and v > maximo):
        _avisar(var, crudo.strip(), defecto)
        return defecto
    return v


def opcional(var: str) -> bool | None:
    """Como :func:`booleano` pero sin defecto: ``None`` si la variable está vacía, ausente o es inválida (avisa)."""
    centinela = object()
    v = booleano(var, centinela)  # type: ignore[arg-type]
    return None if v is centinela else v


def interruptor(var: str) -> bool | None:
    """Interruptor tri-estado de «manda el entorno sobre el parámetro».

    ``None`` si la variable está vacía o ausente (decide el parámetro). Con valor: ``0/false/off/no`` apaga y
    cualquier otro valor enciende (contrato histórico de ``LEGERE_RELACIONES``/``TABLAS``/``NIVEL2``/``REOCR``...).
    """
    crudo = os.environ.get(var)
    if crudo is None or not crudo.strip():
        return None
    return crudo.strip().lower() not in _NO
