"""Restricciones de FORMA sobre la lectura CTC, agnósticas de dominio (auditoría 2026-10, §5.1 y §5.5).

Son correcciones baratas que usan las alternativas por carácter que el CTC ya calculó:

* **fecha imposible** (``dd/mm/aaaa`` que no es fecha en ninguna de las dos lecturas día/mes): se prueban hasta dos
  sustituciones de dígitos por sus alternativas del frame y se queda la fecha posible de menor costo (suma de los
  log-prob perdidos). Una fecha posible nunca se toca.
* **letra por dígito en una fecha** (``27/A4/2226``): con la misma forma de fecha pero admitiendo hasta dos letras
  ASCII donde iría un dígito, esas posiciones se sustituyen obligatoriamente por su mejor dígito del frame (y, si
  hace falta, hasta dos dígitos más, como arriba). ``LEGERE_FORMAS_LETRAS=0`` apaga solo esta ampliación.
* **«$» entre dos letras** es una «S» (decisión marginal del reconocedor entre los dos glifos).

Solo cambian caracteres por caracteres (misma longitud): posiciones y palabras de la línea siguen válidas.
``LEGERE_FORMAS=0`` apaga ambas.
"""

from __future__ import annotations
from .. import _entorno

import itertools
import math
import os
import re

import numpy as np

FECHA = re.compile(r"(?<!\d)(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?!\d)")
FECHA_LAX = re.compile(r"(?<![0-9A-Za-z])([0-9A-Za-z]{1,2})([/.-])([0-9A-Za-z]{1,2})\2([0-9A-Za-z]{4})(?![0-9A-Za-z])")
MAX_LETRAS_FECHA = 2
# una letra solo pasa a dígito si el propio modelo vio ese dígito como plausible en el frame: un código leído
# con seguridad («CD-09-2026», letras a p≈0.99, dígitos a milésimas) nunca se convierte en una fecha inventada
PROB_MINIMA_DIGITO_POR_LETRA = 0.05
DOLAR_ENTRE_LETRAS = re.compile(r"(?<=[^\W\d_])\$(?=[^\W\d_])")
MAX_CAMBIOS_FECHA = 2
ALTERNATIVAS_POR_DIGITO = 3
PROB_MINIMA_ALTERNATIVA = 1e-6   # el modelo confiado (p>=0.99) deja alternativas de milésimas: solo se descarta lo nulo


def formas_activas() -> bool:
    return _entorno.booleano("LEGERE_FORMAS", True)


def letras_en_fechas_activo() -> bool:
    return _entorno.booleano("LEGERE_FORMAS_LETRAS", True)


def fecha_posible(d: int, m: int, a: int) -> bool:
    """Día/mes o mes/día válido y año en 1900-2100."""
    if not 1900 <= a <= 2100:
        return False
    return (1 <= d <= 31 and 1 <= m <= 12) or (1 <= m <= 31 and 1 <= d <= 12)


def _tramos(probs: np.ndarray, ts: np.ndarray) -> list[tuple[int, int]]:
    """Frames ``[inicio, fin]`` de la racha CTC de cada carácter emitido (``ts`` = primer frame de cada una)."""
    indices = probs.argmax(axis=-1)
    tramos = []
    for t in ts:
        fin = int(t)
        while fin + 1 < len(indices) and indices[fin + 1] == indices[t]:
            fin += 1
        tramos.append((int(t), fin))
    return tramos


def _alternativas(probs: np.ndarray, tramo: tuple[int, int], idx: int, tabla: list[str],
                  solo_digitos: bool) -> list[tuple[str, float]]:
    """Mejores alternativas (carácter, prob) en el frame pico de la racha, sin el blank ni el propio carácter."""
    ini, fin = tramo
    pico = ini + int(probs[ini:fin + 1, idx].argmax())
    if solo_digitos:
        candidatos = [j for j, c in enumerate(tabla) if c.isdigit() and j != idx]
        candidatos.sort(key=lambda j: -probs[pico, j])
    else:
        candidatos = [int(j) for j in np.argsort(-probs[pico])[:8] if j not in (0, idx) and tabla[j]]
    return [(tabla[j], float(probs[pico, j])) for j in candidatos[:ALTERNATIVAS_POR_DIGITO]
            if probs[pico, j] >= PROB_MINIMA_ALTERNATIVA]


def _corregir_fechas(caracteres: list[str], confianzas: np.ndarray, probs: np.ndarray,
                     tabla: list[str], ts: np.ndarray, tramos_cache: dict) -> int:
    texto = "".join(caracteres)
    cambios = 0
    ocupados = [m.span() for m in FECHA.finditer(texto)]
    candidatas = list(FECHA.finditer(texto))
    if letras_en_fechas_activo():
        candidatas += [m for m in FECHA_LAX.finditer(texto)
                       if not any(m.start() < f and i < m.end() for i, f in ocupados)]
    for m in sorted(candidatas, key=lambda m: m.start()):
        posiciones = [i for i in range(m.start(), m.end()) if caracteres[i].isalnum()]
        obligadas = [i for i in posiciones if not caracteres[i].isdigit()]
        if len(obligadas) > MAX_LETRAS_FECHA:
            continue
        if not obligadas and fecha_posible(int(m.group(1)), int(m.group(3)), int(m.group(4))):
            continue
        digitos = [i for i in posiciones if i not in obligadas]
        tramos = tramos_cache.setdefault("t", _tramos(probs, ts))
        indices = probs.argmax(axis=-1)
        mejor: tuple[float, list[tuple[int, str, float]]] | None = None
        for k in range(0 if obligadas else 1, MAX_CAMBIOS_FECHA + 1):
            for extra in itertools.combinations(digitos, k):
                sel = tuple(obligadas) + extra
                opciones = [_alternativas(probs, tramos[i], int(indices[ts[i]]), tabla, True) for i in sel]
                opciones[:len(obligadas)] = [[(c, p) for c, p in o if p >= PROB_MINIMA_DIGITO_POR_LETRA]
                                             for o in opciones[:len(obligadas)]]
                for combo in itertools.product(*opciones):
                    cand = list(caracteres)
                    for i, (c, _) in zip(sel, combo):
                        cand[i] = c
                    mm = FECHA.match("".join(cand), m.start())
                    if not mm or mm.end() != m.end() or not fecha_posible(
                            int(mm.group(1)), int(mm.group(3)), int(mm.group(4))):
                        continue
                    costo = sum(math.log(max(float(confianzas[i]), 1e-9)) - math.log(p)
                                for i, (_, p) in zip(sel, combo))
                    if mejor is None or costo < mejor[0]:
                        mejor = (costo, [(i, c, p) for i, (c, p) in zip(sel, combo)])
        if mejor:
            for i, c, p in mejor[1]:
                caracteres[i] = c
                confianzas[i] = p
                cambios += 1
    return cambios


def aplicar_formas(caracteres: list[str], confianzas: np.ndarray, probs: np.ndarray,
                   tabla: list[str], ts: np.ndarray) -> tuple[list[str], np.ndarray, int]:
    """Aplica las restricciones de forma; devuelve ``(caracteres, confianzas, n_cambios)`` (copias si hubo cambios).

    ``ts`` son los primeros frames de cada carácter (``decodificar_ctc``). Los caracteres corregidos reciben como
    confianza la probabilidad de su alternativa, así que la línea nunca sube de confianza por una corrección.
    """
    texto = "".join(caracteres)
    if len(caracteres) < 2 or not ("$" in texto or (FECHA.search(texto) or FECHA_LAX.search(texto))):
        return caracteres, confianzas, 0
    caracteres, confianzas = list(caracteres), np.array(confianzas, dtype=np.float64)
    cambios = _corregir_fechas(caracteres, confianzas, probs, tabla, ts, {})
    texto = "".join(caracteres)
    if "$" in texto:
        indice_s = {c: i for i, c in enumerate(tabla) if c}
        for m in DOLAR_ENTRE_LETRAS.finditer(texto):
            i = m.start()
            vecinos = texto[i - 1] + texto[i + 1]
            letra = "s" if vecinos.islower() else "S"
            if letra not in indice_s:
                continue
            tramo = _tramos(probs, ts[i:i + 1])[0]
            p = float(probs[tramo[0]:tramo[1] + 1, indice_s[letra]].max())
            caracteres[i] = letra
            confianzas[i] = min(float(confianzas[i]), p) if p > 0 else float(confianzas[i])
            cambios += 1
    if not cambios:
        return caracteres, confianzas, 0
    return caracteres, confianzas, cambios
