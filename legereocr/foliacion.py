"""Foliación: número de página impreso, manuscrito o sellado, y validación de la secuencia.

Genérico (sin palabras de dominio): las palabras que anteceden al número («Página», «Folio», «Page»…)
son una lista configurable (``PALABRAS_FOLIO``, parámetro ``palabras=`` o ``LEGERE_FOLIO_PALABRAS``).

Dos etapas, ambas sobre las líneas que el OCR ya leyó (cero inferencia nueva):

1. **Candidatos por página** (``candidatos_pagina``): líneas en los márgenes (encabezado, pie, laterales)
   con forma de folio: «Página 3 de 10», «Folio 12», «3/10», «- 7 -», romanos («iv»), dígitos confundidos
   por el OCR (O→0, l→1). Cada candidato lleva una nota (formato, zona, tamaño, confianza).
2. **Secuencia del documento** (``analizar``): programación dinámica que escoge a lo más un candidato
   por página premiando que el folio avance como la página; después se parte en series (reinicios,
   romano/arábigo) y se detectan saltos, repetidos, desorden, faltantes, lecturas dudosas y total
   declarado distinto del real. Un folio suelto que no encaja con nadie se descarta como ruido.

Salida (informativa; nunca lanza): ``Pagina.diagnostico["folio"]`` y ``Documento.diagnostico["foliacion"]``.
Índices de página 0-based, como ``Pagina.indice``.
"""
from __future__ import annotations
from . import _entorno

import logging
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

_log = logging.getLogger("legereocr.foliacion")

__all__ = ["PALABRAS_FOLIO", "Candidato", "candidatos_pagina", "analizar", "anotar_documento"]

# Palabras que anteceden al número de página (sin tildes, minúsculas). Lista de idioma, no de dominio.
PALABRAS_FOLIO: tuple[str, ...] = (
    "pagina", "pag", "pg", "page", "folio", "fol", "hoja", "sheet", "seite", "p.", "pp.", "f.",
)
_SEPARADORES_TOTAL = r"(?:de|of|von|di|sur|/|\\)"
_ROMANO = re.compile(r"^m{0,3}(?:cm|cd|d?c{0,3})(?:xc|xl|l?x{0,3})(?:ix|iv|v?i{0,3})$")
_VALORES_ROMANOS = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
# Márgenes (fracción de la página) donde se busca el folio.
_MARGEN_V = 0.15
_MARGEN_H = 0.08
_UMBRAL_CONF = 0.30
_MAX_VALOR = 99999


def palabras_configuradas(palabras=None) -> tuple[str, ...]:
    """``palabras`` explícitas, o las de ``PALABRAS_FOLIO`` más ``LEGERE_FOLIO_PALABRAS`` (coma)."""
    if palabras is not None:
        return tuple(_sin_tildes(str(p)).strip() for p in palabras if str(p).strip())
    extra = os.environ.get("LEGERE_FOLIO_PALABRAS", "")
    return PALABRAS_FOLIO + tuple(_sin_tildes(p).strip() for p in extra.split(",") if p.strip())


def _sin_tildes(texto: str) -> str:
    base = unicodedata.normalize("NFKD", texto.casefold())
    return "".join(c for c in base if not unicodedata.combining(c))


def _quitar_marcas(texto: str) -> str:
    base = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in base if not unicodedata.combining(c))


def _romano_a_int(texto: str) -> int | None:
    t = texto.lower()
    if not t or not _ROMANO.match(t):
        return None
    total = 0
    for i, c in enumerate(t):
        v = _VALORES_ROMANOS[c]
        total += -v if i + 1 < len(t) and _VALORES_ROMANOS[t[i + 1]] > v else v
    return total


def _dist1(a: str, b: str) -> bool:
    """True si ``a`` y ``b`` difieren en a lo más una edición (sustitución, inserción, borrado)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    corta, larga = (a, b) if len(a) < len(b) else (b, a)
    return any(larga[:i] + larga[i + 1:] == corta for i in range(len(larga)))


_CONFUSION = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "|": "1"})


def _entero(token: str) -> int | None:
    """Arábigo con las confusiones típicas del OCR (O→0, l→1); exige al menos un dígito real."""
    if not token or not re.fullmatch(r"[0-9OolI|]{1,5}", token):
        return None
    if not any(c.isdigit() for c in token) and len(token) > 1:
        return None                       # «ll», «OO»: palabras, no números
    if not any(c.isdigit() for c in token):
        return None                       # «l», «O» sueltas: demasiado ambiguas
    return int(token.translate(_CONFUSION))


@dataclass
class Candidato:
    valor: int
    numeracion: str                       # "arabigo" | "romano"
    formato: str                          # "palabra" | "n_de_total" | "numero" | "romano"
    texto: str
    caja: tuple[float, float, float, float]
    zona: str
    confianza: float
    puntaje: float
    total: int | None = None
    pagina: int = 0
    dudoso: bool = field(default=False)


def _regex_palabra(palabras: tuple[str, ...]) -> re.Pattern:
    return re.compile(
        r"^(?P<pre>[^a-z0-9]{0,6})(?P<kw>[a-z0-9]{1,8}\.?)\s*(?:n[o°º]?\.?\s*)?[:#]?\s*"
        r"(?P<n>[0-9OolI|]{1,5}|[a-z]{1,7})(?![a-z0-9])"
        r"(?:\s*" + _SEPARADORES_TOTAL + r"\s*(?P<t>[0-9OolI|]{1,5}|[a-z]{1,7}))?(?![a-z0-9])"
        r"(?P<post>[^a-z0-9]{0,6})$", re.IGNORECASE)


_BARE = re.compile(r"^[\W_]{0,8}(?P<n>[0-9OolI|]{1,5})[\W_]{0,8}$")
_N_DE_T = re.compile(r"^[\W_]{0,6}(?P<n>[0-9OolI|]{1,5})\s*" + _SEPARADORES_TOTAL +
                     r"\s*(?P<t>[0-9OolI|]{1,5})[\W_]{0,6}$", re.IGNORECASE)
_ROMANO_SUELTO = re.compile(r"^[\W_]{0,8}(?P<n>[ivxlcdmIVXLCDM1|]{1,7})[\W_]{0,8}$")


def _zona(caja, ancho: int, alto: int) -> str | None:
    cx = (caja[0] + caja[2]) / 2 / max(ancho, 1)
    cy = (caja[1] + caja[3]) / 2 / max(alto, 1)
    if cy < _MARGEN_V:
        v = "arriba"
    elif cy > 1 - _MARGEN_V:
        v = "pie"
    elif cx < _MARGEN_H:
        return "lateral-izq"
    elif cx > 1 - _MARGEN_H:
        return "lateral-der"
    else:
        return None
    h = "izq" if cx < 1 / 3 else ("der" if cx > 2 / 3 else "centro")
    return f"{v}-{h}"


def _interpretar(texto: str, regex_palabra, palabras: tuple[str, ...]):
    """(valor, numeracion, formato, total) si ``texto`` tiene forma de folio; si no, None."""
    t = texto.strip()
    if not t or len(t) > 40:
        return None
    m = _N_DE_T.match(t)
    if m:
        n, total = _entero(m["n"]), _entero(m["t"])
        if n is not None and total is not None and 0 < n <= total:
            return n, "arabigo", "n_de_total", total
    m = _BARE.match(t)
    if m:
        n = _entero(m["n"])
        if n is not None:
            return n, "arabigo", "numero", None
    m = regex_palabra.match(_quitar_marcas(t))
    if m:
        kw = m["kw"].lower().translate(str.maketrans("10", "lo"))
        if any(kw == p or (len(kw) >= 4 and len(p) >= 4 and _dist1(kw, p)) for p in palabras):
            crudo = m["n"]
            n = _entero(crudo)
            numeracion = "arabigo"
            if n is None:
                n = _romano_a_int(crudo)
                numeracion = "romano"
            if n is not None and n > 0:
                total = None
                if m["t"]:
                    total = _entero(m["t"]) if numeracion == "arabigo" else _romano_a_int(m["t"])
                    if total is not None and total < n:
                        total = None
                return n, numeracion, "palabra", total
    m = _ROMANO_SUELTO.match(t)
    if m:
        # romano suelto: el OCR lee la «I» como «1» o «|» («1V», «X1»); sin letras (solo «11») es arábigo.
        # Todo en mayúsculas o todo en minúsculas, y una «I»/«V»/«X» sola o de 2+ caracteres.
        r = m["n"]
        letras = [c for c in r if c.isalpha()]
        if letras and (all(c.isupper() for c in letras) or all(c.islower() for c in letras))                 and (len(r) >= 2 or r in ("I", "V", "X")):
            n = _romano_a_int(r.translate(str.maketrans("1|", "ii")))
            if n is not None:
                return n, "romano", "romano", None
    return None


_BASE = {"palabra": 0.92, "n_de_total": 0.85, "numero": 0.45, "romano": 0.30}
_FACTOR_ZONA = {"pie-centro": 1.0, "pie-der": 1.0, "pie-izq": 0.95, "arriba-der": 1.0,
                "arriba-centro": 0.95, "arriba-izq": 0.9, "lateral-der": 0.8, "lateral-izq": 0.8}


def candidatos_pagina(pagina, palabras=None) -> list[Candidato]:
    """Candidatos a folio de una ``Pagina`` (líneas en los márgenes con forma de folio)."""
    palabras = palabras_configuradas(palabras)
    regex = _regex_palabra(palabras)
    lineas = [ln for ln in pagina.lineas if ln.texto and ln.texto.strip()]
    if not lineas or not pagina.ancho or not pagina.alto:
        return []
    alturas = sorted(max(ln.caja[3] - ln.caja[1], 1.0) for ln in lineas)
    mediana = alturas[len(alturas) // 2]
    salida: list[Candidato] = []
    for ln in lineas:
        if ln.confianza < _UMBRAL_CONF:
            continue
        zona = _zona(ln.caja, pagina.ancho, pagina.alto)
        if zona is None:
            continue
        r = _interpretar(ln.texto, regex, palabras)
        if r is None:
            continue
        valor, numeracion, formato, total = r
        if not 0 < valor <= _MAX_VALOR:
            continue
        alto_ln = max(ln.caja[3] - ln.caja[1], 1.0)
        f_tam = 1.0 if alto_ln <= 1.6 * mediana else 0.7
        puntaje = (_BASE[formato] * _FACTOR_ZONA.get(zona, 0.8) * (0.55 + 0.45 * min(ln.confianza, 1.0))
                   * f_tam)
        if formato == "numero" and 1900 <= valor <= 2100:
            puntaje *= 0.6                                 # parece año
        salida.append(Candidato(valor, numeracion, formato, ln.texto.strip(), tuple(ln.caja), zona,
                                float(ln.confianza), puntaje, total, pagina.indice))
    return salida


# ---------------------------------------------------------------------------------------------
# Secuencia
# ---------------------------------------------------------------------------------------------

_CONF_AVISO = 0.70       # bajo esta confianza una anomalía de secuencia es «lectura dudosa», no aviso
_VENTANA = 6          # páginas hacia atrás que el DP considera para enlazar


def _elegir(cands: list[list[Candidato]]) -> list[Candidato | None]:
    """Un candidato (o ninguno) por página maximizando puntaje propio + enlaces consistentes."""
    n = len(cands)
    # popularidad de zona (con paridad) como pequeño empujón
    cuenta, cuenta_par = Counter(), Counter()
    for i, lst in enumerate(cands):
        for z in {c.zona for c in lst}:
            cuenta[z] += 1
            cuenta_par[(z, i % 2)] += 1
    mejor: list[list[tuple[float, tuple | None]]] = []
    for i, lst in enumerate(cands):
        fila = []
        for k, c in enumerate(lst):
            pop = max(cuenta[c.zona], 2 * cuenta_par[(c.zona, i % 2)]) / max(n, 1)
            propio = c.puntaje * (0.8 + 0.4 * min(pop, 1.0))
            mejor_prev, ref = 0.0, None
            for j in range(max(0, i - _VENTANA), i):
                for k2, c2 in enumerate(cands[j]):
                    if c2.numeracion != c.numeracion:
                        continue
                    dv, dp = c.valor - c2.valor, i - j
                    if dv == dp:
                        enlace = 1.2
                    elif dv > dp:
                        enlace = 0.1
                    else:
                        enlace = 0.05          # reinicio o retroceso: el camino puede seguir con otra serie
                    tot = mejor[j][k2][0] + enlace
                    if tot > mejor_prev:
                        mejor_prev, ref = tot, (j, k2)
            fila.append((propio + mejor_prev, ref))
        mejor.append(fila)
    # mejor final: recorrer hacia atrás eligiendo cadenas disjuntas
    elegido: list[Candidato | None] = [None] * n
    usados = [False] * n
    # candidato terminal de mayor puntaje entre páginas aún libres
    terminales = sorted(((mejor[i][k][0], i, k) for i in range(n) for k in range(len(cands[i]))),
                        reverse=True)
    for _, i, k in terminales:
        if usados[i]:
            continue
        ref, cadena, ok = (i, k), [], True
        while ref is not None:
            ci, ck = ref
            if usados[ci] or any(ci == x for x, _ in cadena):
                ok = False
                break
            cadena.append((ci, ck))
            ref = mejor[ci][ck][1]
        if not ok:
            # corta la cadena en la primera página ya usada
            cadena = [(ci, ck) for ci, ck in cadena if not usados[ci]]
        for ci, ck in cadena:
            usados[ci] = True
            elegido[ci] = cands[ci][ck]
    return elegido


def _aceptados(elegido: list[Candidato | None], n: int) -> list[Candidato]:
    """Descarta los candidatos sueltos y poco creíbles (ruido) conservando los que encajan."""
    ent = [c for c in elegido if c is not None]
    enlazado = set()
    for a, b in zip(ent, ent[1:]):
        if a.numeracion == b.numeracion and b.valor - a.valor == b.pagina - a.pagina:
            enlazado.add(a.pagina)
            enlazado.add(b.pagina)
    # enlaces con salto de hasta _VENTANA páginas no contiguas en la lista ya los cubre zip
    zonas_firmes = Counter(c.zona for c in ent if c.pagina in enlazado)
    n_firmes = sum(zonas_firmes.values())
    ok = []
    for c in ent:
        if c.formato in ("palabra", "n_de_total") and c.puntaje >= 0.5:
            ok.append(c)
        elif c.pagina in enlazado:
            ok.append(c)
        elif (n_firmes >= 3 and c.puntaje >= 0.3 and zonas_firmes.get(c.zona, 0) >= 0.5 * n_firmes
              and any(abs(c.pagina - q) <= 2 for q in enlazado)):
            ok.append(c)                        # suelto pero en la zona donde cae el resto
    return ok


def _aviso(tipo: str, paginas: list[int], mensaje: str, severidad: str = "aviso", **extra) -> dict:
    return {"tipo": tipo, "severidad": severidad, "paginas": paginas, "mensaje": mensaje, **extra}


def _lista_corta(valores: list[int], tope: int = 12) -> str:
    texto = ", ".join(str(v) for v in valores[:tope])
    return texto + (f"… (+{len(valores) - tope})" if len(valores) > tope else "")


def _validar_serie(ent: list[Candidato], avisos: list[dict], dudosos: set[int]) -> None:
    """Saltos, repetidos, desorden y lecturas dudosas dentro de UNA serie (misma numeración)."""
    if len(ent) < 2:
        return
    desfase = [c.valor - c.pagina for c in ent]
    # runs de desfase constante
    runs: list[list[int]] = []                       # índices en ent
    for i, d in enumerate(desfase):
        if runs and desfase[runs[-1][0]] == d:
            runs[-1].append(i)
        else:
            runs.append([i])
    descartado: set[int] = set()                     # índices de ent ya explicados por un aviso

    # 1) ventanas encajadas entre dos runs del mismo desfase: desorden o valor fuera de secuencia
    r = 0
    while r < len(runs):
        fin = None
        for s in range(r + 2, min(len(runs), r + 6)):
            if desfase[runs[s][0]] == desfase[runs[r][0]]:
                fin = s
                break
        if fin is None:
            r += 1
            continue
        ventana = [i for q in range(r + 1, fin) for i in runs[q]]
        if len(ventana) <= 8:
            base = desfase[runs[r][0]]
            esperados = sorted(ent[i].pagina + base for i in ventana)
            vistos = sorted(ent[i].valor for i in ventana)
            paginas = [ent[i].pagina for i in ventana]
            if len(ventana) >= 2 and esperados == vistos:
                avisos.append(_aviso("desorden", paginas,
                                     f"folios fuera de orden en las páginas {_lista_corta([p + 1 for p in paginas])}",
                                     folios=[ent[i].valor for i in ventana]))
            else:
                for i in ventana:
                    c = ent[i]
                    esperado = c.pagina + base
                    if _dist1(str(c.valor), str(esperado)):
                        dudosos.add(c.pagina)
                        avisos.append(_aviso(
                            "lectura_dudosa", [c.pagina],
                            f"página {c.pagina + 1}: se leyó el folio {c.valor} y se esperaba {esperado}",
                            "info", leido=c.valor, esperado=esperado))
                    elif c.valor in {ent[j].valor for j in range(len(ent)) if j != i}:
                        avisos.append(_aviso("repetido", [c.pagina],
                                             f"página {c.pagina + 1}: el folio {c.valor} aparece repetido",
                                             valor=c.valor))
                    else:
                        avisos.append(_aviso(
                            "fuera_de_secuencia", [c.pagina],
                            f"página {c.pagina + 1}: folio {c.valor} donde se esperaba {esperado}",
                            leido=c.valor, esperado=esperado))
            descartado.update(ventana)
            # fusiona los runs: la ventana deja de ser frontera
            runs[r:fin + 1] = [runs[r] + [i for q in range(r + 1, fin) for i in runs[q]] + runs[fin]]
            continue
        r += 1

    # 2) extremos: un único valor suelto al inicio/fin frente a un run firme (≥3)
    activos = [[i for i in run if i not in descartado] for run in runs]
    activos = [a for a in activos if a]
    if len(activos) >= 2 and len(activos[0]) == 1 and len(activos[1]) >= 3:
        c, base = ent[activos[0][0]], desfase[activos[1][0]]
        esperado = c.pagina + base
        if _dist1(str(c.valor), str(esperado)):
            dudosos.add(c.pagina)
            avisos.append(_aviso("lectura_dudosa", [c.pagina],
                                 f"página {c.pagina + 1}: se leyó el folio {c.valor} y se esperaba {esperado}",
                                 "info", leido=c.valor, esperado=esperado))
            activos = activos[1:]
    if len(activos) >= 2 and len(activos[-1]) == 1 and len(activos[-2]) >= 3:
        c, base = ent[activos[-1][0]], desfase[activos[-2][0]]
        esperado = c.pagina + base
        if _dist1(str(c.valor), str(esperado)):
            dudosos.add(c.pagina)
            avisos.append(_aviso("lectura_dudosa", [c.pagina],
                                 f"página {c.pagina + 1}: se leyó el folio {c.valor} y se esperaba {esperado}",
                                 "info", leido=c.valor, esperado=esperado))
            activos = activos[:-1]

    # 3) fronteras entre runs consecutivos
    for a, b in zip(activos, activos[1:]):
        ca, cb = ent[a[-1]], ent[b[0]]
        d, g = cb.valor - ca.valor, cb.pagina - ca.pagina
        if d == g:
            continue
        if d > g:
            faltan = d - g
            if g == 1:
                valores = list(range(ca.valor + 1, cb.valor))
                msg = (f"salto de folio entre las páginas {ca.pagina + 1} y {cb.pagina + 1}: "
                       f"faltan los folios {_lista_corta(valores)}")
            else:
                valores = []
                msg = (f"salto de folio entre las páginas {ca.pagina + 1} y {cb.pagina + 1}: "
                       f"faltan {faltan} folio(s) (del {ca.valor} al {cb.valor} hay {g} páginas)")
            avisos.append(_aviso("salto", [ca.pagina, cb.pagina], msg, faltan=faltan,
                                 folios_faltantes=valores[:50]))
        elif d == 0:
            avisos.append(_aviso("repetido", [ca.pagina, cb.pagina],
                                 f"el folio {ca.valor} se repite en las páginas {ca.pagina + 1} y {cb.pagina + 1}",
                                 valor=ca.valor))
        elif d > 0:
            avisos.append(_aviso("desfase", [ca.pagina, cb.pagina],
                                 f"entre las páginas {ca.pagina + 1} y {cb.pagina + 1} hay {g} páginas "
                                 f"pero el folio avanza {d} (¿páginas sin numerar?)", "info"))
        else:
            avisos.append(_aviso("desorden", [ca.pagina, cb.pagina],
                                 f"el folio retrocede de {ca.valor} (página {ca.pagina + 1}) "
                                 f"a {cb.valor} (página {cb.pagina + 1})"))


def _partir_en_series(ent: list[Candidato]) -> list[list[Candidato]]:
    """Corta donde cambia la numeración (arábigo/romano) o la numeración vuelve a empezar.

    Un reinicio exige confirmación: que el siguiente folio continúe desde él (un «1» suelto, p. ej. un «11»
    mal leído, no parte el documento).
    """
    series: list[list[Candidato]] = []
    for pos, c in enumerate(ent):
        if not series:
            series.append([c])
            continue
        ult = series[-1][-1]
        siguiente = ent[pos + 1] if pos + 1 < len(ent) else None
        confirmado = (siguiente is not None and siguiente.numeracion == c.numeracion
                      and siguiente.valor - c.valor == siguiente.pagina - c.pagina)
        previo = series[-1][-2] if len(series[-1]) >= 2 else None
        apoyado = (previo is not None and previo.numeracion == ult.numeracion
                   and ult.valor - previo.valor == ult.pagina - previo.pagina)     # el último no es un valor suelto
        if c.numeracion != ult.numeracion:
            confirmado_num = siguiente is None or siguiente.numeracion == c.numeracion
            if confirmado_num and len([x for x in ent[pos:] if x.numeracion == c.numeracion]) >= 2:
                series.append([c])
                continue
            series[-1].append(c)
        elif ((c.valor <= 1 and ult.valor >= 2 and (confirmado or siguiente is None))
              or (c.valor <= ult.valor - 2 and confirmado and apoyado)):
            series.append([c])
        else:
            series[-1].append(c)
    return series


def analizar(paginas, palabras=None) -> dict:
    """Foliación de un documento: ``{"por_pagina": {indice: dict}, "foliacion": dict}``."""
    n = len(paginas)
    todos = [candidatos_pagina(p, palabras) for p in paginas]
    # índices de lista (no Pagina.indice) para el DP; se restituyen al final
    for pos, lst in enumerate(todos):
        for c in lst:
            c.pagina = pos
    elegido = _elegir(todos)
    ent = _aceptados(elegido, n)
    ent.sort(key=lambda c: c.pagina)
    avisos: list[dict] = []
    dudosos: set[int] = set()
    series_c = _partir_en_series(ent)
    series_out, validadas = [], set()
    cobertura = len(ent) / n if n else 0.0
    for k, s in enumerate(series_c):
        fin_pag = (series_c[k + 1][0].pagina - 1) if k + 1 < len(series_c) else n - 1
        declarado = Counter(c.total for c in s if c.total).most_common(1)
        total_decl = declarado[0][0] if declarado else None
        tramo = s[-1].pagina - s[0].pagina + 1
        cob_serie = len(s) / tramo
        # una serie se valida con evidencia suficiente: 3+ folios (o 2 con palabra) y la mitad del tramo leído
        validada = cob_serie >= 0.5 and (len(s) >= 3 or (
            len(s) == 2 and all(c.formato in ("palabra", "n_de_total") for c in s)))
        series_out.append({
            "numeracion": s[0].numeracion, "desde": s[0].pagina, "hasta": fin_pag,
            "primer_folio": s[0].valor, "ultimo_folio": s[-1].valor, "con_folio": len(s),
            "cobertura": round(cob_serie, 3), "total_declarado": total_decl, "validada": validada})
        if not validada:
            continue
        validadas.update(c.pagina for c in s)
        _validar_serie(s, avisos, dudosos)
        if total_decl is not None and s[0].valor == 1:
            # con páginas sin folio leído en medio o al final no se sabe cuántas hay: se avisa solo si NI el
            # mínimo seguro (las del tramo leído) NI el máximo posible (hasta la serie siguiente) cuadran
            minimo, maximo = tramo, fin_pag - s[0].pagina + 1
            if s[-1].valor != total_decl and (minimo > total_decl or maximo < total_decl):
                avisos.append(_aviso(
                    "total_distinto", [s[0].pagina, fin_pag],
                    f"el documento declara {total_decl} páginas y la serie tiene "
                    f"{minimo if minimo == maximo else f'entre {minimo} y {maximo}'} "
                    f"(último folio {s[-1].valor})", declarado=total_decl, real=maximo))
    # lecturas poco seguras no dan «aviso» de secuencia: se degradan a lectura dudosa (informativa)
    conf = {c.pagina: c.confianza for c in ent}
    for a in avisos:
        if a["tipo"] in ("salto", "repetido", "desorden", "fuera_de_secuencia") and a["severidad"] == "aviso":
            minima = min(conf.get(q, 1.0) for q in a["paginas"])
            a["confianza_min"] = round(minima, 3)
            if minima < _CONF_AVISO:
                a["original"], a["tipo"], a["severidad"] = a["tipo"], "lectura_dudosa", "info"
                a["mensaje"] += " (lectura poco segura)"
    vistos, unicos = set(), []                                  # deduplicar avisos idénticos (ventanas)
    for a in avisos:
        clave = (a["tipo"], tuple(a["paginas"]), a["mensaje"])
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(a)
    por_pagina = {}
    fuera = {p for a in unicos if a["tipo"] in ("fuera_de_secuencia", "desorden") for p in a["paginas"]}
    for c in ent:
        por_pagina[c.pagina] = {
            "valor": c.valor, "numeracion": c.numeracion, "formato": c.formato, "texto": c.texto,
            "total": c.total, "caja": [round(float(v), 1) for v in c.caja], "zona": c.zona,
            "confianza": round(c.confianza, 3),
            "coherente": (c.pagina not in fuera and c.pagina not in dudosos) if c.pagina in validadas else None,
        }
    estado = ("sin_folios" if not ent else "insuficiente" if not validadas
              else "con_avisos" if any(a["severidad"] == "aviso" for a in unicos) else "ok")
    resumen = {
        "n_paginas": n, "con_folio": len(ent), "cobertura": round(cobertura, 3),
        "estado": estado, "series": series_out, "avisos": unicos,
    }
    return {"por_pagina": por_pagina, "foliacion": resumen}


def anotar_documento(doc, palabras=None) -> None:
    """Deja el folio en ``Pagina.diagnostico["folio"]`` y la validación en ``doc.diagnostico["foliacion"]``.

    Informativo: un fallo no tumba el análisis. ``LEGERE_FOLIACION=0`` lo apaga.
    """
    if (not _entorno.booleano("LEGERE_FOLIACION", True)):
        return
    try:
        paginas = doc.paginas
        r = analizar(paginas, palabras)
        for pos, p in enumerate(paginas):
            p.diagnostico.pop("folio", None)
            if pos in r["por_pagina"]:
                p.diagnostico["folio"] = r["por_pagina"][pos]
        # los avisos usan posición en la lista; se pasan a Pagina.indice
        indices = [p.indice for p in paginas]
        f = r["foliacion"]
        for a in f["avisos"]:
            a["paginas"] = [indices[i] for i in a["paginas"]]
        for s in f["series"]:
            s["desde"], s["hasta"] = indices[s["desde"]], indices[s["hasta"]]
        doc.diagnostico["foliacion"] = f
    except Exception as exc:
        _log.warning("foliación omitida: %s", exc)
