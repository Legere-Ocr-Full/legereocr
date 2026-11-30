"""Regularidad tipográfica del PDF transcrito: anclas de columna, negrita por grupo y holguras del texto traducido.

Funciones puras sobre las líneas de una página (coordenadas en px de la imagen corregida). El escritor
(``pdf_transcrito``) las consulta; aquí no se emite ningún operador de PDF."""
from __future__ import annotations

from statistics import median

_MIN_GRUPO = 3                # un borde compartido por menos líneas no es una columna
_ENLACE_EM = 0.45             # dos bordes a menos de esto (en em) son del mismo grupo
_TOPE_DX_EM = 0.5             # ningún ancla mueve una línea más de esto
_MAX_PALABRAS_ROTULO = 4
_Z_NEGRITA_GRUPO = 1.15       # trazo/em frente a su vecindad: umbral RELAJADO cuando el grupo entero apoya la negrita
_MAYORIA_GRUPO = 0.6
_CENTRO_TOL = 0.05            # fracción del ancho de página
_FILA_TOL = 0.5               # misma fila: centros a menos de esta fracción de la menor altura


def _palabras(ln) -> list:
    return [p for p in (ln.palabras or []) if p.texto.strip()]


def extremos_x(ln) -> tuple[float, float]:
    cajas = [p.caja for p in _palabras(ln)]
    if cajas:
        return min(c[0] for c in cajas), max(c[2] for c in cajas)
    return ln.caja[0], ln.caja[2]


def _centro_y(ln) -> float:
    return (ln.caja[1] + ln.caja[3]) / 2.0


def _misma_fila(a, b) -> bool:
    menor = max(1.0, min(a.caja[3] - a.caja[1], b.caja[3] - b.caja[1]))
    return abs(_centro_y(a) - _centro_y(b)) <= _FILA_TOL * menor


def _es_numerica(texto: str) -> bool:
    t = texto.replace(" ", "")
    return bool(t) and sum(c.isdigit() or c in "$.,%-/:" for c in t) >= 0.7 * len(t) and any(c.isdigit() for c in t)


def _grupos(items: list[tuple[float, object]], tol: float) -> list[list[tuple[float, object]]]:
    """Agrupa ``(valor, línea)`` por enlace simple: valores consecutivos a menos de ``tol``."""
    items = sorted(items, key=lambda t: t[0])
    grupos: list[list] = []
    for it in items:
        if grupos and it[0] - grupos[-1][-1][0] <= tol:
            grupos[-1].append(it)
        else:
            grupos.append([it])
    return [g for g in grupos if len(g) >= _MIN_GRUPO]


def _recta_robusta(miembros: list[tuple[float, object]]):
    """Recta ``x = a + b*y`` (Theil-Sen) del borde de un grupo contra el centro vertical de sus líneas: quita el temblor de
    renglón a renglón y conserva la inclinación real de una hoja torcida (|b| <= 0.006, ~0.35 grados: lo que el enderezado deja)."""
    pts = [(_centro_y(ln), v) for v, ln in miembros][:80]
    pend = [(v2 - v1) / (y2 - y1) for i, (y1, v1) in enumerate(pts) for y2, v2 in pts[i + 1:] if abs(y2 - y1) > 1e-6]
    b = median(pend) if pend else 0.0
    b = max(-0.006, min(0.006, b))
    a = median(v - b * y for y, v in pts)
    return a, b


def anclas(lineas: list, em_px: float, ancho_px: float | None = None) -> dict[int, tuple[str, float, float]]:
    """``{id(línea): (modo, dx_px, destino_px)}`` (destino = borde izquierdo, derecho o centro ya alineado): ``izq`` (el borde izquierdo se corre ``dx``), ``der`` (el derecho) o ``cen``.

    Los bordes izquierdos (y los derechos de las columnas de números) a menos de ``_ENLACE_EM`` em entre renglones
    vecinos se llevan a la mediana LOCAL de su grupo, con un tope de ``_TOPE_DX_EM`` em. Sin grupo, ``izq`` con dx 0
    (o ``cen`` si la línea está centrada en la página)."""
    vivas = [ln for ln in lineas if ln.texto.strip()]
    tol = _ENLACE_EM * em_px
    tope = _TOPE_DX_EM * em_px
    ext = {id(ln): extremos_x(ln) for ln in vivas}
    izq: dict[int, float] = {}
    for g in _grupos([(ext[id(ln)][0], ln) for ln in vivas], tol):
        a, b = _recta_robusta(g)
        for v, ln in g:
            izq[id(ln)] = max(-tope, min(tope, a + b * _centro_y(ln) - v))
    der: dict[int, float] = {}
    for g in _grupos([(ext[id(ln)][1], ln) for ln in vivas], tol):
        a, b = _recta_robusta(g)
        for v, ln in g:
            der[id(ln)] = max(-tope, min(tope, a + b * _centro_y(ln) - v))
    salida: dict[int, tuple[str, float]] = {}
    for ln in vivas:
        k = id(ln)
        if k in der and (k not in izq or _es_numerica(ln.texto)):
            salida[k] = ("der", der[k], ext[k][1] + der[k])
        elif k in izq:
            salida[k] = ("izq", izq[k], ext[k][0] + izq[k])
        else:
            modo = "izq"
            if ancho_px:
                x0, x1 = ext[k]
                if abs((x0 + x1) / 2.0 - ancho_px / 2.0) <= _CENTRO_TOL * ancho_px and x1 - x0 < 0.9 * ancho_px:
                    modo = "cen"
            x0, x1 = ext[k]
            salida[k] = (modo, 0.0, (x0 + x1) / 2.0 if modo == "cen" else x0)
    return salida


def _negrita_de_linea(ln, estilos: dict, puntajes: dict, clave, umbral: float | None) -> bool:
    ps = _palabras(ln)
    if not ps:
        return False
    if any(estilos.get(clave(p.caja), (False, False))[0] for p in ps):
        return True
    if umbral is None:
        return False
    zs = [puntajes[clave(p.caja)] for p in ps if clave(p.caja) in puntajes]
    return bool(zs) and sum(zs) / len(zs) >= umbral


def negritas_de_grupo(lineas: list, estilos: dict | None, clave, em_px: float) -> set[int]:
    """``id`` de las líneas que deben ir en negrita porque su GRUPO lo está.

    Dos grupos: la columna de rótulos (líneas de <= 4 palabras alineadas a la izquierda que terminan en «:» o tienen
    pareja a su derecha en la misma fila) y la fila de encabezado (>= 3 líneas cortas en la misma fila con líneas
    debajo). Si >= 60 % del grupo tiene negrita (o trazo por encima de ``_Z_NEGRITA_GRUPO``), todo el grupo sale en
    negrita: un rótulo a medias («NIT» en negrita y «del cliente:» no) nunca queda mezclado."""
    if not estilos:
        return set()
    puntajes = getattr(estilos, "puntajes", None) or {}
    vivas = [ln for ln in lineas if ln.texto.strip() and _palabras(ln)]
    cortas = [ln for ln in vivas if len(ln.texto.split()) <= _MAX_PALABRAS_ROTULO]
    resultado: set[int] = set()

    def aplicar(grupo: list) -> None:
        if len(grupo) < _MIN_GRUPO:
            return
        marcas = [_negrita_de_linea(ln, estilos, puntajes, clave, _Z_NEGRITA_GRUPO) for ln in grupo]
        # evidencia dura mínima: al menos una palabra en negrita estimada, o el grupo entero por encima del umbral relajado
        if sum(marcas) >= _MAYORIA_GRUPO * len(grupo):
            resultado.update(id(ln) for ln in grupo)

    # --- columna de rótulos
    def es_rotulo(ln) -> bool:
        if ln.texto.rstrip().endswith(":"):
            return True
        if _es_numerica(ln.texto) or sum(c.isalpha() for c in ln.texto) < 3:
            return False
        x1 = extremos_x(ln)[1]
        return any(o is not ln and _misma_fila(ln, o) and extremos_x(o)[0] > x1 for o in vivas)

    rotulos = [ln for ln in cortas if es_rotulo(ln)]
    for g in _grupos([(extremos_x(ln)[0], ln) for ln in rotulos], _ENLACE_EM * em_px):
        aplicar([ln for _, ln in g])
    # --- fila de encabezado
    vistas: set[int] = set()
    for ln in cortas:
        if id(ln) in vistas:
            continue
        fila = [o for o in cortas if _misma_fila(ln, o)]
        vistas.update(id(o) for o in fila)
        if len(fila) < _MIN_GRUPO:
            continue
        y_fila = max(o.caja[3] for o in fila)
        alto = median(o.caja[3] - o.caja[1] for o in fila)
        debajo = [o for o in vivas if y_fila < o.caja[1] + alto and o.caja[1] < y_fila + 3.0 * alto and not _misma_fila(ln, o)]
        con_columna = [o for o in fila
                       if any(extremos_x(d)[0] <= extremos_x(o)[1] and extremos_x(d)[1] >= extremos_x(o)[0] for d in debajo)]
        if len(con_columna) >= _MIN_GRUPO:
            aplicar(con_columna)
    return resultado


def holguras(lineas: list, ancho_px: float, em_px: float) -> dict[int, tuple[float, float]]:
    """``{id(línea): (libre_izq_px, libre_der_px)}``: espacio que la caja puede ganar a cada lado sin salir de los márgenes
    de la página (simétricos: el menor de los dos) ni pisar a otra línea de la misma fila (con un respiro de 0.5 em)."""
    vivas = [ln for ln in lineas if ln.texto.strip()]
    if not vivas:
        return {}
    margen = max(0.0, min(min(extremos_x(ln)[0] for ln in vivas), ancho_px - max(extremos_x(ln)[1] for ln in vivas)))
    salida = {}
    for ln in vivas:
        x0, x1 = extremos_x(ln)
        izq, der = x0 - margen, (ancho_px - margen) - x1
        for o in vivas:
            if o is ln:
                continue
            h = min(ln.caja[3] - ln.caja[1], o.caja[3] - o.caja[1])
            solape = min(ln.caja[3], o.caja[3]) - max(ln.caja[1], o.caja[1])
            if solape < 0.3 * max(h, 1.0):
                continue
            ox0, ox1 = extremos_x(o)
            if ox0 >= x1:
                der = min(der, ox0 - x1 - 0.5 * em_px)
            elif ox1 <= x0:
                izq = min(izq, x0 - ox1 - 0.5 * em_px)
        salida[id(ln)] = (max(0.0, izq), max(0.0, der))
    return salida
