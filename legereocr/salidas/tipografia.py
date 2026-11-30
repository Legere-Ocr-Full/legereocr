"""Tipografia estimada desde la imagen: negrita y cursiva por palabra, serif/sans por pagina, y las
metricas AFM (base-14) para dibujarlas con un ancho fiel.

Compartido por el Word (``maqueta``) y el PDF transcrito. Todo se mide sobre la imagen corregida con las
cajas de palabra del OCR; nada depende del contenido.

* **Negrita**: ancho de trazo = MASA de tinta / PERIMETRO de la mascara. La masa (suma del oscurecimiento
  frente al fondo local) se conserva al desenfocar y bajo JPEG; el perimetro de la mascara casi no cambia.
  El cociente (area/perimetro de la mascara, el estimador viejo) crece con el desenfoque y daba negritas
  falsas en una foto con enfoque variable. Se compara con la mediana de la pagina (trazo / em).
* **Cursiva**: inclinacion media de los bordes casi verticales (tensor de gradientes del gris, no de la
  mascara): robusta al desenfoque. Cursiva = mucho mas inclinada que la mediana de la pagina.
* **Serif / sans**: histograma de orientacion de los gradientes de las palabras regulares (los remates
  horizontales de una serif cargan el contenedor de 90 grados); regresion logistica entrenada con el
  banco sintetico (``benchmark/tipografia``), validada dejando una fuente fuera.
"""
from __future__ import annotations
from .. import _entorno

from statistics import median

from legereocr.salidas._afm_times import TIMES_ASCII, TIMES_EXTRA

_ANCHO_MONO_MIL = 600.0                      # Courier: 0.6 em por caracter

# --------------------------------------------------------------------------------------------------
# Metricas AFM
# --------------------------------------------------------------------------------------------------


def _clave_times(negrita: bool, cursiva: bool) -> str:
    return ("B" if negrita else "") + ("I" if cursiva else "") or "R"


def ancho_times(texto: str, negrita: bool = False, cursiva: bool = False) -> float:
    """Ancho AFM de ``texto`` en Times (milesimas de em); lo que no trae toma el ancho de la 'n'."""
    k = _clave_times(negrita, cursiva)
    asc, ext = TIMES_ASCII[k], TIMES_EXTRA[k]
    total = 0.0
    for c in texto:
        o = ord(c)
        if 32 <= o <= 126:
            total += asc[o - 32]
        else:
            total += ext.get(c, 500)
    return total


def ancho_courier(texto: str) -> float:
    return _ANCHO_MONO_MIL * len(texto)


def base14(familia: str, negrita: bool, cursiva: bool) -> str:
    """Nombre base-14 de la familia (``sans`` | ``serif`` | ``mono``) con su peso e inclinacion."""
    if familia == "serif":
        return {(False, False): "Times-Roman", (True, False): "Times-Bold",
                (False, True): "Times-Italic", (True, True): "Times-BoldItalic"}[(bool(negrita), bool(cursiva))]
    if familia == "mono":
        return {(False, False): "Courier", (True, False): "Courier-Bold",
                (False, True): "Courier-Oblique", (True, True): "Courier-BoldOblique"}[(bool(negrita), bool(cursiva))]
    return {(False, False): "Helvetica", (True, False): "Helvetica-Bold",
            (False, True): "Helvetica-Oblique", (True, True): "Helvetica-BoldOblique"}[(bool(negrita), bool(cursiva))]


# --------------------------------------------------------------------------------------------------
# Medidor de pagina
# --------------------------------------------------------------------------------------------------

_SEL_FRAC = 0.25            # un borde cuenta para la inclinacion si su gradiente supera esta fraccion del maximo local
_SEL_VERT = 0.9             # ... y es mas vertical que horizontal (|gy| < 0.9 |gx|)


LETRAS_DIAGONALES = frozenset("AVWXYZKMNRQvwxyzk/\\")
CURSIVA_DEN0 = 3e7             # evidencia a partir de la cual una palabra pesa entera en la decision de cursiva
CURSIVA_CAMBIO = 2.0           # costo (nats) de cambiar de estilo dentro del renglon
CURSIVA_ARRANQUE = 2.0         # costo de abrir el renglon en cursiva
_CUR_MU_I, _CUR_SD_I, _CUR_SD_R = -0.13, 0.04, 0.025   # inclinacion cursiva / regular (menos la mediana de la pagina)


def _ancho_helv():
    from legereocr.salidas.pdf_transcrito import _ANCHOS_HELV
    return _ANCHOS_HELV


def _suma(integral, caja) -> float:
    x0, y0, x1, y1 = (int(round(v)) for v in caja)
    alto, ancho = integral.shape[0] - 1, integral.shape[1] - 1
    x0 = max(0, x0); y0 = max(0, y0); x1 = min(ancho, x1); y1 = min(alto, y1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return float(integral.item(y1, x1) - integral.item(y0, x1) - integral.item(y1, x0) + integral.item(y0, x0))


class _Banda:
    """Mapas de una franja de la pagina (``recorte`` = franja + margen; ``nucleo`` = donde los mapas son exactos)."""

    __slots__ = ("oy", "ox", "ny0", "ny1", "nx0", "nx1", "masa", "perim", "sel_num", "sel_den", "gx", "gy",
                 "color", "_fondo3")

    def contiene(self, x0, y0, x1, y1) -> bool:
        return self.nx0 <= x0 and x1 <= self.nx1 and self.ny0 <= y0 and y1 <= self.ny1

    def fondo3(self):
        """Papel local por canal (cierre 25x25 del color), calculado al primer uso."""
        if self._fondo3 is None:
            import cv2
            self._fondo3 = cv2.morphologyEx(self.color, cv2.MORPH_CLOSE,
                                            cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        return self._fondo3


_PERFIL_LETRAS: dict = {}


def _perfil_letras(texto: str, mono: bool):
    """``(ancho total, acumulados, aptas)`` de las letras de ``texto`` para repartir las columnas de la palabra."""
    clave = (texto, mono)
    r = _PERFIL_LETRAS.get(clave)
    if r is None:
        import numpy as np

        if mono:
            anchos = [1.0] * len(texto)
        else:
            tabla = _ancho_helv()
            anchos = [float(tabla[ord(c) - 32]) if 32 <= ord(c) <= 126 else 556.0 for c in texto]
        acum = [0.0]
        for w in anchos:
            acum.append(acum[-1] + w)
        r = (sum(anchos), np.array(acum), np.array([c.isalpha() and c not in LETRAS_DIAGONALES for c in texto]))
        if len(_PERFIL_LETRAS) > 20000:
            _PERFIL_LETRAS.clear()
        _PERFIL_LETRAS[clave] = r
    return r


class Medidor:
    """Mapas integrales de la pagina para medir trazo e inclinacion de cualquier caja en O(1).

    Los mapas se calculan por franjas de renglones (``preparar``: solo donde hay texto, mas el margen que piden los
    filtros) o, sin ``preparar``, sobre la pagina entera la primera vez que se pregunta."""

    def __init__(self, imagen, mascara=None, tam_ref: float = 20.0, *, fondo=None):
        import cv2

        self._fondo_pagina = fondo        # cierre 25x25 del gris de la pagina, si quien llama ya lo calculo
        self._gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
        self._color = imagen if imagen.ndim == 3 else None
        if mascara is None:
            from legereocr.salidas.maqueta import _tinta
            mascara = _tinta(imagen)
        self._mascara = mascara
        self.forma = self._gris.shape
        self._k = int(max(9, min(41, round(tam_ref * 0.9)))) | 1
        self._halo = max(13, self._k // 2 + 4)       # cierre 25x25 (12) y blur + Sobel + maximo local (3 + 1 + k/2)
        self._bandas: list = []

    # -- franjas
    def _caja_int(self, caja):
        alto, ancho = self.forma
        x0, y0, x1, y1 = (int(round(v)) for v in caja)
        return max(0, x0), max(0, y0), min(ancho, x1), min(alto, y1)

    def preparar(self, cajas) -> None:
        """Calcula los mapas solo en las franjas de renglones que cubren ``cajas`` (una vez; despues, cajas fuera de
        ellas se resuelven con su propia franja)."""
        if self._bandas:
            return
        rects = []
        for c in cajas:
            x0, y0, x1, y1 = self._caja_int(c)
            if x1 > x0 and y1 > y0:
                rects.append([y0, y1, x0, x1])
        rects.sort()
        hueco = 2 * self._halo
        filas: list = []                                 # franjas de renglones: [y0, y1, [rects]]
        for r in rects:
            if filas and r[0] <= filas[-1][1] + hueco:
                filas[-1][1] = max(filas[-1][1], r[1])
                filas[-1][2].append(r)
            else:
                filas.append([r[0], r[1], [r]])
        grupos: list = []
        for _y0, _y1, rs in filas:                       # dentro de cada franja, columnas separadas por un hueco
            rs.sort(key=lambda r: r[2])
            cols: list = []
            for r in rs:
                if cols and r[2] <= cols[-1][3] + hueco:
                    g = cols[-1]
                    g[0] = min(g[0], r[0]); g[1] = max(g[1], r[1]); g[3] = max(g[3], r[3])
                else:
                    cols.append(list(r))
            grupos.extend(cols)
        self._bandas = [self._construir(*g) for g in grupos]

    def _construir(self, y0, y1, x0, x1) -> _Banda:
        import cv2
        import numpy as np

        alto, ancho = self.forma
        h = self._halo
        cy0, cy1 = max(0, y0 - h), min(alto, y1 + h)
        cx0, cx1 = max(0, x0 - h), min(ancho, x1 + h)
        b = _Banda()
        b.oy, b.ox = cy0, cx0
        b.ny0 = 0 if cy0 == 0 else cy0 + h
        b.ny1 = alto if cy1 == alto else cy1 - h
        b.nx0 = 0 if cx0 == 0 else cx0 + h
        b.nx1 = ancho if cx1 == ancho else cx1 - h
        gris = np.ascontiguousarray(self._gris[cy0:cy1, cx0:cx1])
        mascara = self._mascara[cy0:cy1, cx0:cx1]
        if mascara.dtype != np.uint8:
            mascara = (mascara > 0).astype(np.uint8) * 255
        b.color = self._color[cy0:cy1, cx0:cx1] if self._color is not None else None
        b._fondo3 = None
        area = gris.shape[0] * gris.shape[1]
        prof = cv2.CV_32S if area * 255 < 2 ** 31 - 1 else cv2.CV_64F
        # masa de tinta: oscurecimiento frente al fondo (numeros enteros: aritmetica de 8 bits saturada)
        if self._fondo_pagina is not None:
            fondo = np.ascontiguousarray(self._fondo_pagina[cy0:cy1, cx0:cx1])
        else:
            fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
        oscuro = cv2.subtract(fondo, gris)
        dil = cv2.dilate(mascara, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        b.masa = cv2.integral(cv2.bitwise_and(oscuro, oscuro, mask=dil), sdepth=prof)
        mk = (mascara > 0).astype(np.uint8)
        er = cv2.erode(mk, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
        b.perim = cv2.integral(mk - er, sdepth=cv2.CV_32S)
        # inclinacion: tensor de gradientes del gris con umbral local (el desenfoque varia dentro de una foto)
        nuc = cv2.getGaussianKernel(7, 0.8, cv2.CV_32F)
        g = cv2.sepFilter2D(gris, cv2.CV_32F, nuc, nuc)             # desenfoque de 0.8 px sin pasar por un mapa float aparte
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        b.gx, b.gy = gx, gy
        # todo sobre cuadrados (sin raiz): mag > f * local  <=>  mag^2 > f^2 * local^2 ; |gy| < v |gx|  <=>  gy^2 < v^2 gx^2
        gx2, gy2 = cv2.multiply(gx, gx), cv2.multiply(gy, gy)
        mag2 = cv2.add(gx2, gy2)
        local2 = cv2.dilate(mag2, np.ones((self._k, self._k), np.uint8))
        sel = cv2.compare(mag2, local2 * np.float32(_SEL_FRAC ** 2), cv2.CMP_GT)
        cv2.bitwise_and(sel, cv2.compare(local2, 12.0 ** 2, cv2.CMP_GT), dst=sel)
        cv2.bitwise_and(sel, cv2.compare(gy2, gx2 * np.float32(_SEL_VERT ** 2), cv2.CMP_LT), dst=sel)
        num = np.zeros_like(gx)
        prod = cv2.multiply(gx, gy, scale=-1.0)
        cv2.bitwise_and(prod, prod, dst=num, mask=sel)
        den = np.zeros_like(gx)
        cv2.bitwise_and(gx2, gx2, dst=den, mask=sel)
        b.sel_num = cv2.integral(num, sdepth=cv2.CV_64F)
        b.sel_den = cv2.integral(den, sdepth=cv2.CV_64F)
        return b

    def _ubicar(self, caja):
        """``(franja, (x0, y0, x1, y1))``: la franja que cubre la caja (la crea si hace falta) y la caja recortada a
        la pagina, en enteros de la pagina."""
        x0, y0, x1, y1 = self._caja_int(caja)
        for b in self._bandas:
            if b.contiene(x0, y0, x1, y1):
                return b, (x0, y0, x1, y1)
        alto, ancho = self.forma
        if not self._bandas:                      # sin preparar: la pagina entera, como siempre
            nueva = self._construir(0, alto, 0, ancho)
        else:
            nueva = self._construir(y0, max(y1, y0 + 1), x0, max(x1, x0 + 1))
        self._bandas.append(nueva)
        return nueva, (x0, y0, x1, y1)

    @staticmethod
    def _local(b, caja_int):
        x0, y0, x1, y1 = caja_int
        return x0 - b.ox, y0 - b.oy, x1 - b.ox, y1 - b.oy

    # -- medidas
    def absorcion(self, caja):
        """Absorcion media por canal (B, G, R; 0 = papel, 1 = negro) de los pixeles de tinta mas oscuros de la caja,
        frente al papel LOCAL de cada canal (un papel amarillento o una luz desigual no tiñen la tinta). Escala igual
        con el desenfoque (mezcla lineal con el papel), asi que su matiz y su saturacion se conservan.
        ``None`` sin imagen en color o con muy poca tinta."""
        return self.absorcion_lote([caja])[0]

    def absorcion_lote(self, cajas, trozo: int = 400) -> list:
        """``absorcion`` de muchas cajas con las operaciones sobre pixeles hechas de una vez (en trozos de cajas)."""
        salida: list = [None] * len(cajas)
        if self._color is None:
            return salida
        import cv2
        import numpy as np

        for ini in range(0, len(cajas), trozo):
            idx, regs, largos = [], [], []
            for i in range(ini, min(len(cajas), ini + trozo)):
                x0, y0, x1, y1 = self._caja_int(cajas[i])
                if x1 - x0 < 4 or y1 - y0 < 4 or (x1 - x0) * (y1 - y0) < 12:
                    continue
                b, ci = self._ubicar(cajas[i])
                idx.append(i); regs.append((b, self._local(b, ci))); largos.append((x1 - x0) * (y1 - y0))
            if not idx:
                continue
            pix = np.empty((sum(largos), 3), np.uint8)
            fon = np.empty_like(pix)
            o = 0
            for (b, (lx0, ly0, lx1, ly1)), n in zip(regs, largos):       # una sola copia de cada region
                forma = (ly1 - ly0, lx1 - lx0, 3)
                pix[o:o + n].reshape(forma)[...] = b.color[ly0:ly1, lx0:lx1]
                fon[o:o + n].reshape(forma)[...] = b.fondo3()[ly0:ly1, lx0:lx1]
                o += n
            # el cierre es extensivo (papel >= pixel): la razon pixel/papel cae en [0, 1] sin recortar
            cociente = cv2.divide(pix, cv2.max(fon, 1), dtype=cv2.CV_32F)
            a = np.float32(1.0) - cociente
            lum = a @ np.full(3, 1.0 / 3.0, np.float32)
            o = 0
            for i, n in zip(idx, largos):
                k = max(8, int(n * 0.12))
                top = np.argpartition(lum[o:o + n], -k)[-k:]
                v = a[o:o + n][top].mean(axis=0)
                o += n
                if float(v.max()) >= 0.12:
                    salida[i] = v
        return salida

    def trazo(self, caja) -> float | None:
        """Grosor de trazo (px) como masa de tinta / semiperimetro: estable al desenfoque y al JPEG."""
        b, ci = self._ubicar(caja)
        loc = self._local(b, ci)
        masa = _suma(b.masa, loc)
        per = _suma(b.perim, loc)
        if per < 12:
            return None
        return 2.0 * masa / (per * 255.0) if masa > 0 else None

    def histograma(self, caja):
        """Energia de los gradientes (magnitud al cuadrado) por orientacion en 8 contenedores de 22.5 grados
        (0 = borde vertical, 4 = borde horizontal); ``None`` si la caja es diminuta."""
        import numpy as np

        x0, y0, x1, y1 = self._caja_int(caja)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        b, ci = self._ubicar(caja)
        lx0, ly0, lx1, ly1 = self._local(b, ci)
        gx = b.gx[ly0:ly1, lx0:lx1]
        gy = b.gy[ly0:ly1, lx0:lx1]
        m2 = gx * gx + gy * gy
        ang = np.arctan2(gy, gx) % np.pi
        h = np.bincount(np.minimum((ang / (np.pi / 8)).astype(int), 7).ravel(), weights=m2.ravel(), minlength=8)
        return h if h.sum() > 0 else None

    def histograma_suma(self, cajas, trozo: int = 400):
        """``(suma de histogramas, cuantas cajas aportan)``: lo mismo que sumar ``histograma`` de cada caja."""
        import cv2
        import numpy as np

        total = np.zeros(8)
        n = 0
        for ini in range(0, len(cajas), trozo):
            gxs, gys, largos = [], [], []
            for c in cajas[ini:ini + trozo]:
                x0, y0, x1, y1 = self._caja_int(c)
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                b, ci = self._ubicar(c)
                lx0, ly0, lx1, ly1 = self._local(b, ci)
                gxs.append(b.gx[ly0:ly1, lx0:lx1].ravel()); gys.append(b.gy[ly0:ly1, lx0:lx1].ravel())
                largos.append(gxs[-1].size)
            if not largos:
                continue
            mag, ang = cv2.cartToPolar(np.concatenate(gxs), np.concatenate(gys))      # angulo en [0, 2 pi)
            m2 = (mag * mag).ravel()
            cont = (ang.ravel() * np.float32(8.0 / np.pi)).astype(np.intp) & 7        # contenedor de 22.5 grados mod 180
            total += np.bincount(cont, weights=m2, minlength=8)
            ini_o = np.concatenate([[0], np.cumsum(largos)[:-1]])
            n += int((np.add.reduceat(m2, ini_o) > 0).sum())
        return total, n

    def inclinacion(self, caja) -> float | None:
        """Desplazamiento horizontal por unidad de altura de los bordes verticales (negativo = a la derecha)."""
        b, ci = self._ubicar(caja)
        loc = self._local(b, ci)
        den = _suma(b.sel_den, loc)
        if den < 2000.0:
            return None
        return _suma(b.sel_num, loc) / den

    def inclinacion_texto(self, caja, texto: str, mono: bool = False) -> tuple[float | None, float]:
        """Inclinacion midiendo SOLO las columnas de las letras de trazo vertical (se conoce el texto del OCR).

        Las diagonales de A V W X Y Z K M N R Q (y v w x y z k) caen a 20-40 grados de la vertical y se miden como
        «cursiva» (o como lo contrario) en una palabra recta: las siglas en mayuscula salian cursivas falsas. Las
        columnas se reparten con los anchos Helvetica (iguales en monoespaciada). Devuelve ``(inclinacion, evidencia)``;
        la evidencia (suma de gx^2 de los bordes usados) pesa la confianza en la palabra."""
        import numpy as np

        total, cum, aptas = _perfil_letras(texto, mono)
        x0, y0, x1, y1 = caja
        if total <= 0 or x1 <= x0:
            return None, 0.0
        X0, Y0, X1, Y1 = self._caja_int(caja)
        if Y1 <= Y0 or X1 <= X0 or not aptas.any():
            return None, 0.0
        b, ci = self._ubicar(caja)
        bordes = np.clip(np.rint(x0 + (x1 - x0) * cum / total), X0, X1).astype(np.intp) - b.ox
        ya, yb = Y0 - b.oy, Y1 - b.oy
        xa, xb = bordes[:-1][aptas], bordes[1:][aptas]
        num = float((b.sel_num[yb, xb] - b.sel_num[ya, xb] - b.sel_num[yb, xa] + b.sel_num[ya, xa]).sum())
        den = float((b.sel_den[yb, xb] - b.sel_den[ya, xb] - b.sel_den[yb, xa] + b.sel_den[ya, xa]).sum())
        return (num / den if den >= 2000.0 else None), den


# --------------------------------------------------------------------------------------------------
# Decision por palabra
# --------------------------------------------------------------------------------------------------

NEGRITA_MIN = 0.15           # la negrita pide al menos +15 % de trazo frente a su vecindad ...
NEGRITA_K = 8.0              # ... y K desviaciones de la dispersion de las palabras regulares de la pagina
NEGRITA_VECINDAD = 8.0       # vecindad = renglones a menos de 8 em de distancia vertical y letra de tamano parecido
CURSIVA_DIF = -0.065         # inclinacion menos la mediana de la pagina
MIN_LETRAS = 3
_NEGRITA_CORTO_MAX = 3         # un rótulo de hasta 3 palabras con evidencia ...
_NEGRITA_RENGLON_CORTO = 0.5   # ... va todo en negrita si la mitad lo está (una palabra borrosa no parte «Fecha de emisión»)


def _letras(texto: str) -> int:
    return len(texto.strip(",.:;()[]\"'"))


def _evidencia_cursiva(texto: str) -> bool:
    """Palabra apta para medir la inclinacion: letras, sin cifras ni barras (sus diagonales no son cursiva)."""
    return sum(c.isalpha() for c in texto) >= MIN_LETRAS and not any(c.isdigit() or c in "/|" for c in texto)


def _propagar(marcas: list, previa0: bool = False, ambas: bool = True) -> list:
    """Palabras sin evidencia (cortas) heredan el estado de sus vecinas (solo si coinciden por ambos lados)."""
    previa = previa0
    for i, m in enumerate(marcas):
        if m is None:
            sig = next((x for x in marcas[i + 1:] if x is not None), previa)
            marcas[i] = (previa and sig) if (previa != sig) else previa
        previa = marcas[i]
    return marcas


def _cursiva_renglon(medidas: list, sd_r: float = _CUR_SD_R) -> list:
    """Cursiva de las palabras de un renglon (``(inclinacion - mediana, evidencia)`` o ``None``).

    La inclinacion de UNA palabra corta o de pocos trazos no es fiable (siglas, letras redondas): cada palabra aporta
    una razon de verosimilitud (cursiva frente a regular) ponderada por su evidencia, y el estilo cambia dentro del
    renglon solo si lo paga (Viterbi de dos estados sobre las palabras CON medida: la cursiva real va en tramos, no
    en palabras sueltas). Las palabras sin medida (cortas, cifras) heredan el estilo solo si sus vecinas con medida
    coinciden por ambos lados (``_propagar``)."""
    import math

    idx = [k for k, m in enumerate(medidas) if m is not None]
    if not idx:
        return [False] * len(medidas)
    e = []
    for k in idx:
        d, den = medidas[k]
        llr = (-(d - _CUR_MU_I) ** 2 / (2 * _CUR_SD_I ** 2) - math.log(_CUR_SD_I))             - (-(d ** 2) / (2 * sd_r ** 2) - math.log(sd_r))
        e.append(llr * min(1.0, den / CURSIVA_DEN0))
    sc = [0.0, e[0] - CURSIVA_ARRANQUE]
    atras = [(0, 1)]
    for j in range(1, len(e)):
        nuevo, vino = [0.0, 0.0], [0, 0]
        for st in (0, 1):
            queda, cambia = sc[st], sc[1 - st] - CURSIVA_CAMBIO
            nuevo[st], vino[st] = (queda, st) if queda >= cambia else (cambia, 1 - st)
        nuevo[1] += e[j]
        sc = nuevo
        atras.append(tuple(vino))
    st = 0 if sc[0] >= sc[1] else 1
    camino = [False] * len(e)
    for j in range(len(e) - 1, -1, -1):
        camino[j] = bool(st)
        st = atras[j][st]
    marcas = [None] * len(medidas)
    for k, v in zip(idx, camino):
        marcas[k] = v
    return _propagar(marcas)


COLOR_SAT_MIN = 0.25         # saturacion minima de la absorcion (max-min)/max: el negro escaneado o con luz de color < 0.18
COLOR_SAT_NEUTRA = 0.12      # un gris exige saturacion menor aun (entre las dos: color a medias por JPEG, no se emite)
COLOR_GRIS_MAX = 0.0         # APAGADO: el gris (menos del x % de la absorcion de la vecindad) acierta en el banco sintetico pero
                             # en una foto el desenfoque regional da grises falsos en texto negro (uv: 1-2 % de las palabras)
COLOR_VECINOS_MIN = 8
COLOR_SAT_DEBIL = 0.17       # un color a medias (JPEG dilata la crominancia) solo se emite si su fila o su columna lo confirma
COLOR_COS_MIN = 0.9          # ... y su tono (coseno de la crominancia) coincide con el de las palabras seguras del grupo
COLOR_FILA_MIN = 3           # una fila sin palabra segura necesita al menos tantas palabras de croma a medias del mismo tono ...
COLOR_FILA_FRAC = 0.8        # ... que sean casi todas las medidas de la fila ...
COLOR_FILA_PAGINA = 0.25     # ... y que no sean mas de la cuarta parte de la pagina
COLOR_COL_MIN = 2            # palabras seguras que confirman una columna (una fila basta con una)
COLOR_AGRUPAR = 60.0         # colores a menos de esta distancia RGB son el mismo color de la pagina


def colorear(frags, medidor) -> None:
    """Rellena ``f.color`` (``None`` o ``(r, g, b)`` por palabra): el color de la tinta de la palabra cuando es
    claramente distinto del texto neutro de la pagina (saturado, o un gris mas claro que el de su vecindad).

    La absorcion se mide contra el papel local de cada canal (``Medidor.absorcion``) y se divide entre la del
    texto neutro vecino (renglones cercanos de letra parecida): el desenfoque oscurece por igual a los dos."""
    import numpy as np

    for f in frags:
        f.color = [None] * len(f.palabras)
    if medidor is None or getattr(medidor, "_color", None) is None:
        return
    cand = [(f, k, caja) for f in frags if f.em > 0
            for k, (texto, caja) in enumerate(f.palabras) if _letras(texto) >= MIN_LETRAS]
    if hasattr(medidor, "absorcion_lote"):
        absorciones = medidor.absorcion_lote([c[2] for c in cand])
    else:
        absorciones = [medidor.absorcion(c[2]) for c in cand]
    filas = []                                           # (f, k, absorcion, saturacion, media)
    for (f, k, _caja), a in zip(cand, absorciones):
        if a is not None:
            filas.append((f, k, a, float((a.max() - a.min()) / max(a.max(), 1e-6)), float(a.mean())))
    if len(filas) < COLOR_VECINOS_MIN:
        return
    neutras = [r for r in filas if r[3] < COLOR_SAT_DEBIL]
    glob = float(np.percentile([r[4] for r in (neutras or filas)], 85))
    n_base = np.array([r[0].base for r in neutras])
    n_em = np.array([r[0].em for r in neutras])
    n_media = np.array([r[4] for r in neutras])
    refs: dict = {}                                      # la referencia es de la VECINDAD del renglon, no de la palabra
    hallados = []
    debiles = []                                         # (f, k, a, rgb): saturacion entre COLOR_SAT_DEBIL y COLOR_SAT_MIN
    for f, k, a, sat, media in filas:
        ref = refs.get(id(f))
        if ref is None:
            vec = n_media[(np.abs(n_base - f.base) < NEGRITA_VECINDAD * f.em) & (np.abs(n_em / f.em - 1.0) < 0.2)]
            ref = refs[id(f)] = float(np.median(vec)) if len(vec) >= COLOR_VECINOS_MIN else glob
        if ref <= 0.05:
            continue
        if sat >= COLOR_SAT_DEBIL:
            real = a / ref * 0.97
            if real.max() > 0.97:                        # reescala conservando el tono: recortar canal a canal lo vuelve negro
                real = real * (0.97 / float(real.max()))
            real = np.clip(real, 0.0, 1.0)
        elif sat < COLOR_SAT_NEUTRA and media / ref <= COLOR_GRIS_MAX:
            real = np.full(3, min(1.0, media / ref * 0.97))
        else:
            continue
        rgb = tuple(int(round(255.0 * (1.0 - float(v)))) for v in real[::-1])        # BGR -> RGB
        if sat >= COLOR_SAT_MIN or sat < COLOR_SAT_NEUTRA:
            hallados.append((f, k, rgb))
        else:
            debiles.append((f, k, a, rgb))
    centros: list[list] = []                              # [suma r, suma g, suma b, n]
    asigna = []
    for f, k, rgb in hallados:
        for j, c in enumerate(centros):
            m = [c[i] / c[3] for i in range(3)]
            if sum((rgb[i] - m[i]) ** 2 for i in range(3)) ** 0.5 < COLOR_AGRUPAR:
                break
        else:
            centros.append([0.0, 0.0, 0.0, 0])
            j = len(centros) - 1
        for i in range(3):
            centros[j][i] += rgb[i]
        centros[j][3] += 1
        asigna.append(j)
    for (f, k, _rgb), j in zip(hallados, asigna):
        c = centros[j]
        f.color[k] = tuple(int(round(c[i] / c[3])) for i in range(3))
    _confirmar_por_grupo(frags, hallados, debiles, filas)
    _color_de_cortas(frags)


def _croma(a):
    import numpy as np
    v = np.asarray(a, dtype=np.float64)
    return v - v.mean()


def _confirmar_por_grupo(frags, hallados, debiles, filas) -> None:
    """Un color a medias (saturacion entre ``COLOR_SAT_DEBIL`` y ``COLOR_SAT_MIN``) se emite solo si su fila (misma
    linea base) o su columna (mismo borde izquierdo) tiene palabras seguras del MISMO tono: un encabezado azul sobre
    fondo celeste y fotografiado queda de un solo color, y un gris con luz de color suelto no se pinta.
    Las palabras que se miden neutras (< ``COLOR_SAT_DEBIL``) no cambian nunca."""
    import numpy as np
    if not debiles:
        return
    seguras = []                                         # (f, k, croma BGR, color emitido, x0)
    for f, k, rgb in hallados:
        col = f.color[k]
        if col is None:
            continue
        v = np.array([255 - col[2], 255 - col[1], 255 - col[0]], dtype=np.float64)
        seguras.append((f, k, _croma(v), col, f.palabras[k][1][0]))
    for f, k, a, _rgb in debiles:
        ca = _croma(a)
        na = float(np.linalg.norm(ca))
        if na < 1e-9:
            continue
        x0 = f.palabras[k][1][0]
        for modo, minimo in (("fila", 1), ("columna", COLOR_COL_MIN)):
            grupo = []
            for g, j, cs, col, gx in seguras:
                if abs(g.em / f.em - 1.0) > 0.2:
                    continue
                if modo == "fila":
                    if abs(g.base - f.base) >= 0.6 * f.em:
                        continue
                elif abs(gx - x0) >= 0.8 * f.em or g is f:
                    continue
                if float(ca @ cs) / (na * max(float(np.linalg.norm(cs)), 1e-9)) >= COLOR_COS_MIN:
                    grupo.append(col)
            if len(grupo) >= minimo:
                f.color[k] = tuple(int(round(float(np.median([c[i] for c in grupo])))) for i in range(3))
                break
    _filas_debiles(debiles, filas)


def _filas_debiles(debiles, filas) -> None:
    """Una fila donde casi todas las palabras medidas tienen el mismo croma a medias (un encabezado de color de
    una tabla fotografiada, sin palabra segura al lado) tambien se emite. No actua si el croma a medias es de media
    pagina (una luz de color): ahi no es un grupo sino el papel."""
    import numpy as np
    if len(debiles) < COLOR_FILA_MIN or len(debiles) > COLOR_FILA_PAGINA * len(filas):
        return
    pend = [d for d in debiles if d[0].color[d[1]] is None]
    usados: set = set()
    for i, (f, k, a, rgb) in enumerate(pend):
        if i in usados:
            continue
        fila = [j for j, (g, _j, _a, _r) in enumerate(pend)
                if abs(g.base - f.base) < 0.6 * f.em and abs(g.em / f.em - 1.0) < 0.2 and j not in usados]
        ca = _croma(a)
        na = float(np.linalg.norm(ca))
        if na < 1e-9:
            continue
        grupo = [j for j in fila if float(ca @ _croma(pend[j][2])) / (na * max(float(np.linalg.norm(_croma(pend[j][2]))), 1e-9)) >= COLOR_COS_MIN]
        medidas = sum(1 for r in filas if abs(r[0].base - f.base) < 0.6 * f.em and abs(r[0].em / f.em - 1.0) < 0.2)
        if len(grupo) < COLOR_FILA_MIN or len(grupo) < COLOR_FILA_FRAC * medidas:
            continue
        col = tuple(int(round(float(np.median([pend[j][3][c] for j in grupo])))) for c in range(3))
        for j in grupo:
            pend[j][0].color[pend[j][1]] = col
            usados.add(j)


def _color_de_cortas(frags) -> None:
    """Una palabra de menos de ``MIN_LETRAS`` letras no se mide: toma el color de su renglon si todas las palabras
    medidas de este lo comparten («V. unitario» sale de un color)."""
    for f in frags:
        med = [k for k, (t, _c) in enumerate(f.palabras) if _letras(t) >= MIN_LETRAS]
        cols = {f.color[k] for k in med}
        if not med or len(cols) != 1 or None in cols:
            continue
        col = next(iter(cols))
        for k, (t, _c) in enumerate(f.palabras):
            if k not in med and f.color[k] is None and _letras(t) >= 1:
                f.color[k] = col


def _numerica(texto: str) -> bool:
    """Palabra de cifras (importes, fechas, códigos): su trazo/em es más alto que el de las letras a igual peso."""
    c = [ch for ch in texto if ch.isalnum()]
    return bool(c) and sum(ch.isdigit() for ch in c) >= 0.5 * len(c)


def _puntaje_trazo(frags, tr) -> list:
    """Trazo/em de cada palabra frente a la mediana de su VECINDAD (renglones cercanos de letra parecida; si hay
    pocas, la de la pagina): el desenfoque de una foto cambia de una zona a otra y la pagina entera no sirve."""
    filas = []                                   # (base, em, mediana de trazo/em del fragmento)
    todos = [t for a in tr for t in a if t is not None]
    glob = median(todos)
    for f, a in zip(frags, tr):
        vs = [t for t in a if t is not None]
        filas.append((f.base, f.em, vs))
    puntaje = []
    for k, (f, a) in enumerate(zip(frags, tr)):
        if all(t is None for t in a):
            puntaje.append([None] * len(a))
            continue
        vec = []
        for base, em, vs in filas:
            if abs(base - f.base) < NEGRITA_VECINDAD * f.em and abs(em / f.em - 1.0) < 0.2:
                vec += vs
        ref = median(vec) if len(vec) >= 8 else glob
        puntaje.append([None if t is None else t / ref for t in a])
    return puntaje


# Rótulos débiles: una etiqueta en negrita de una foto (desenfoque, luz desigual) pesa 1.15-1.4 veces su vecindad, bajo
# el umbral que protege la prosa (un umbral menor mete 3x más falsos en el banco). Lo que la distingue de una palabra
# regular con el mismo peso es el CONTEXTO: va en una columna de rótulos alineados a la izquierda, cada uno junto a un
# valor más fino en su mismo renglón, o es un encabezado de letra mayor que el cuerpo.
NEGRITA_DEBIL = 1.12         # peso mínimo de un rótulo débil frente a su vecindad regular
NEGRITA_CONTRASTE = 0.12     # cuánto más fino debe ser el valor que lo acompaña en el renglón
_ROTULO_LETRAS = 5           # letras medidas mínimas (una sigla de 3 letras pesa con mucho ruido)
_ROTULO_COLUMNA = 3          # rótulos que forman una columna
_ROTULO_FRAC = 0.6           # fracción de ellos con valor más fino al lado
_ROTULO_ENCABEZADO = 1.1     # un encabezado es de letra al menos tanto mayor que la del cuerpo


def _peso_de_fragmento(f, zs, cifras: bool = False) -> tuple[float, int]:
    """``(peso medio ponderado por letras, letras medidas)`` de un fragmento; las cifras solo cuentan si ``cifras``."""
    num = den = 0
    for (texto, _c), z in zip(f.palabras, zs):
        if z is not None and (cifras or not _numerica(texto)):
            n = _letras(texto)
            num += z * n
            den += n
    return (num / den if den else 0.0), den


def _rotulos_debiles(frags, puntaje) -> None:
    """Completa ``f.negrita`` con los rótulos que el umbral estricto dejó fuera (ver arriba): el fragmento entero."""
    if len(frags) < 4:
        return
    pesos = [_peso_de_fragmento(f, zs) for f, zs in zip(frags, puntaje)]
    todos = [_peso_de_fragmento(f, zs, True) for f, zs in zip(frags, puntaje)]       # el valor de al lado sí puede ser una cifra
    em_cuerpo = median(f.em for f in frags if f.em > 0)
    cand = [k for k, (f, (w, n)) in enumerate(zip(frags, pesos))
            if f.em > 0 and n >= _ROTULO_LETRAS and w >= NEGRITA_DEBIL and not all(f.negrita)]
    aceptados = {k for k in cand if frags[k].em >= _ROTULO_ENCABEZADO * em_cuerpo}    # encabezado: letra mayor que el cuerpo
    fuertes = {k for k, f in enumerate(frags) if f.em > 0 and f.negrita and sum(f.negrita) >= 0.5 * len(f.negrita)}
    posibles = sorted(set(cand) | fuertes)
    for k in cand:
        f = frags[k]
        grupo = [j for j in posibles if abs(frags[j].x0 - f.x0) <= 0.6 * f.em and 0.8 <= frags[j].em / f.em <= 1.25]
        if len(grupo) < _ROTULO_COLUMNA:
            continue
        con_valor = contrastan = 0
        for j in grupo:
            g = frags[j]
            vecinos = [i for i, h in enumerate(frags) if i != j and abs(h.base - g.base) <= 0.5 * g.em and h.x0 >= g.x1
                       and todos[i][1] > 0]
            if not vecinos:
                continue
            con_valor += 1
            contrastan += j in fuertes or pesos[j][0] - min(todos[i][0] for i in vecinos) >= NEGRITA_CONTRASTE
        if con_valor >= _ROTULO_COLUMNA and contrastan >= _ROTULO_FRAC * con_valor:
            aceptados.add(k)
    for k in aceptados:
        frags[k].negrita = [True] * len(frags[k].palabras)


def marcar(frags, medidor: "Medidor | None") -> None:
    """Rellena ``f.negrita`` y ``f.cursiva`` (una bandera por palabra) de cada fragmento.

    ``frags``: objetos con ``palabras`` ``[(texto, caja)]`` y ``em`` (px)."""
    if medidor is None:
        for f in frags:
            f.negrita = [False] * len(f.palabras)
            f.cursiva = [False] * len(f.palabras)
            f.color = [None] * len(f.palabras)
        return
    if hasattr(medidor, "preparar"):
        medidor.preparar([caja for f in frags if f.em > 0 for texto, caja in f.palabras if _letras(texto) >= MIN_LETRAS])
    # --- medidas por palabra
    tr: list[list] = []
    inc: list[list] = []
    todos_tr: list[float] = []
    todos_inc: list[float] = []
    for f in frags:
        a, b = [], []
        for texto, caja in f.palabras:
            t = i = None
            if _letras(texto) >= MIN_LETRAS and f.em > 0:
                t = medidor.trazo(caja)
                if t is not None:
                    t = t / f.em
                    todos_tr.append(t)
                i = None
                if _evidencia_cursiva(texto):
                    i, den = medidor.inclinacion_texto(caja, texto, bool(getattr(f, "mono", False)))
                    if i is not None:
                        todos_inc.append(i)
                        i = (i, den)
            a.append(t)
            b.append(i)
        tr.append(a)
        inc.append(b)
    ref_i = median(todos_inc) if len(todos_inc) >= 8 else None
    sd_r = _CUR_SD_R
    if ref_i is not None:       # una foto con perspectiva o desenfoque desigual dispersa mas la inclinacion de lo regular
        sd_r = min(0.05, max(_CUR_SD_R, 1.4826 * median(abs(v - ref_i) for v in todos_inc)))
    puntaje = _puntaje_trazo(frags, tr) if len(todos_tr) >= 8 else None
    umbral = 1.0
    if puntaje is not None:
        planos = sorted(z for zs in puntaje for z in zs if z is not None)
        reg = planos[:max(4, int(0.7 * len(planos)))]
        mr = median(reg)
        sg = 1.4826 * median(abs(z - mr) for z in reg)
        umbral = 1.0 + max(NEGRITA_MIN, NEGRITA_K * sg)
    for k, (f, a, b) in enumerate(zip(frags, tr, inc)):
        # negrita
        if puntaje is not None:
            marcas = [None if z is None else (z >= umbral) for z in puntaje[k]]
            ev = [m for m in marcas if m is not None]
            if ev and sum(ev) / len(ev) >= (_NEGRITA_RENGLON_CORTO if len(ev) <= _NEGRITA_CORTO_MAX else 0.75):
                marcas = [True] * len(marcas)
            f.negrita = _propagar(marcas)
            f.puntaje = list(puntaje[k])
        else:
            f.negrita = [False] * len(f.palabras)
            f.puntaje = [None] * len(f.palabras)
        # cursiva
        if ref_i is not None:
            f.cursiva = _cursiva_renglon([None if i is None else (i[0] - ref_i, i[1]) for i in b], sd_r)
        else:
            f.cursiva = [False] * len(f.palabras)
    if puntaje is not None:
        _rotulos_debiles(frags, puntaje)
    colorear(frags, medidor)


# --------------------------------------------------------------------------------------------------
# Serif / sans de la pagina
# --------------------------------------------------------------------------------------------------

# Regresion logistica sobre el histograma de orientacion (8 contenedores, normalizado) de las palabras
# regulares de la pagina. Entrenada con ``benchmark/tipografia/entrenar_serif.py`` (banco sintetico, 16 fuentes no
# monoespaciadas; dejando una fuente fuera: exactitud media 0.96, la peor 0.68).
_SERIF_MU = [0.21051, 0.0842, 0.06949, 0.10353, 0.10041, 0.08248, 0.09754, 0.25184]
_SERIF_SD = [0.02444, 0.01564, 0.01497, 0.02343, 0.01864, 0.01108, 0.01169, 0.04478]
_SERIF_W = [-2.3381, -3.2794, -0.6748, -2.2204, 1.367, 0.2734, 1.3926, 2.8086]
_SERIF_B = 1.173
SERIF_UMBRAL = 0.6           # con duda se queda en sans (la fuente de siempre)
SERIF_MIN_PALABRAS = 20


def probabilidad_serif(medidor: "Medidor", cajas) -> float | None:
    """Probabilidad de que las palabras (regulares) sean de una fuente con remates; ``None`` si son pocas."""
    import math

    import numpy as np

    if hasattr(medidor, "histograma_suma"):
        total, n = medidor.histograma_suma(list(cajas))
    else:
        total = np.zeros(8)
        n = 0
        for caja in cajas:
            h = medidor.histograma(caja)
            if h is not None:
                total += h
                n += 1
    if n < SERIF_MIN_PALABRAS or total.sum() <= 0:
        return None
    x = total / total.sum()
    z = _SERIF_B + sum(w * (v - m) / s for v, m, s, w in zip(x, _SERIF_MU, _SERIF_SD, _SERIF_W))
    return 1.0 / (1.0 + math.exp(-z))


def familia_de(frags, medidor: "Medidor | None", mono: bool = False) -> str:
    """``sans`` | ``serif`` | ``mono`` de la pagina (tras ``marcar``: solo cuentan las palabras sin negrita ni cursiva)."""
    if mono:
        return "mono"
    if medidor is None:
        return "sans"
    cajas = [caja for f in frags for (t, caja), n, c in zip(f.palabras, f.negrita, f.cursiva)
             if not n and not c and _letras(t) >= MIN_LETRAS]
    p = probabilidad_serif(medidor, cajas)
    return "serif" if (p is not None and p >= SERIF_UMBRAL) else "sans"


# --------------------------------------------------------------------------------------------------
# Pagina completa
# --------------------------------------------------------------------------------------------------

def activa() -> bool:
    """``LEGERE_TIPOGRAFIA=0`` apaga la tipografia estimada (estimadores anteriores; todo en Arial/Helvetica)."""
    import os

    return _entorno.booleano("LEGERE_TIPOGRAFIA", True)


def clave_caja(caja) -> tuple:
    return tuple(round(float(v), 1) for v in caja)


class Estilos(dict):
    """``{caja de palabra: (negrita, cursiva)}`` con ``.colores`` = ``{caja de palabra: (r, g, b)}`` aparte (los
    llamadores que desempaquetan ``(negrita, cursiva)`` no cambian)."""

    colores: dict
    puntajes: dict        # {caja de palabra: trazo/em frente a su vecindad}; lo usa la negrita por grupo

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.colores = {}
        self.puntajes = {}


def _tinta_y_fondo(imagen):
    """``(maqueta._tinta(imagen), cierre 25x25 del gris)``: la misma mascara de tinta, pero entregando tambien el
    papel local que ella calcula por dentro y que el ``Medidor`` necesita."""
    import cv2

    gris = imagen if imagen.ndim == 2 else cv2.cvtColor(imagen, cv2.COLOR_BGR2GRAY)
    fondo = cv2.morphologyEx(gris, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25)))
    norm = cv2.divide(gris, fondo, scale=255)
    _, b = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    alto, ancho = b.shape
    kh = cv2.getStructuringElement(cv2.MORPH_RECT, (max(45, ancho // 40), 1))
    kv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(90, alto // 15)))
    reglas = cv2.bitwise_or(cv2.morphologyEx(b, cv2.MORPH_OPEN, kh), cv2.morphologyEx(b, cv2.MORPH_OPEN, kv))
    reglas = cv2.dilate(reglas, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    b[reglas > 0] = 0
    return b, fondo


def estimar_pagina(pagina, imagen, esc: float) -> tuple[dict, str]:
    """``({caja de palabra: (negrita, cursiva)}, familia)`` de una pagina OCR con su imagen corregida.

    La familia es ``sans`` | ``serif`` | ``mono``; sin imagen solo se distingue la monoespaciada (por geometria)."""
    from legereocr.salidas.maqueta import _es_monoespaciada, _fragmentos, _rellenar_em, _suavizar_em

    mono = _es_monoespaciada(pagina, imagen)
    if imagen is None:
        return {}, "mono" if mono else "sans"
    b, fondo = _tinta_y_fondo(imagen)
    frags = _fragmentos(pagina, [], b, esc, frozenset(), (), mono)
    if not frags:
        return {}, "mono" if mono else "sans"
    em0 = median(f.em for f in frags)
    frags = [f for f in frags if not (f.em < 0.55 * em0 and len(f.texto.replace(" ", "")) <= 8)]
    _rellenar_em(frags)
    _suavizar_em(frags)
    medidor = Medidor(imagen, b, tam_ref=median(f.em for f in frags), fondo=fondo)
    marcar(frags, medidor)
    familia = familia_de(frags, medidor, mono)
    for f in frags:
        f.serif = familia == "serif"
    estilos = Estilos()
    for f in frags:
        for k, ((t, caja), n, c) in enumerate(zip(f.palabras, f.negrita, f.cursiva)):
            if n or c:
                estilos[clave_caja(caja)] = (bool(n), bool(c))
            z = f.puntaje[k] if k < len(getattr(f, "puntaje", None) or []) else None
            if z is not None:
                estilos.puntajes[clave_caja(caja)] = z
            col = f.color[k] if k < len(getattr(f, "color", None) or []) else None
            if col is not None:
                estilos.colores[clave_caja(caja)] = col
    return estilos, familia


# --------------------------------------------------------------------------------------------------
# Titulos en negrita: la MISMA decision para el PDF transcrito y el Word
# --------------------------------------------------------------------------------------------------

def cajas_titulo_negrita(pagina, esc: float) -> list[tuple]:
    """Cajas de los renglones que el PDF transcrito pone en negrita por ser titulo confirmado (capa relacional +
    tamano frente al cuerpo). El Word las usa para marcar las mismas palabras: antes un titulo salia en negrita
    en el PDF y en regular en el Word."""
    from legereocr.salidas._comun import renglones_de
    from legereocr.salidas.pdf_transcrito import _negritas_de_pagina

    if not getattr(pagina, "bloques", None):
        return []
    lineas = renglones_de(pagina.lineas)
    ids = _negritas_de_pagina(lineas, pagina, esc)
    return [ln.caja for ln in lineas if id(ln) in ids]


def aplicar_titulos(frags, pagina, esc: float) -> None:
    """Pone ``negrita`` a las palabras de ``frags`` cuyo centro cae en un renglon de titulo en negrita."""
    if not activa():
        return
    try:
        cajas = cajas_titulo_negrita(pagina, esc)
    except Exception:  # noqa: BLE001 - extra: nunca tumba la pagina
        return
    if not cajas:
        return
    for f in frags:
        if any(z is not None for z in (getattr(f, "puntaje", None) or [])):
            continue        # estilo medido en la imagen: ser título no hace negrita (la medida ya decidió)
        neg = list(f.negrita or [False] * len(f.palabras))
        for k, (_t, c) in enumerate(f.palabras):
            cx, cy = (c[0] + c[2]) / 2.0, (c[1] + c[3]) / 2.0
            if any(b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for b in cajas):
                neg[k] = True
        f.negrita = neg


# --------------------------------------------------------------------------------------------------
# Enlaces: URL y correos inequivocos
# --------------------------------------------------------------------------------------------------

_RE_ENLACE = None


def _regex_enlace():
    global _RE_ENLACE
    if _RE_ENLACE is None:
        import re
        _RE_ENLACE = re.compile(
            r"(?i)(?<![\w@./-])(?:https?://[^\s<>\"'/]+\.[^\s<>\"'/]+[^\s<>\"']*"
            r"|www\.[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,}[^\s<>\"']*"
            r"|[a-z0-9][a-z0-9._%+\-]*@[a-z0-9\-]+(?:\.[a-z0-9\-]+)*\.[a-z]{2,24})")
    return _RE_ENLACE


def partir_enlaces(texto: str) -> list[tuple[str, str | None]]:
    """``[(trozo, destino | None)]``: el texto partido en sus enlaces (``http(s)://``, ``www.`` y correos) y el
    resto. La puntuacion final (``. , ; : ) ] "``) no es parte del enlace. Sin enlaces: ``[(texto, None)]``."""
    trozos: list[tuple[str, str | None]] = []
    pos = 0
    for m in _regex_enlace().finditer(texto):
        ini, fin = m.start(), m.end()
        while fin > ini and texto[fin - 1] in ".,;:!?)]}>\"'":
            fin -= 1
        url = texto[ini:fin]
        if len(url) < 6 or not any(c.isalpha() for c in url):
            continue
        if ini > pos:
            trozos.append((texto[pos:ini], None))
        low = url.lower()
        destino = url if low.startswith(("http://", "https://")) else \
            ("https://" + url if low.startswith("www.") else "mailto:" + url)
        trozos.append((url, destino))
        pos = fin
    if pos < len(texto):
        trozos.append((texto[pos:], None))
    return trozos or [(texto, None)]
