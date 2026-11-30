"""Identificacion de la FUENTE de una pagina contra un paquete de fuentes libres (fase 1: medir; no se
integra todavia a las salidas).

Entrada: las palabras que ya da el OCR (texto, caja, confianza) y la imagen corregida en gris.
  H1  `filtro_anchos`: el ancho de tinta de cada palabra se predice con los avances de la fuente candidata;
      el cociente ancho real / ancho en em es CONSTANTE si la fuente es la correcta (es el tamano del em en px),
      y su dispersion ordena las candidatas. No distingue clones metricos entre si (no hace falta).
  H2  `refinar`: analisis por sintesis. Cada palabra de confianza alta se dibuja con cada candidata al tamano
      que dan sus anchos y se compara con el recorte binarizado (correlacion normalizada de mascaras
      suavizadas, con busqueda pequena de desplazamiento y de escala horizontal). Se suma por pagina y por bloque.
Solo depende de numpy, OpenCV y Pillow (FreeType); el paquete se lee de su manifiesto (`recursos/fuentes_manifiesto.json`).
"""
from __future__ import annotations
from .. import _entorno

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CARACTERES = [chr(c) for c in range(32, 127)] + list("áéíóúñüÁÉÍÓÚÑÜ¿¡°ª")
_IDX = {c: i for i, c in enumerate(CARACTERES)}
_BASICO = ImageFont.Layout.BASIC
_UNIDAD = 1000  # tamano de medida: el avance en px = milesimas de em


@dataclass
class Cara:
    """Una cara concreta (familia + estilo) del paquete."""
    familia: str
    estilo: str            # R, B, I, BI
    ruta: str
    ejes: list | None      # valores de ejes para fuentes variables (orden de fvar) o None
    clase: str             # serif, sans, mono
    clon_de: str | None
    adv: np.ndarray = field(repr=False, default=None)   # avance por caracter (milesimas de em)
    lsb: np.ndarray = field(repr=False, default=None)   # sangria izquierda de la tinta
    rsb: np.ndarray = field(repr=False, default=None)   # sangria derecha de la tinta

    @property
    def id(self) -> str:
        return f"{self.familia}|{self.estilo}"

    def fuente(self, tam: float):
        f = ImageFont.truetype(self.ruta, max(1.0, float(tam)), layout_engine=_BASICO)
        if self.ejes is not None:
            f.set_variation_by_axes(self.ejes)
        return f


def _caja_tinta(f, c: str, tam: int):
    """Caja de tinta (x0, x1) de un caracter con origen en 0; getbbox de Pillow incluye el avance."""
    im = Image.new("L", (tam * 3, tam * 2), 0)
    ImageDraw.Draw(im).text((tam, int(tam * 1.4)), c, fill=255, font=f, anchor="ls")
    cols = np.nonzero(np.asarray(im).max(0) > 127)[0]
    if len(cols) == 0:
        return None
    return cols[0] - tam, cols[-1] + 1 - tam


def _medir(cara: Cara) -> None:
    ref = 250
    f = cara.fuente(ref)
    k = _UNIDAD / ref
    n = len(CARACTERES)
    adv = np.zeros(n, np.float32)
    lsb = np.zeros(n, np.float32)
    rsb = np.zeros(n, np.float32)
    for i, c in enumerate(CARACTERES):
        a = f.getlength(c) * k
        adv[i] = a
        if c.strip():
            b = _caja_tinta(f, c, ref)
            if b is not None:
                lsb[i] = b[0] * k
                rsb[i] = a - b[1] * k
    cara.adv, cara.lsb, cara.rsb = adv, lsb, rsb


def _clase(cara: Cara) -> str:
    """mono por avances iguales; serif por la 'I' (con remates es mucho mas ancha que el trazo)."""
    f = cara.fuente(200)
    if abs(f.getlength("i") - f.getlength("m")) < 2:
        return "mono"
    b = _caja_tinta(f, "I", 200)
    return "serif" if b is not None and (b[1] - b[0]) > 0.16 * 200 else "sans"


@dataclass
class Catalogo:
    caras: list
    adv: np.ndarray = field(repr=False, default=None)
    lsb: np.ndarray = field(repr=False, default=None)
    rsb: np.ndarray = field(repr=False, default=None)

    def __post_init__(self):
        self.adv = np.stack([c.adv for c in self.caras])
        self.lsb = np.stack([c.lsb for c in self.caras])
        self.rsb = np.stack([c.rsb for c in self.caras])
        self.por_id = {c.id: i for i, c in enumerate(self.caras)}

    def grupos_equivalentes(self, tol: float = 0.004) -> np.ndarray:
        """Etiqueta de grupo: caras cuyo avance medio relativo difiere menos de `tol` (clones metricos)."""
        base = _IDX["a"], _IDX["e"], _IDX["o"], _IDX["t"], _IDX["m"], _IDX["i"], _IDX["W"], _IDX["0"], _IDX[" "]
        ci = list(base) + [_IDX[c] for c in "nrsldcuHRS1"]
        v = self.adv[:, ci]
        g = -np.ones(len(self.caras), int)
        k = 0
        for i in range(len(self.caras)):
            if g[i] >= 0:
                continue
            d = np.abs(v - v[i]).mean(1) / np.maximum(v[i].mean(), 1)
            g[(d < tol) & (g < 0)] = k
            k += 1
        return g


def cargar_catalogo(raiz: str | Path, manifiesto: str | Path | None = None, solo_familias=None,
                    cache: str | Path | None = None) -> Catalogo:
    """Lee el manifiesto y arma las caras R/B/I/BI de cada familia (fuentes variables: wght 400 y 700)."""
    raiz = Path(raiz)
    man = json.loads(Path(manifiesto or Path(__file__).resolve().parents[1] / "recursos"
                          / "fuentes_manifiesto.json").read_text(encoding="utf-8"))
    por_fam: dict[str, list] = {}
    for e in man["entradas"]:
        if solo_familias and e["familia"] not in solo_familias:
            continue
        if not (raiz / e["archivo"]).is_file():
            continue          # paquete parcial (p. ej. solo el nucleo)
        por_fam.setdefault(e["familia"], []).append(e)
    caras: list[Cara] = []
    for fam, es in sorted(por_fam.items()):
        for cur in (False, True):
            sub = [e for e in es if e["cursiva"] == cur or (e["variable"] and e["cursiva"] == cur)]
            if not sub:
                continue
            for neg in (False, True):
                objetivo = 700 if neg else 400
                e = min(sub, key=lambda x: (abs(x["peso"] - objetivo) if not x["variable"] else 0, x["archivo"]))
                ej = None
                if e["variable"]:
                    ej = []
                    for tag, (mn, df, mx) in e["ejes"].items():
                        ej.append(min(max(objetivo, mn), mx) if tag == "wght" else df)
                elif abs(e["peso"] - objetivo) > 150 and not (neg is False and e["peso"] in (300, 500)):
                    continue  # no hay peso razonable para ese estilo
                estilo = ("B" if neg else "") + ("I" if cur else "")
                estilo = estilo or "R"
                caras.append(Cara(fam, estilo, str(raiz / e["archivo"]), ej, "", e.get("clon_metrico_de")))
    vistos, unicas = set(), []
    for c in caras:
        if (c.familia, c.estilo) in vistos:
            continue
        vistos.add((c.familia, c.estilo))
        unicas.append(c)
    cache = Path(cache) if cache else None
    metr = np.load(cache, allow_pickle=False) if cache and Path(cache).exists() else None
    for c in unicas:
        try:
            c.clase = _clase(c) if "I" not in c.estilo else ""
            if metr is not None and c.id in metr.files:
                a = metr[c.id]
                c.adv, c.lsb, c.rsb = a[0], a[1], a[2]
            else:
                _medir(c)
        except Exception:
            c.adv = None
    unicas = [c for c in unicas if c.adv is not None]
    clase_fam = {c.familia: c.clase for c in unicas if c.clase}
    for c in unicas:
        c.clase = c.clase or clase_fam.get(c.familia, "sans")
    if cache and (metr is None or any(c.id not in metr.files for c in unicas)):
        try:
            np.savez_compressed(cache, **{c.id: np.stack([c.adv, c.lsb, c.rsb]) for c in unicas})
        except OSError:
            pass              # carpeta de solo lectura: se miden de nuevo la proxima vez
    return Catalogo(unicas)


# ---------------------------------------------------------------- H1

@dataclass
class Palabra:
    texto: str
    caja: tuple            # x0, y0, x1, y1 en px de la imagen corregida
    conf: float = 1.0


def _utiles(palabras, min_letras=3, conf=0.8):
    out = []
    for i, p in enumerate(palabras):
        t = p.texto
        if len(t) >= min_letras and p.conf >= conf and all(c in _IDX for c in t) and sum(c.isalnum() for c in t) >= min_letras:
            if (p.caja[2] - p.caja[0]) >= 12:
                out.append(i)
    return out


def _prediccion(cat: Catalogo, textos):
    """Ancho de tinta en milesimas de em por (cara, palabra); NaN si algun caracter no existe."""
    F, W = len(cat.caras), len(textos)
    N = np.zeros((W, len(CARACTERES)), np.float32)
    pri = np.zeros(W, int)
    ult = np.zeros(W, int)
    for j, t in enumerate(textos):
        for c in t:
            N[j, _IDX[c]] += 1
        pri[j], ult[j] = _IDX[t[0]], _IDX[t[-1]]
    pred = cat.adv @ N.T - cat.lsb[:, pri] - cat.rsb[:, ult]
    falta = (cat.adv[:, :, None] <= 0) & (N.T[None] > 0)
    pred = np.where(falta.any(1), np.nan, pred)
    return pred


def _ajuste(pred, w, cmax: float = 5.0):
    """Minimos cuadrados ponderados 1/w^2 de  w = s * pred/1000 + c  por cara (c = relleno de la caja, en px,
    acotado a [-1, cmax]). Devuelve (s = em en px, c, residuo relativo)."""
    p = pred / _UNIDAD
    ok = np.isfinite(p)
    p0 = np.where(ok, p, 0.0)
    om = np.where(ok, 1.0 / (w[None] ** 2), 0.0)
    Spp, Sp, S1 = (om * p0 * p0).sum(1), (om * p0).sum(1), om.sum(1)
    Spw, Sw = (om * p0 * w[None]).sum(1), (om * w[None]).sum(1)
    det = Spp * S1 - Sp * Sp
    with np.errstate(invalid="ignore", divide="ignore"):
        s = (Spw * S1 - Sp * Sw) / det
        c = (Sw - s * Sp) / S1
        cc = np.clip(c, -1.0, cmax)
        s = np.where((c != cc) | ~np.isfinite(s), (om * p0 * (w[None] - cc[:, None])).sum(1) / Spp, s)
        res = (w[None] - s[:, None] * p0 - cc[:, None]) / w[None]
    res = np.where(ok, res, np.nan)
    return s, cc, res


def ajuste_em(cat: Catalogo, f_idx: int, palabras, idx=None):
    """(em en px, relleno de caja en px) de una cara concreta sobre las palabras utiles de la pagina."""
    idx = _utiles(palabras) if idx is None else idx
    w = np.array([palabras[i].caja[2] - palabras[i].caja[0] for i in idx], np.float32)
    pred = _prediccion(cat, [palabras[i].texto for i in idx])[f_idx:f_idx + 1]
    s, c, _ = _ajuste(pred, w)
    return float(s[0]), float(c[0])


def filtro_anchos(cat: Catalogo, palabras, k: int = 15, idx=None):
    """Ordena las caras por el residuo relativo mediano del ajuste  ancho real = em * ancho_en_em + relleno
    (un em y un relleno por pagina). Devuelve lista de (indice de cara, puntaje, em_px); menor puntaje = mejor."""
    idx = _utiles(palabras) if idx is None else idx
    if len(idx) < 4:
        return []
    w = np.array([palabras[i].caja[2] - palabras[i].caja[0] for i in idx], np.float32)
    pred = _prediccion(cat, [palabras[i].texto for i in idx])
    s, c, res = _ajuste(pred, w)
    crit = np.nanmedian(np.abs(res), 1)
    crit = np.where(np.isfinite(crit), crit, 9.0)
    nval = np.isfinite(res).sum(1)
    crit = np.where(nval < max(4, 0.7 * len(idx)), 9.0, crit)
    orden = np.argsort(crit)[:k]
    return [(int(f), float(crit[f]), float(s[f])) for f in orden]


# ---------------------------------------------------------------- fusion

PESO_H1 = 4.0  # medido en el banco: H2 solo 0.78 top-1, H2 + 4 x H1 sube a ~0.87 (los dos errores son distintos)


def fusionar(h1, h2, peso_h1: float = PESO_H1):
    """Ranking final = puntaje H2 (1 - NCC) + peso * puntaje H1 (residuo relativo mediano). Menor = mejor."""
    if not h2:
        return list(h1)
    d1 = dict(h1)
    peor = max(d1.values()) * 1.5 if d1 else 1.0
    return sorted(((i, s + peso_h1 * d1.get(i, peor)) for i, s in h2), key=lambda t: t[1])


# ---------------------------------------------------------------- H2

def _binarizar(recorte: np.ndarray) -> np.ndarray:
    h, w = recorte.shape
    borde = np.concatenate([recorte[0], recorte[-1], recorte[:, 0], recorte[:, -1]])
    fondo = float(np.median(borde))
    d = np.abs(recorte.astype(np.float32) - fondo).astype(np.uint8)
    if d.max() < 20:
        return np.zeros((h, w), np.float32)
    t, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (d > t).astype(np.float32)


def _tinta(m: np.ndarray):
    ys, xs = np.nonzero(m > 0.5)
    if len(xs) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def _palabra_modelo(cara: Cara, texto: str, em_px: float, cw: int, ch: int, bbox_obj, hesc: float, cache_f: dict):
    """Dibuja `texto` con la cara a `em_px`, escala horizontal `hesc`, centrado en el bbox de tinta objetivo."""
    f = cache_f.get((cara.id, round(em_px, 1)))
    if f is None:
        f = cache_f[(cara.id, round(em_px, 1))] = cara.fuente(em_px)
    tw = int(f.getlength(texto)) + 8
    th = int(em_px * 1.9) + 8
    im = Image.new("L", (tw, th), 0)
    ImageDraw.Draw(im).text((4, int(em_px * 1.3)), texto, fill=255, font=f, anchor="ls")
    a = np.asarray(im, np.float32) / 255.0
    bb = _tinta(a)
    if bb is None:
        return None
    a = a[bb[1]:bb[3], bb[0]:bb[2]]
    nw = max(2, int(round(a.shape[1] * hesc)))
    if nw != a.shape[1]:
        a = cv2.resize(a, (nw, a.shape[0]), interpolation=cv2.INTER_AREA)
    ox = int(round((bbox_obj[0] + bbox_obj[2]) / 2 - a.shape[1] / 2))
    oy = int(round((bbox_obj[1] + bbox_obj[3]) / 2 - a.shape[0] / 2))
    lienzo = np.zeros((ch, cw), np.float32)
    x0, y0 = max(0, ox), max(0, oy)
    x1, y1 = min(cw, ox + a.shape[1]), min(ch, oy + a.shape[0])
    if x1 <= x0 or y1 <= y0:
        return None
    lienzo[y0:y1, x0:x1] = a[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
    return lienzo


def _ncc(obj: np.ndarray, mod: np.ndarray, sigma: float, rad: int = 2) -> float:
    k = max(3, int(sigma * 3) * 2 + 1)
    o = cv2.GaussianBlur(obj, (k, k), sigma)
    m = cv2.GaussianBlur(mod, (k, k), sigma)
    op = cv2.copyMakeBorder(o, rad, rad, rad, rad, cv2.BORDER_CONSTANT, value=0)
    if m.std() < 1e-6 or o.std() < 1e-6:
        return 0.0
    r = cv2.matchTemplate(op, m, cv2.TM_CCORR_NORMED)
    return float(r.max())


def _puntaje_palabra(cara, texto, em, obj, bb, hs, sb, sig, cache_f):
    ch, cw = obj.shape
    mod = _palabra_modelo(cara, texto, em, cw, ch, bb, hs, cache_f)
    if mod is None:
        return 0.0, 1.0
    if sb > 0:
        mod = cv2.GaussianBlur(mod, (0, 0), sb)
    ncc = _ncc(obj, mod, sig)
    r = float(obj.sum() / max(mod.sum(), 1e-3))
    return ncc, min(abs(np.log(max(r, 1e-3))), 1.0)


def refinar(cat: Catalogo, candidatas, gris: np.ndarray, palabras, idx=None, max_palabras: int = 30,
            hescalas=(0.95, 1.0, 1.05), desenfoques=(0.0, 0.7, 1.3), cache_f=None):
    """Puntaje por sintesis de cada candidata [(indice de cara, em_px)] -> (dict cara -> {palabra: puntaje}, palabras usadas).
    Puntaje de palabra = correlacion normalizada (mascaras en gris, suavizadas) menos una penalizacion por masa de tinta
    distinta (negrita) con el desenfoque de la pagina elegido con la primera candidata."""
    idx = [i for i in (_utiles(palabras, 4, 0.9) if idx is None else idx)]
    idx.sort(key=lambda i: -len(palabras[i].texto))
    idx = idx[:max_palabras]
    cache_f = {} if cache_f is None else cache_f
    H, Wd = gris.shape
    crudos = {}
    for i in idx:
        x0, y0, x1, y1 = (int(round(v)) for v in palabras[i].caja)
        m = 3
        a, b = max(0, y0 - m), min(H, y1 + m)
        c, d = max(0, x0 - m), min(Wd, x1 + m)
        if b - a < 6 or d - c < 8:
            continue
        rec = gris[a:b, c:d].astype(np.float32)
        borde = np.concatenate([rec[0], rec[-1], rec[:, 0], rec[:, -1]])
        crudos[i] = np.abs(rec - np.median(borde))
    if not crudos:
        return {}, []
    oscuro = max(20.0, float(np.percentile(np.concatenate([v.ravel() for v in crudos.values()]), 99.0)))
    prep = {}
    for i, dif in crudos.items():
        mk = _binarizar((255 - np.clip(dif * (255.0 / oscuro), 0, 255)).astype(np.uint8))  # tinta = oscuro
        bb = _tinta(mk)
        if bb is None:
            continue
        prep[i] = (np.clip(dif / oscuro, 0, 1.2).astype(np.float32), bb)
    res = {}
    primera = True
    sb_pag = 0.0
    for f, em in candidatas:
        cara = cat.caras[f]
        sig = max(0.8, 0.045 * em)
        if primera:
            mejor, sb_pag = -9.0, 0.0
            for sb in desenfoques:
                v = np.mean([max(q[0] - LAMBDA * q[1] for q in (_puntaje_palabra(cara, palabras[i].texto, em, o, bb, hs, sb, sig, cache_f)
                                                                for hs in hescalas))
                             for i, (o, bb) in list(prep.items())[:10]] or [0.0])
                if v > mejor:
                    mejor, sb_pag = v, sb
            primera = False
        res[f] = {i: max((_puntaje_palabra(cara, palabras[i].texto, em, o, bb, hs, sb_pag, sig, cache_f) for hs in hescalas),
                         key=lambda q: q[0] - LAMBDA * q[1]) for i, (o, bb) in prep.items()}
    return res, list(prep)


LAMBDA = 0.0  # peso de la penalizacion por masa de tinta en el puntaje de palabra


def puntuar(res, prep_idx, grupos=None, lam: float = LAMBDA):
    """res: cara -> {palabra: ncc}. Devuelve ranking de pagina y, si hay grupos, por grupo."""
    def rank(sel):
        sc = {}
        for f, pw in res.items():
            v = [pw[i][0] - lam * pw[i][1] for i in sel if i in pw]
            if len(v) >= 3:
                sc[f] = 1 - float(np.mean(v))
        return sorted(sc.items(), key=lambda t: t[1])
    pag = rank(prep_idx)
    por_g = [rank(g) for g in grupos] if grupos else []
    return pag, por_g


def identificar(cat: Catalogo, palabras, gris: np.ndarray, grupos=None, k1: int = 25, h2: bool = True,
                cache_f=None, n_h2: int | None = None, max_palabras: int = 30, familias_h2: int = 5):
    """H1 (+H2). Devuelve dict con 'h1' (lista de (cara, puntaje)), 'h2' (ranking final) y 'h2_grupos'."""
    h1 = filtro_anchos(cat, palabras, k=k1)
    out = {"h1": [(cat.caras[f].id, s) for f, s, _ in h1], "h1_idx": [f for f, _, _ in h1], "h2": [], "h2_grupos": [], "final": [(cat.caras[f].id, sc) for f, sc, _ in h1]}
    if not h1 or not h2:
        return out
    # H2 afina entre las caras mejores de H1 y los otros estilos de sus 4 primeras familias
    # n_h2: solo las n mejores de H1 (costo); el resto de estilos de sus primeras `familias_h2` familias
    cand = {f: em for f, _, em in (h1 if n_h2 is None else h1[:n_h2])}
    for f, _, em in h1[:familias_h2]:
        for j, c in enumerate(cat.caras):
            if c.familia == cat.caras[f].familia and j not in cand:
                cand[j] = em
    res, prep = refinar(cat, list(cand.items()), gris, palabras, max_palabras=max_palabras, cache_f=cache_f)
    pag, por_g = puntuar(res, prep, grupos)
    out["h2"] = [(cat.caras[f].id, s) for f, s in pag]
    out["h2_idx"] = [f for f, _ in pag]
    out["h2_ncc"] = [(cat.caras[f].id, s) for f, s in puntuar(res, prep, None, 0.0)[0]]
    out["h2_grupos"] = [[(cat.caras[f].id, s) for f, s in g] for g in por_g]
    out["final"] = fusionar(out["h1"], out["h2"])
    return out


# ---------------------------------------------------------------- uso en las salidas (fase 2)

import os as _os
import threading as _threading

# clon metrico del paquete -> nombre COMERCIAL que lleva el Word (quien abre en Word la tiene; LibreOffice sustituye el clon)
_COMERCIAL = {"Arial": "Arial", "Times New Roman": "Times New Roman", "Courier New": "Courier New", "Calibri": "Calibri",
              "Cambria": "Cambria", "Georgia": "Georgia", "Segoe UI": "Segoe UI", "Helvetica": "Arial",
              "Times": "Times New Roman", "Courier": "Courier New"}
_ALTERNATIVA = {"sans": "Arial", "serif": "Times New Roman", "mono": "Courier New"}
UMBRAL_H1 = 0.09      # residuo relativo mediano de los anchos por encima del cual no se afirma una fuente (se usa la de hoy)


def activo() -> bool:
    """``LEGERE_FUENTES=1`` enciende la identificacion (opt-in: no paso la compuerta); sin paquete instalado no actua."""
    return _entorno.booleano("LEGERE_FUENTES", False)


@dataclass
class Fuente:
    """La fuente identificada de una pagina: anchos de sus caras y como se nombra en el Word."""
    familia: str                 # familia del paquete (Carlito, Roboto...)
    clase: str                   # serif | sans | mono
    nombre_word: str             # nombre que lleva el run (comercial si es clon metrico)
    alternativa: str | None      # w:altName (solo si no es clon)
    avances: dict = field(repr=False, default_factory=dict)   # estilo -> avance por caracter (milesimas de em)
    puntaje: float = 0.0
    margen: float | None = None  # ventaja de la sintesis sobre la mejor familia distinta (None: sin H2)

    def ancho_em(self, texto: str, negrita: bool = False, cursiva: bool = False) -> float:
        est = ("B" if negrita else "") + ("I" if cursiva else "") or "R"
        adv = self.avances.get(est)
        if adv is None:
            adv = self.avances.get("B" if negrita else "R")
        if adv is None:
            adv = self.avances["R"]
        tot = 0.0
        for c in texto:
            i = _IDX.get(c)
            tot += adv[i] if i is not None else adv[_IDX["n"]]
        return tot / _UNIDAD


_CATALOGOS: dict = {}
_CAT_LOCK = _threading.Lock()


def catalogo_instalado(carpeta=None):
    """Catalogo del paquete instalado (``modelos/fuentes`` o ``LEGERE_FUENTES_DIR``) o None si no hay paquete."""
    from legereocr.motores.descarga import carpeta_fuentes
    ruta = carpeta_fuentes(carpeta)
    clave = str(ruta)
    with _CAT_LOCK:
        if clave not in _CATALOGOS:
            cat = None
            if ruta.is_dir():
                try:
                    cat = cargar_catalogo(ruta, cache=ruta / "_metricas_v1.npz")
                    if not cat.caras:
                        cat = None
                except Exception:        # un paquete roto equivale a no tenerlo
                    cat = None
            _CATALOGOS[clave] = cat
        return _CATALOGOS[clave]


def _fuente_de(cat: Catalogo, familia: str, clase: str, puntaje: float) -> Fuente:
    av = {c.estilo: c.adv for c in cat.caras if c.familia == familia}
    clon = next((c.clon_de for c in cat.caras if c.familia == familia and c.clon_de), None)
    comercial = _COMERCIAL.get(clon) if clon else None
    return Fuente(familia, clase, comercial or familia, None if comercial else _ALTERNATIVA[clase], av, puntaje)


_CACHE_FUENTES_PIL: dict = {}
# Familias del paquete que NO se aceptan como identificacion del cuerpo de un documento: categoria DISPLAY o HANDWRITING en los
# METADATA.pb de google/fonts (commit e7db6ca603fd), mas las condensadas y la cursiva caligrafica de TeX Gyre.
EXCLUIDAS = frozenset({
    "Anton", "Bebas Neue", "Cutive", "DM Serif Display", "Dosis", "Doto", "Gilda Display", "Josefin Sans", "Neuton",
    "Noto Sans Display", "Noto Serif Display", "Old Standard TT", "Play", "Playfair", "Playfair Display", "Rosarivo",
    "Tauri", "Tenor Sans", "Titillium Web", "Urbanist", "Yantramanav", "TeX Gyre Heros Cn", "TeX Gyre Chorus"})
TRAZA: list | None = None    # solo para medir: lista a la que se anexa un dict por pagina identificada
AJUSTES: dict = {}           # solo para medir: umbrales de las variantes (abstencion, voto) que lee ``identificar_pagina``
FORZADA: str | None = None   # solo para medir: familia del paquete que se usa en TODA pagina (la «verdad» del experimento H0)


def identificar_pagina(pagina, imagen_bgr, cat: Catalogo | None = None) -> Fuente | None:
    """Fuente de una ``Pagina`` del OCR sobre su imagen corregida (BGR); None si no hay paquete, pocas palabras
    fiables o ninguna cara ajusta los anchos (entonces las salidas usan Arial/Times/Courier como siempre)."""
    cat = cat or catalogo_instalado()
    if cat is None or imagen_bgr is None:
        return None
    if FORZADA:
        cara = next((c for c in cat.caras if c.familia == FORZADA), None)
        return _fuente_de(cat, cara.familia, cara.clase, 0.0) if cara else None
    pal = [Palabra(w.texto, tuple(w.caja), float(w.confianza)) for ln in pagina.lineas for w in (ln.palabras or [])]
    if len(_utiles(pal)) < 6:
        return None
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY) if imagen_bgr.ndim == 3 else imagen_bgr
    if len(_CACHE_FUENTES_PIL) > 400:
        _CACHE_FUENTES_PIL.clear()
    r = identificar(cat, pal, gris, k1=25, n_h2=5, max_palabras=12, familias_h2=2, cache_f=_CACHE_FUENTES_PIL)
    if not r["h1"] or r["h1"][0][1] > UMBRAL_H1 and not r["final"]:
        return None
    mejor = (r.get("final") or r["h1"])[0]
    cara = cat.caras[cat.por_id[mejor[0]]]
    if r["h1"][0][1] > UMBRAL_H1:
        return None
    margen = _margen(cat, r, cara.familia)
    if TRAZA is not None:
        TRAZA.append({"familia": cara.familia, "clase": cara.clase, "margen": margen, "excluida": cara.familia in EXCLUIDAS})
    m = AJUSTES.get("abst")
    if m is not None:          # H1: abstencion; sin categoria de exhibicion y con margen suficiente en la sintesis
        if cara.familia in EXCLUIDAS or margen is None or margen < m:
            return None
    fu = _fuente_de(cat, cara.familia, cara.clase, float(mejor[1]))
    fu.margen = margen
    return fu


def _margen(cat: Catalogo, r: dict, familia: str):
    """Ventaja (en 1 - NCC de la sintesis H2) de la mejor cara de ``familia`` sobre la mejor de OTRA familia; None sin H2."""
    h2 = r.get("h2") or []
    mi = otra = None
    for i, sc in h2:
        f = cat.caras[cat.por_id[i]].familia
        if f == familia:
            mi = sc if mi is None else min(mi, sc)
        else:
            otra = sc if otra is None else min(otra, sc)
    return None if mi is None or otra is None else float(otra - mi)
