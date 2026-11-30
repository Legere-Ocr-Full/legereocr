"""Recortes ampliados de 3 renglones para etiquetar A CIEGAS (sin ningun dato del detector). Uso: python monoverif2_recortes.py <lista_tk.json> <salida> [por_hoja]
Los renglones se buscan con la proyeccion horizontal de tinta (sin OCR). Escribe <salida>/hoja_NN.png y recortes.json."""
import json, sys
from pathlib import Path
import cv2, numpy as np

lista = json.load(open(sys.argv[1], encoding="utf8")); S = Path(sys.argv[2]); S.mkdir(parents=True, exist_ok=True)
POR = int(sys.argv[3]) if len(sys.argv) > 3 else 6
ANCHO, ESC = 560, 2.6


def tripletas(pr, h, laxo=False):
    umbral = max(2.0, 0.3 * np.percentile(pr[pr > 0], 75)) if (pr > 0).any() else 2
    en = pr > umbral; bandas = []; i = 0
    while i < h:
        if en[i]:
            j = i
            while j < h and en[j]:
                j += 1
            if 7 <= j - i <= 70:
                bandas.append((i, j))
            i = j
        else:
            i += 1
    res = []
    for k in range(len(bandas) - 2):
        t = bandas[k:k + 3]; hs = [y1 - y0 for y0, y1 in t]
        sep = [t[n + 1][0] - t[n][1] for n in range(2)]
        if max(hs) > (3.0 if laxo else 1.6) * min(hs) or max(sep) > (3.0 if laxo else 1.0) * max(hs):
            continue
        pas = [t[n + 1][0] - t[n][0] for n in range(2)]
        reg = 1.0 if laxo else 1 - abs(pas[0] - pas[1]) / max(pas)
        res.append((sum(pr[y0:y1].sum() for y0, y1 in t) * reg ** 2, t))
    return res


def recorte(im):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im
    if g.shape[1] > 1100:
        e = 1100 / g.shape[1]; g = cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    k = max(9, int(w * 0.025)) | 1
    bh = cv2.morphologyEx(cv2.GaussianBlur(g, (3, 3), 0), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    _, b = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mejor = None
    for laxo in (False, True):
      if mejor is not None:
        break
      for x0 in range(int(0.15 * w), int(0.5 * w), max(1, int(0.07 * w))):
        x1 = x0 + int(0.40 * w)
        pr = np.convolve((b[:, x0:x1] > 0).sum(1).astype(float), np.ones(3) / 3, "same")
        for sc, t in tripletas(pr, h, laxo):
            cen = (t[0][0] + t[2][1]) / 2 / h
            sc *= (1 - abs(cen - 0.5))
            if mejor is None or sc > mejor[0]:
                mejor = (sc, t, x0)
    if mejor is None:
        return None
    _, best, xw = mejor
    y0 = max(0, best[0][0] - 6); y1 = min(h, best[2][1] + 6)
    x0 = max(0, min(xw - 20, w - ANCHO)); x1 = min(w, x0 + ANCHO)
    return cv2.resize(g[y0:y1, x0:x1], None, fx=ESC, fy=ESC, interpolation=cv2.INTER_CUBIC)


cel = []; meta = {}
for k, ruta in lista:
    im = cv2.imdecode(np.fromfile(ruta, np.uint8), 1)
    c = recorte(im)
    if c is None:
        meta[k] = None; continue
    meta[k] = list(c.shape)
    c = cv2.cvtColor(c, cv2.COLOR_GRAY2BGR)
    cv2.putText(c, k, (2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.rectangle(c, (0, 0), (c.shape[1] - 1, c.shape[0] - 1), (0, 0, 255), 1)
    cel.append(c)
json.dump(meta, open(S / "recortes.json", "w"))
sin = [k for k, v in meta.items() if v is None]
for n in range(0, len(cel), POR):
    grupo = cel[n:n + POR]; W = max(c.shape[1] for c in grupo)
    filas = [np.pad(c, ((0, 6), (0, W - c.shape[1]), (0, 0)), constant_values=255) for c in grupo]
    cv2.imencode(".png", np.vstack(filas))[1].tofile(str(S / f"hoja_{n // POR:02d}.png"))
print(len(cel), "recortes;", len(sin), "sin renglones:", sin)
