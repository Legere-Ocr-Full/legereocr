"""Hoja de contacto: Uso: python monoverif_hoja.py <cache> <salida.png> <celda_ancho> <celda_alto> <cols> id1 id2 ... (ids de pagina sin #0)."""
import sys, numpy as np, cv2
from pathlib import Path
CA = Path(sys.argv[1]); out = sys.argv[2]; cw, ch, cols = map(int, sys.argv[3:6]); ids = sys.argv[6:]
cel = []
for k in ids:
    im = cv2.imdecode(np.fromfile(str(CA / f"{k}_0.png"), "uint8"), 1)
    h, w = im.shape[:2]; e = min(cw / w, (ch - 18) / h)
    im = cv2.resize(im, (max(1, int(w * e)), max(1, int(h * e))), interpolation=cv2.INTER_AREA)
    c = np.full((ch, cw, 3), 255, np.uint8); c[18:18 + im.shape[0], :im.shape[1]] = im
    cv2.putText(c, k[-26:], (2, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1); cv2.rectangle(c, (0, 0), (cw - 1, ch - 1), (160, 160, 160), 1)
    cel.append(c)
while len(cel) % cols: cel.append(np.full((ch, cw, 3), 255, np.uint8))
f = [np.hstack(cel[i:i + cols]) for i in range(0, len(cel), cols)]
cv2.imencode(".png", np.vstack(f))[1].tofile(out)
