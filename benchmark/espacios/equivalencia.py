"""Comprueba que legereocr.motores.espacios (en el pipeline) decide igual que la regla offline H2 (gap/pitch > umbral)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import datos, nucleo_esp as ne
from legereocr.motores import espacios as es

tab = datos.tabla(); ne.TAB_GLOBAL[:] = tab
docs = datos.cord(sys.argv[1], sys.argv[2]); ne.preparar(docs, tab)
sp = tab.index(" ")
iguales = total = 0
for d in docs:
    for ln in d["lineas"]:
        r = ln["_r"]
        ch = r["chars"]
        g = ln["gris"]
        tensor = np.repeat(((g.astype(np.float32) / 255 - 0.5) / 0.5)[None], 3, 0)
        tensor = np.pad(tensor, ((0, 0), (0, 0), (0, ln["ancho_lote"] - g.shape[1])))
        ts = np.array([c.a for c in ch])
        got = set(es.indices_a_insertar([tab[c.clase] for c in ch], ts, ln["probs"].astype(np.float32), tensor,
                                        ln["ancho_lote"], ln["ancho_contenido"], 1.5))
        want = {p["i"] for p in r["pares"] if p["gap_pitch"] > 1.5}
        # la regla del paquete excluye no latinos; el resto debe coincidir
        want = {i for i in want if ord(tab[ch[i].clase][0]) < 0x250 and ord(tab[ch[i + 1].clase][0]) < 0x250}
        total += 1
        iguales += got == want
print("lineas iguales", iguales, "de", total)
