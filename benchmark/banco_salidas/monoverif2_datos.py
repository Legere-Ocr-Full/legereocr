"""Datos frescos para la segunda verificacion de LEGERE_MONO_PASO. Uso: python monoverif2_datos.py <salida>
Variables: LEGERE_DESCARGAS (carpeta de datos), LEGERE_OMNI (carpeta de OmniDocBench con OmniDocBench.json), LEGERE_OMNI_ZH (imagenes CJK).
Escribe <salida>/tk/*.png (150 de CORD train, semilla 3300), <salida>/dln/*.png (300 de DocLayNet test, semilla 3301, sin las de
la muestra anterior) y listas lista_tk.json, lista_dln.json, lista_omni.json ([[id, ruta], ...])."""
import hashlib, json, os, random, sys
from pathlib import Path
import pyarrow.parquet as pq

CU = Path(os.environ["LEGERE_DESCARGAS"]); S = Path(sys.argv[1]); S.mkdir(parents=True, exist_ok=True)
# --- tickets: CORD train
(S / "tk").mkdir(exist_ok=True)
f = pq.ParquetFile(CU / "cord_v2_train" / "train0.parquet")
filas = [(g, i) for g in range(f.num_row_groups) for i in range(f.metadata.row_group(g).num_rows)]
r = random.Random(3300); sel = sorted(r.sample(filas, 150))
lista_tk = []
for g in sorted({g for g, _ in sel}):
    rows = f.read_row_group(g, columns=["image"]).to_pylist()
    for gg, i in sel:
        if gg == g:
            ident = f"tk_cord_{g:02d}_{i:03d}"; d = S / "tk" / (ident + ".png")
            by = rows[i]["image"]["bytes"]
            d.write_bytes(by); lista_tk.append([ident, str(d)])
json.dump(lista_tk, open(S / "lista_tk.json", "w"))
# --- DocLayNet (recortada al tamano COCO, como la muestra anterior; se descartan las ya usadas por similitud de miniatura)
import cv2, numpy as np
def mini(im):
    g = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (24, 32), interpolation=cv2.INTER_AREA).astype(float)
A = np.array([mini(cv2.imdecode(np.fromfile(str(p), np.uint8), 1)) for p in sorted((CU / "doclaynet" / "muestra300").glob("p*.png"))])
arch = sorted((CU / "doclaynet" / "raw").glob("*.parquet"))
idx = []
for k, a in enumerate(arch):
    pf = pq.ParquetFile(a)
    for g in range(pf.num_row_groups):
        idx += [(k, g, i) for i in range(pf.metadata.row_group(g).num_rows)]
r = random.Random(3301); r.shuffle(idx)
(S / "dln").mkdir(exist_ok=True)
cand = idx[:340]; por = {}
for k, g, i in cand:
    por.setdefault((k, g), []).append(i)
datos = {}
for (k, g), its in por.items():
    rows = pq.ParquetFile(arch[k]).read_row_group(g, columns=["image", "metadata"]).to_pylist()
    for i in its:
        m = rows[i]["metadata"]
        im = cv2.imdecode(np.frombuffer(rows[i]["image"]["bytes"], np.uint8), 1)
        im = im[: int(m["coco_height"]), : int(m["coco_width"])]
        datos[(k, g, i)] = im
lista_dln = []; descartadas = 0
for key in cand:
    im = datos[key]
    if np.abs(A - mini(im)).mean(axis=(1, 2)).min() < 2:
        descartadas += 1; continue
    ident = f"dln2_{len(lista_dln):04d}"; d = S / "dln" / (ident + ".png")
    cv2.imencode(".png", im)[1].tofile(str(d)); lista_dln.append([ident, str(d)])
    if len(lista_dln) == 300:
        break
json.dump(lista_dln, open(S / "lista_dln.json", "w"))
print("dln descartadas por estar en la muestra anterior:", descartadas)
# --- Omni CJK no usadas
zh = Path(os.environ["LEGERE_OMNI_ZH"]) / "images"
om = json.load(open(Path(os.environ["LEGERE_OMNI"]) / "OmniDocBench.json", encoding="utf8"))
leng = {os.path.basename(p["page_info"]["image_path"]): p["page_info"]["page_attribute"].get("language") for p in om}
lista_om = [[f"omni2_{n:03d}", str(zh / nm)] for n, nm in enumerate(sorted(os.listdir(zh))) if leng.get(nm, "") != "english"]
json.dump(lista_om, open(S / "lista_omni.json", "w"))
print(len(lista_tk), len(lista_dln), len(lista_om))
