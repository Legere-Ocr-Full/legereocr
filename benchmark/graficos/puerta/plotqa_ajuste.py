"""PlotQA test shard 0 para AJUSTE de la puerta: filas NO usadas por el autor, la verificación t1 ni la verificación g4.
Semilla por variable SEMILLA; EXTRA_USADOS = carpetas de bancos a excluir, separadas por «;».

    python -I plotqa_nuevo.py PARQUET SALIDA BANCO_AUTOR_BARRAS BANCO_AUTOR_LINEAS
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("plotqa_t1", AQUI.parents[1] / "verificacion" / "graficos-t1-oct21" / "plotqa.py")
t1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t1)

import pyarrow.parquet as pq  # noqa: E402

parquet, salida, ab, al = (Path(a) for a in sys.argv[1:5])
usados = {e["id"] for d in (ab, al) for e in json.loads((d / "verdad.json").read_text(encoding="utf8"))}
rnd = random.Random(int(os.environ.get("SEMILLA", "40101")))
pf = pq.ParquetFile(parquet)
cand = {"barras_v": [], "barras_h": [], "linea": []}
fila = 0
for b in pf.iter_batches(batch_size=500, columns=["text"]):
    for t in b.column(0).to_pylist():
        tipo, tabla = t1.clasificar(t)
        if tipo and tabla and f"p{fila}" not in usados:
            cand[tipo].append((fila, tabla))
        fila += 1
elegidos = {}
for k, c in zip(("barras_v", "barras_h", "linea"), (15, 15, 20)):
    for f, tabla in rnd.sample(cand[k], c):
        elegidos[f] = (k, tabla)
(salida / "png").mkdir(parents=True, exist_ok=True)
banco = []
fila = 0
for b in pf.iter_batches(batch_size=200, columns=["image"]):
    for im in b.column(0).to_pylist():
        if fila in elegidos:
            tipo, tabla = elegidos[fila]
            (salida / "png" / f"p{fila}.png").write_bytes(im["bytes"])
            banco.append({"id": f"p{fila}", "archivo": f"png/p{fila}.png", "tipo": tipo, "tabla": tabla})
        fila += 1
(salida / "verdad.json").write_text(json.dumps(banco, ensure_ascii=False), encoding="utf8")
print(len(banco), {k: sum(1 for e in banco if e["tipo"] == k) for k in cand})
