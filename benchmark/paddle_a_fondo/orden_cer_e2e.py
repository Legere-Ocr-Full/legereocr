"""CER micro del corpus GT a partir de los JSONL de ``correr_legere.py`` (extremo a extremo), con sus tiempos.

Uso: python -I benchmark/paddle_a_fondo/orden_cer_e2e.py etiqueta=ruta.jsonl [etiqueta=ruta.jsonl ...]"""
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))
from orden_variantes import _cer_micro, _plano  # noqa: E402

corpus = AQUI.parents[1] / "benchmark" / "fase0" / "corpus"
manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
gt = {it["id"]: _plano((corpus / it["gt"]).read_text(encoding="utf-8")) for it in manifest["items"]}
for arg in sys.argv[1:]:
    etq, ruta = arg.split("=", 1)
    reg = [json.loads(l) for l in open(ruta, encoding="utf-8")]
    pares = [(gt[r["id"]], _plano(r["texto"])) for r in reg]
    t = sorted(r["tiempo_pagina_ms"] for r in reg)
    por = {v: _cer_micro([(gt[r["id"]], _plano(r["texto"])) for r in reg if r["variante"] == v])
           for v in ("limpia", "leve", "media", "fuerte")}
    print(etq, "n", len(reg), "CER %.5f" % _cer_micro(pares), {k: round(v, 4) for k, v in por.items()},
          "t_pag mediana %.0f ms media %.0f ms" % (t[len(t) // 2], sum(t) / len(t)))
