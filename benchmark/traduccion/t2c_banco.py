"""Banco de PRUEBA de T2c: muestras NUEVAS y disjuntas del banco de T2/T2b (que es el de AJUSTE).

* FLORES-200 **dev** (T2/T2b usó devtest): 80 frases.
* JRC-Acquis: 80 pares que no estén en el banco previo (``T2C_BANCO_PREVIO`` = banco.json de T2).
* Sintético con plantillas y semillas nuevas (``t2c_plantillas.py``): 30 páginas, 100 segmentos.

Escribe ``banco.json``, ``fuente_es_publico.tsv`` y ``fuente_en_publico.tsv`` (SOLO el lado de origen de los bancos
públicos, para que el LLM de referencia traduzca sin ver la referencia humana). Entorno: ``T2_FLORES`` (carpeta
flores200_dataset), ``T2_JRC`` (carpeta con JRC-Acquis.en-es.{en,es}). Sin rutas por defecto.

    python t2c_banco.py --salida CARPETA
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t2_banco import destokenizar  # noqa: E402
from t2c_plantillas import CELDAS, LISTAS, NOMBRES, PARRAFOS, TITULOS  # noqa: E402

CONTRATO = "202600000926"
N_FLORES, N_JRC = 80, 80
SEMILLA = 20261022


def _flores(carpeta: Path, rng: random.Random):
    es = (carpeta / "dev" / "spa_Latn.dev").read_text(encoding="utf-8").splitlines()
    en = (carpeta / "dev" / "eng_Latn.dev").read_text(encoding="utf-8").splitlines()
    idx = sorted(rng.sample(range(len(es)), N_FLORES))
    return [{"id": f"floresd.{i}", "banco": "flores", "es": es[i], "en": en[i]} for i in idx]


def _jrc(carpeta: Path, rng: random.Random, previos: set[str]):
    es = (carpeta / "JRC-Acquis.en-es.es").read_text(encoding="utf-8").splitlines()
    en = (carpeta / "JRC-Acquis.en-es.en").read_text(encoding="utf-8").splitlines()
    cand = [i for i in range(len(es)) if f"jrc.{i}" not in previos and 8 <= len(es[i].split()) <= 45
            and 8 <= len(en[i].split()) <= 45 and es[i] != en[i] and len(es[i]) < 400]
    rng.shuffle(cand)
    con_num, sin_num = [], []
    for i in cand:
        (con_num if re.search(r"\d", es[i]) else sin_num).append(i)
        if len(con_num) >= N_JRC // 2 and len(sin_num) >= N_JRC // 2:
            break
    sel = sorted(con_num[:N_JRC // 2] + sin_num[:N_JRC - N_JRC // 2])
    return [{"id": f"jrcn.{i}", "banco": "jrc", "es": destokenizar(es[i]), "en": destokenizar(en[i])} for i in sel]


def _huecos(rng: random.Random) -> dict:
    return {"C": CONTRATO, "N": f"8{rng.randint(0, 99):02d}.{rng.randint(100, 999)}.{rng.randint(100, 999)}-{rng.randint(0, 9)}",
            "V": "$" + f"{rng.randint(20, 8999) * 1000000:,}".replace(",", "."), "F": f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
            "D": str(rng.choice([12, 24, 60, 75, 150, 270])), "X": rng.choice(NOMBRES), "P": f"{rng.randint(5, 95)}%",
            "K": str(rng.randint(1, 9))}


def _sintetico(rng: random.Random):
    """30 páginas (10 de 4 segmentos, 10 con celda y 10 de 3) = 100 segmentos."""
    out, n = [], 0
    for p in range(30):
        h = _huecos(rng)
        tit = TITULOS[p % len(TITULOS)]
        par = rng.sample(PARRAFOS, 2)
        cuerpo = [("titulo",) + tit, ("parrafo",) + par[0]]
        if p < 10:
            cuerpo += [("lista",) + rng.choice(LISTAS), ("parrafo",) + par[1]]
        elif p < 20:
            cuerpo += [("celda",) + rng.choice(CELDAS)]
        else:
            cuerpo += [("parrafo",) + par[1]]
        for tipo, es, en, en_llm, es_llm in cuerpo:
            out.append({"id": f"sintc.p{p}.{n}", "banco": "sintetico", "pagina": p, "tipo": tipo,
                        "es": es.format(**h), "en": en.format(**h), "en_llm": en_llm.format(**h), "es_llm": es_llm.format(**h)})
            n += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", required=True)
    a = ap.parse_args()
    previos = {x["id"] for x in json.loads(Path(os.environ["T2C_BANCO_PREVIO"]).read_text(encoding="utf-8"))}
    rng = random.Random(SEMILLA)
    pub = _flores(Path(os.environ["T2_FLORES"]), rng) + _jrc(Path(os.environ["T2_JRC"]), rng, previos)
    banco = pub + _sintetico(rng)
    sal = Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    (sal / "banco.json").write_text(json.dumps(banco, ensure_ascii=False, indent=1), encoding="utf-8")
    (sal / "fuente_es_publico.tsv").write_text("".join(f"{x['id']}\t{x['es']}\n" for x in pub), encoding="utf-8")
    (sal / "fuente_en_publico.tsv").write_text("".join(f"{x['id']}\t{x['en']}\n" for x in pub), encoding="utf-8")
    print(len(banco), "segmentos")


if __name__ == "__main__":
    main()
