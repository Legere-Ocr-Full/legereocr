"""Cuentas de la verificacion de LEGERE_BASURA_FIGURA. Uso: python basuraverif_analisis.py CARPETA_TRABAJO BANCO [BANCO...]
BANCO = dln | graficos | info | diapos | nolatino | escaneos (lee manifiesto_BANCO.json y res_BANCO.jsonl).
Escribe CARPETA/apartadas_BANCO.json: cada linea apartada (por el Word, el Markdown o ambos) con su texto, confianza y, si hay verdad, su clase."""
from __future__ import annotations
import json, random, sys
from pathlib import Path

from rapidfuzz.distance import Levenshtein

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from basura_lib import clasificar  # noqa: E402
from legereocr.salidas.figuras_doc import _CLASES_FIGURA  # noqa: E402


def norm(s):
    return "".join(s.split()).casefold()


def boot(v, n=4000, sem=1):
    rnd = random.Random(sem); k = len(v)
    if not k:
        return (0, 0, 0)
    m = sorted(sum(v[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(v) / k, m[int(0.025 * n)], m[int(0.975 * n)]


def cer_textos(texto, textos):
    a = norm(texto)
    if not a:
        return 0.0
    conj = norm(" ".join(textos))
    if a in conj:
        return 0.0
    mejor = 1.0
    for t in textos:
        b = norm(t)
        if b:
            mejor = min(mejor, Levenshtein.distance(a, b) / max(len(a), len(b)))
    return mejor


def en_figura(ln, layout):
    cx, cy = (ln["c"][0] + ln["c"][2]) / 2, (ln["c"][1] + ln["c"][3]) / 2
    return any(c in _CLASES_FIGURA and b[0] <= cx <= b[2] and b[1] <= cy <= b[3] for c, _, b in layout)


def main():
    trab = Path(sys.argv[1])
    for banco in sys.argv[2:]:
        man = {m["id"]: m for m in json.loads((trab / f"manifiesto_{banco}.json").read_text("utf8"))}
        res = [json.loads(l) for l in (trab / f"res_{banco}.jsonl").read_text("utf8").splitlines() if l.strip()]
        sub = {}
        for r in res:
            sub.setdefault(man[r["id"]]["banco"], []).append(r)
        lista = []
        for nombre, rs in sorted(sub.items()):
            n = len(rs)
            con_fig = [r for r in rs if any(c in _CLASES_FIGURA for c, _, _ in r["layout"])]
            lin_fig = sum(1 for r in rs for ln in r["lineas"] if ln["t"].strip() and en_figura(ln, r["layout"]))
            lin_tot = sum(1 for r in rs for ln in r["lineas"] if ln["t"].strip())
            w_act = [r for r in rs if r["mov"]]
            m_act = [r for r in rs if not r["md_igual"]]
            mov = sum(len(r["mov"]) for r in rs)
            mdd = sum(len(r["md_drop"]) for r in m_act)
            sin_w = [r for r in rs if not r["mov"]]
            id_w = sum(1 for r in sin_w if r["word_igual"])
            sin_m = [r for r in rs if not r["md_drop"]]
            id_m = sum(1 for r in sin_m if r["md_igual"])
            ratio = [r["t"]["1"] / r["t"]["0"] for r in sin_w if r["t"]["0"] > 0]
            ratio_m = [r["tmd"]["1"] / r["tmd"]["0"] for r in sin_m if r["tmd"]["0"] > 0]
            print(f"\n== {banco}/{nombre}: {n} paginas, {len(con_fig)} con region de figura, {lin_tot} lineas ({lin_fig} dentro de figuras)")
            print(f"   Word actua en {len(w_act)} paginas, aparta {mov} lineas ({100*mov/max(lin_fig,1):.2f}% de las de figuras);"
                  f" Markdown cambia en {len(m_act)} paginas, omite {mdd} lineas")
            print(f"   identidad Word (paginas sin apartados) {id_w}/{len(sin_w)}; Markdown (sin lineas omitidas) {id_m}/{len(sin_m)}")
            print(f"   costo Word donde no actua {boot(ratio)}; Markdown donde no actua {boot(ratio_m)}")
            # lineas apartadas con su clase
            tp = tf = 0
            for r in rs:
                m = man[r["id"]]
                cl = {c["i"]: c for c in clasificar(m, {"W": r["W"], "H": r["H"], "lineas": [{"t": l["t"], "c": l["c"], "conf": l["conf"]} for l in r["lineas"]]})} if "celdas" in m else {}
                idx = sorted(set(r["mov"]) | (set(r["md_drop"]) if not r["md_igual"] else set()))
                for i in idx:
                    ln = r["lineas"][i]
                    via = ("W" if i in r["mov"] else "") + ("M" if (i in r["md_drop"] and not r["md_igual"]) else "")
                    clase = None
                    if "textos" in m:
                        clase = "v" if cer_textos(ln["t"], m["textos"]) <= 0.34 else "?"
                    elif "celdas" in m and i in cl:
                        clase = "v" if cl[i]["cer"] <= 0.5 else "?"
                    lista.append({"id": r["id"], "i": i, "texto": ln["t"], "conf": ln["conf"], "caja": ln["c"], "via": via,
                                  "clase": clase, "banco": nombre, "W": r["W"], "H": r["H"]})
            sel = [x for x in lista if x["banco"] == nombre]
            if sel and sel[0]["clase"] is not None:
                v = [x for x in sel if x["clase"] == "v"]
                vw = [x for x in v if "W" in x["via"]]; vm = [x for x in v if "M" in x["via"]]
                print(f"   con verdad: apartadas verdaderas Word {len(vw)}/{lin_tot} ({100*len(vw)/max(lin_tot,1):.3f}% de todas; "
                      f"{100*len(vw)/max(lin_fig,1):.2f}% de las de figuras); Markdown {len(vm)}  (>=4 car: W {sum(len(norm(x['texto']))>=4 for x in vw)}, M {sum(len(norm(x['texto']))>=4 for x in vm)})")
        (trab / f"apartadas_{banco}.json").write_text(json.dumps(lista, ensure_ascii=False), "utf8")
        print("apartadas guardadas:", len(lista))


if __name__ == "__main__":
    main()
