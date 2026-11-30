"""Resume corridas de correr_motor.py por banco. Uso: python resumen.py MANIFIESTO.json etiqueta=archivo.jsonl [...]

a: acierto de orientacion de pagina por giro, CER medio (cer del corpus GT) y ms/pagina.
b, c, d: recall de palabras (multiconjunto, sin tildes ni mayusculas) por grupo de la verdad.
e: falsas alarmas sobre casos reales (pagina girada o linea volteada); no hay verdad.
"""
import json, re, sys, unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
from metricas import cer  # noqa: E402


def toks(t):
    t = unicodedata.normalize("NFD", t.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.findall(r"[a-z0-9]+", t)


def recall(verdad, texto):
    ok, tot = 0, 0
    hay = Counter(toks(texto))
    for w, n in Counter(toks(" ".join(verdad))).items():
        ok += min(n, hay[w]); tot += n
    return ok, tot


def cargar(ruta):
    return {r["clave"]: r for r in (json.loads(l) for l in Path(ruta).read_text(encoding="utf-8").splitlines() if l.strip())}


def main():
    man = {m["clave"]: m for m in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    corridas = {a.split("=")[0]: cargar(a.split("=", 1)[1]) for a in sys.argv[2:]}
    gts = {}
    print("banco a (acierto angulo | CER medio | ms/pag)")
    for et, rs in corridas.items():
        fila = []
        for g in (0, 90, 180, 270):
            cl = [k for k, m in man.items() if m["banco"] == "a" and m["giro"] == g and k in rs and "error" not in rs[k]]
            ok = sum(rs[k]["angulo"] == g for k in cl)
            ce = []
            for k in cl:
                gp = man[k]["gt"]
                gts.setdefault(gp, Path(gp).read_text(encoding="utf-8"))
                ce.append(cer(gts[gp], rs[k]["texto"]))
            fila.append(f"{g}: {ok}/{len(cl)} cer {np.mean(ce) if ce else float('nan'):.4f}")
        ms = np.mean([r["ms"] for k, r in rs.items() if man[k]["banco"] == "a" and "ms" in r])
        print(f"  {et:22s} " + " | ".join(fila) + f" | {ms:.0f} ms")
    for banco in "bcd":
        print(f"banco {banco} (recall de palabras por grupo | ms/pag)")
        for et, rs in corridas.items():
            cl = [k for k, m in man.items() if m["banco"] == banco and k in rs and "error" not in rs[k]]
            if not cl:
                continue
            partes = []
            for gr in man[cl[0]]["grupos"]:
                ok = tot = 0
                for k in cl:
                    o, t = recall(man[k]["grupos"].get(gr, []), rs[k]["texto"]); ok += o; tot += t
                partes.append(f"{gr} {ok / max(tot, 1):.3f}")
            print(f"  {et:22s} " + " | ".join(partes) + f" | {np.mean([rs[k]['ms'] for k in cl]):.0f} ms (n={len(cl)})")
    print("banco e (falsas alarmas sobre casos reales)")
    for et, rs in corridas.items():
        cl = [k for k, m in man.items() if m["banco"] == "e" and k in rs and "error" not in rs[k]]
        pag = sum(bool(rs[k].get("angulo")) for k in cl)
        lin = sum(bool(rs[k].get("n_volteadas")) or any(rs[k].get("angulos_linea", [])) for k in cl)
        print(f"  {et:22s} paginas giradas {pag}/{len(cl)} | paginas con linea volteada {lin}/{len(cl)}")


main()
