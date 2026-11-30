"""Mide variantes de la puerta de anclaje sobre el cache de ``p2_cache.py`` (sin volver a llamar al modelo).

    python -I p2_analizar.py CONFIG.json rasgos                 # AJUSTE: rasgos de positivos y negativos
    python -I p2_analizar.py CONFIG.json ajuste [visto]         # rejilla de reglas (por defecto sobre AJUSTE)
    python -I p2_analizar.py CONFIG.json evaluar REGLA.json [prueba|visto|ajuste]   # una regla contra la actual

CONFIG: {"bancos": {nombre: {"verdad": dir, "cache": json, "rol": "ajuste|prueba|visto", "clase": "pos|neg"}}}
Rol «ajuste»: donde se elige la regla. «prueba»: bancos nuevos que se miran UNA vez con la regla elegida. «visto»:
bancos de las verificaciones anteriores (secundarios; también los de PRUEBA de g4). ``evaluar ... prueba`` es lo único
que lee los bancos de PRUEBA.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_WT") or Path(__file__).resolve().parents[3])
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "graficos"))
import puntuar as P  # noqa: E402
from g4_medir import celdas_estricta  # noqa: E402

from legereocr.graficos.chart2table import celdas_de_texto  # noqa: E402
from legereocr.graficos.puerta import Regla, juzgar, medir_anclaje  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ACTUAL = Regla()


def tup(t):
    return [(str(a), str(b), float(c)) for a, b, c in t]


def cargar(cfg: dict, rol: str | None, clase: str | None = None) -> list[dict]:
    """Registros normalizados. Los bancos con ``particion`` (DocLayNet de g4) se reparten por ella."""
    out = []
    for nombre, b in cfg["bancos"].items():
        if clase and b["clase"] != clase:
            continue
        ver = {e["id"]: e for e in json.loads((Path(b["verdad"]) / "verdad.json").read_text(encoding="utf8"))}
        for i, x in json.loads(Path(b["cache"]).read_text(encoding="utf8")).items():
            rol_r = b["rol"]
            if "particion" in x:
                rol_r = "ajuste" if x["particion"] == "ajuste" else "visto"
            if rol and rol_r != rol:
                continue
            celdas = []
            if x.get("texto") and not x["f2_pasa"]:
                celdas = celdas_de_texto(x["texto"], x.get("pc"))
            r = {"banco": nombre, "id": i, "tipo": x["tipo"], "clase": b["clase"], "rol": rol_r, "celdas": celdas,
                 "llama": bool(celdas), "lado": min(x["alto"], x["ancho"]), "lado_max": max(x["alto"], x["ancho"]),
                 "l1": x["lineas1"], "l2": x["lineas2"], "t1": x["t1"], "t2": x["t2"], "sub": x.get("sub", "")}
            if b["clase"] == "pos":
                v = tup(ver[i]["tabla"])
                f2 = tup(x["f2"])
                est = "plotqa" in nombre.lower() and x["tipo"] in ("linea", "barras_v")
                if celdas:
                    mod = (tup(celdas_estricta(x["texto"])[0]) if est
                           else tup([[c.categoria, c.serie, c.valor] for c in celdas]))
                else:
                    mod = []
                r["s_f2"] = P.puntuar_grafico(f2, v)["rms_f1"]
                r["s_off"] = r["s_f2"] if (not mod) else P.puntuar_grafico(mod, v)["rms_f1"]
            out.append(r)
    return out


_memo: dict = {}


def motivo(r: dict, regla: Regla) -> str:
    """"" si la lectura del modelo pasa la puerta; si no, el motivo. Solo si el modelo se llamó y dio tabla."""
    if not r["llama"]:
        return ""
    k = (r["banco"], r["id"], tuple(asdict(regla).values()))
    if k in _memo:
        return _memo[k]
    if r["lado"] < regla.lado_min:
        m = "lado"
    else:
        a = medir_anclaje(r["celdas"], r["l1"], tolerancia_anios=regla.tolerancia_anios)
        m = juzgar(a, regla)
        if m and regla.ampliar_lado and r["lado_max"] < regla.ampliar_lado:
            a = medir_anclaje(r["celdas"], r["l1"], tolerancia_anios=regla.tolerancia_anios, textos_extra=r["l2"])
            m = juzgar(a, regla)
    _memo[k] = m
    return m


def rechaza(r: dict, regla: Regla) -> bool:
    return bool(motivo(r, regla))


def puntajes(pos: list[dict], regla: Regla) -> list[float]:
    return [r["s_f2"] if rechaza(r, regla) else r["s_off"] for r in pos]


def fila_pos(nombre: str, pos: list[dict], regla: Regla, ref: Regla) -> str:
    if not pos:
        return f"| {nombre} | 0 | | | | |"
    a, b, c = puntajes(pos, regla), puntajes(pos, ref), [r["s_off"] for r in pos]
    d, lo, hi = P.ic95_dif(a, b)
    d0, lo0, hi0 = P.ic95_dif(a, c)
    return (f"| {nombre} | {len(pos)} | {sum(r['llama'] for r in pos)} | {sum(rechaza(r, ref) for r in pos)} -> "
            f"{sum(rechaza(r, regla) for r in pos)} | {sum(a)/len(a):.3f} | {d:+.4f} [{lo:+.4f}, {hi:+.4f}] | "
            f"{d0:+.4f} [{lo0:+.4f}, {hi0:+.4f}] |")


CAB_POS = ["| banco | n | llama modelo | rechazadas (actual -> regla) | RMS-F1 regla | Δ vs puerta actual [IC95] | Δ vs sin puerta [IC95] |",
           "|---|---|---|---|---|---|---|"]


def clase_neg(r: dict) -> str:
    if r["banco"].endswith("diag"):
        return "diagramas"
    t = r["tipo"]
    return {"neg_picture": "foto/dibujo (DocLayNet)", "neg_text": "párrafo (DocLayNet)", "neg_table": "tabla en imagen",
            "grafico_doclaynet": "gráfico real DocLayNet", "neg_foto": "fotos de documentos",
            "neg_recibo": "recibos", "neg_formulario": "formularios", "neg_diagrama": "diagramas"}.get(t, t)


def tabla_neg(neg: list[dict], reglas: dict[str, Regla]) -> list[str]:
    clases = sorted({clase_neg(r) for r in neg})
    out = ["| clase | n | fabrica sin puerta | " + " | ".join(reglas) + " |", "|---|---|---|" + "---|" * len(reglas)]
    for c in clases + ["TOTAL"]:
        sub = [r for r in neg if c == "TOTAL" or clase_neg(r) == c]
        fab = [r for r in sub if r["llama"]]
        celdas = [str(sum(1 for r in fab if not rechaza(r, g))) for g in reglas.values()]
        out.append(f"| {c} | {len(sub)} | {len(fab)} | " + " | ".join(celdas) + " |")
    return out


def rasgos(cfg: dict) -> None:
    import statistics
    for rol in ("ajuste",):
        print(f"\n## Rasgos ({rol})\n")
        for clase in ("pos", "neg"):
            recs = [r for r in cargar(cfg, rol, clase) if r["llama"]]
            print(f"\n### {clase}: {len(recs)} lecturas del modelo\n")
            print("| banco | tipo | id | lado | etiq | ancl | frac | n_num | val_ancla | rech | motivo |\n|---|---|---|---|---|---|---|---|---|---|---|")
            for r in recs:
                a = medir_anclaje(r["celdas"], r["l1"])
                m = motivo(r, ACTUAL)
                print(f"| {r['banco']} | {r['tipo']} | {r['id']} | {r['lado']} | {a.n_etiquetas} | {a.n_ancladas} | "
                      f"{a.fraccion:.2f} | {a.n_numeros} | {a.valores_ancla:.2f} | {int(bool(m))} | {m[:40]} |")


REJILLA = {
    "actual": ACTUAL,
    "H1 k=2": replace(ACTUAL, min_numeros=2),
    "H1 k=3": replace(ACTUAL, min_numeros=3),
    "H1 k=4": replace(ACTUAL, min_numeros=4),
    "H1 k=5": replace(ACTUAL, min_numeros=5),
    "H1 val>=.1": replace(ACTUAL, min_valores=0.1),
    "H1 val>=.25": replace(ACTUAL, min_valores=0.25),
    "H2 anios": replace(ACTUAL, tolerancia_anios=True),
    "H3 amp<800": replace(ACTUAL, ampliar_lado=800),
    "H3 amp<2000": replace(ACTUAL, ampliar_lado=2000),
    "H2+H3": replace(ACTUAL, tolerancia_anios=True, ampliar_lado=2000),
    "H1k3+H2": replace(ACTUAL, min_numeros=3, tolerancia_anios=True),
    "H1k3+H2+H3": replace(ACTUAL, min_numeros=3, tolerancia_anios=True, ampliar_lado=2000),
}


def ajuste(cfg: dict, extra: dict[str, Regla] | None = None, rol: str = "ajuste") -> None:
    pos = cargar(cfg, rol, "pos")
    neg = cargar(cfg, rol, "neg")
    reglas = {**REJILLA, **(extra or {})}
    print(f"## Positivos {rol}\n")
    for nombre, g in reglas.items():
        print(f"\n### {nombre}\n")
        print("\n".join(CAB_POS))
        for b in sorted({r["banco"] for r in pos}):
            print(fila_pos(b, [r for r in pos if r["banco"] == b], g, ACTUAL))
        print(fila_pos("POOLED", pos, g, ACTUAL))
    print(f"\n## Negativos {rol} (cuántos siguen fabricando)\n")
    print("\n".join(tabla_neg(neg, reglas)))


def evaluar(cfg: dict, regla_json: str, rol: str) -> None:
    regla = Regla(**json.loads(Path(regla_json).read_text(encoding="utf8")))
    pos, neg = cargar(cfg, rol, "pos"), cargar(cfg, rol, "neg")
    print(f"## {rol}: regla {asdict(regla)}\n")
    print("\n".join(CAB_POS))
    for b in sorted({r["banco"] for r in pos}):
        print(fila_pos(b, [r for r in pos if r["banco"] == b], regla, ACTUAL))
    print(fila_pos("POOLED", pos, regla, ACTUAL))
    print("\nNegativos (lecturas del modelo que siguen entregándose)\n")
    print("\n".join(tabla_neg(neg, {"actual": ACTUAL, "regla": regla})))
    t1 = [r["t1"] for r in pos + neg]
    t2 = [r["t2"] for r in pos + neg]
    if t1:
        print(f"\nOCR del recorte: ×1 mediana {1000*statistics.median(t1):.0f} ms, ×2 mediana {1000*statistics.median(t2):.0f} ms (con carga)")


if __name__ == "__main__":
    import statistics  # noqa: F401
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    modo = sys.argv[2]
    if modo == "rasgos":
        rasgos(cfg)
    elif modo == "ajuste":
        ajuste(cfg, rol=sys.argv[3] if len(sys.argv) > 3 else "ajuste")
    elif modo == "evaluar":
        evaluar(cfg, sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "ajuste")
