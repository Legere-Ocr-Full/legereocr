"""Paso 4: puntúa la caché (calidad, invento, USD reales, latencia, comparación pareada con IC95) y contrasta H1-H4.

    python -I -X utf8 benchmark/comparativa/vlm_api/puntuar.py [--salida resultados.json]

Necesita ``rapidfuzz`` (python del repo). Solo escribe cifras agregadas; el texto de las páginas no sale de VLM_TRABAJO.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import comun  # noqa: E402
from costo_pagina import S_PAG_LEGERE, S_PAG_BASE, USD_HORA_CPU  # noqa: E402

USD_CPU_PAG = USD_HORA_CPU / 3600 * S_PAG_LEGERE[S_PAG_BASE]       # mismo supuesto que costo_pagina.py
# métrica principal por banco y sentido (True = menor es mejor)
PRINCIPAL = {"omni": ("cer", True), "xfund_deg": ("cer", True), "cord": ("f1_laxo", False), "xfund_kv": ("f1_80", False)}


def _j(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf8"))


def salida_de(t: Path, nombre: str, item: dict):
    """(texto de salida, registro de caché | None). La pila a es la salida plana de Legere."""
    if nombre == "a_legere":
        return _j(t / "ocr" / f"{item['id']}.json")["plano"], None
    f = t / "cache" / nombre / f"{item['id']}.json"
    if not f.exists():
        return None, None
    r = _j(f)
    return r["texto"], r


def puntuar_item(item: dict, texto: str, verdad: dict, ocr: dict, es_a: bool) -> dict:
    ocr_txt = ocr["plano"] + "\n" + ocr["lay"]
    if item["tarea"] == "T1":
        permitido = set(comun.palabras(verdad["todo"], 3)) | (set() if es_a else set(comun.palabras(ocr_txt, 3)))
        inv, n = comun.tasa_invento_palabras(texto, permitido)
        return {"cer": comun.cer(verdad["texto"], texto), "f1_palabras": comun.f1_bolsa(verdad["todo"], texto)["f1"],
                "inv": inv, "n_inv": n}
    base = comun.alfanum(verdad["todo"]) + "|" + comun.alfanum(ocr_txt)
    js = comun.extraer_json(texto)
    if item["banco"] == "cord":
        valores = [v for _, v in comun.aplanar(js)] if js is not None else []
        f = comun.f1_cord(verdad["hojas"], js)
        met = {"f1_estricto": f["estricto"]["f1"], "f1_laxo": f["laxo"]["f1"]}
    else:
        pares = comun.pares_de_salida(js)
        valores = [v for _, v in pares]
        gt = [tuple(p) for p in verdad["pares"]]
        met = {"f1_100": comun.f1_pares(gt, pares, 1.0)["f1"], "f1_80": comun.f1_pares(gt, pares, 0.8)["f1"]}
    evaluables = [comun.alfanum(v) for v in valores if len(comun.alfanum(v)) >= 2]
    met.update({"json_valido": js is not None, "inv": sum(1 for v in evaluables if v not in base), "n_inv": len(evaluables)})
    return met


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida")
    a = ap.parse_args()
    t = comun.trabajo()
    man = comun.cargar_manifiesto(t)
    sim = _j(t / "simulacion.json") if (t / "simulacion.json").exists() else {}
    filas: dict[tuple[str, str], dict] = {}                   # (pila, id) -> métricas + costo + latencia
    for item in man:
        verdad, ocr = _j(t / "verdad" / f"{item['id']}.json"), _j(t / "ocr" / f"{item['id']}.json")
        for nombre, pila in comun.PILAS.items():
            if item["tarea"] not in pila.get("tareas", ("T1", "T2")):
                continue
            texto, reg = salida_de(t, nombre, item)
            if texto is None:
                continue
            fila = puntuar_item(item, texto, verdad, ocr, nombre == "a_legere")
            usd_llm = reg["usd"] if reg else 0.0
            lat_llm = reg["latencia_s"] if reg else 0.0
            usa_legere = pila["modalidad"] == "texto"
            fila.update({"banco": item["banco"], "usd_llm": usd_llm,
                         "usd": usd_llm + (USD_CPU_PAG if usa_legere else 0.0),
                         "lat": lat_llm + (ocr["seg"] if usa_legere else 0.0), "lat_llm": lat_llm})
            if reg:
                u = reg["usage"]
                det = u.get("prompt_tokens_details") or {}
                fila.update({"tok_in": u.get("prompt_tokens", 0), "tok_out": u.get("completion_tokens", 0),
                             "tok_img": det.get("image_tokens"), "trunc": reg.get("fin") == "length"})
                if pila["modalidad"] == "imagen":
                    fila["tok_img_est"] = comun.tokens_imagen(item["w_vlm"], item["h_vlm"], comun.MAX_PIX_DEFECTO)
            filas[(nombre, item["id"])] = fila

    res: dict = {"usd_cpu_pag": USD_CPU_PAG, "paginas": {}, "calidad": {}, "pareado": {}}
    bancos = sorted({m["banco"] for m in man})
    pilas = list(comun.PILAS)
    for b in bancos:
        res["paginas"][b] = sum(1 for m in man if m["banco"] == b)
        res["calidad"][b] = {}
        for p in pilas:
            fs = [f for (n, i), f in filas.items() if n == p and f["banco"] == b]
            if not fs:
                continue
            claves = sorted({k for f in fs for k, v in f.items() if isinstance(v, float) and k not in ("usd", "usd_llm", "lat", "lat_llm")}
                            - {"tok_in", "tok_out"})
            r = {"n": len(fs), **{k: statistics.fmean(f[k] for f in fs if k in f) for k in claves}}
            r.update({k + "_mediana": statistics.median(f[k] for f in fs if k in f) for k in claves})   # robusta a páginas con GT incompleto
            n_inv = sum(f["n_inv"] for f in fs)
            r["tasa_invento"] = sum(f["inv"] for f in fs) / n_inv if n_inv and p != "a_legere" else None
            r["json_invalido"] = sum(1 for f in fs if f.get("json_valido") is False)
            r["truncadas"] = sum(1 for f in fs if f.get("trunc"))
            r["usd_por_millon_real"] = statistics.fmean(f["usd"] for f in fs) * 1e6
            r["lat_p50_s"] = comun.percentil([f["lat"] for f in fs], .5)
            r["lat_p95_s"] = comun.percentil([f["lat"] for f in fs], .95)
            r["lat_llm_p50_s"] = comun.percentil([f["lat_llm"] for f in fs], .5)
            if any("tok_in" in f for f in fs):
                r["tok_in_medio"] = statistics.fmean(f["tok_in"] for f in fs if "tok_in" in f)
                r["tok_out_medio"] = statistics.fmean(f["tok_out"] for f in fs if "tok_out" in f)
            if any("tok_img_est" in f for f in fs):
                est = statistics.fmean(f["tok_img_est"] for f in fs if "tok_img_est" in f)
                facturado = [f["tok_img"] for f in fs if f.get("tok_img") is not None]
                r["h4_tokens_imagen_estimados"] = est
                r["h4_tokens_imagen_facturados"] = statistics.fmean(facturado) if facturado else None
                r["h4_razon_prompt_facturado_sobre_estimado"] = r["tok_in_medio"] / (est + comun.INSTR_A)
            res["calidad"][b][p] = r
        # pareado en la métrica principal
        met, menor = PRINCIPAL[b]
        res["pareado"][b] = {"metrica": met, "menor_es_mejor": menor, "pares": {}}
        for i, p in enumerate(pilas):
            for q in pilas[i + 1:]:
                comunes = sorted(i2 for (n, i2), f in filas.items() if n == p and f["banco"] == b and (q, i2) in filas)
                if len(comunes) >= 5:
                    res["pareado"][b]["pares"][f"{p} - {q}"] = comun.ic95_pareado(
                        [filas[(p, i2)][met] for i2 in comunes], [filas[(q, i2)][met] for i2 in comunes])
    res["costo_simulado"] = {n: {"usd_total": f["usd"], "paginas": f["paginas"]} for n, f in sim.get("pilas", {}).items()}
    res["gasto_real_usd"] = sum(f["usd_llm"] for f in filas.values())
    if args_salida := a.salida:
        Path(args_salida).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf8")
    imprimir(res)


def imprimir(res: dict) -> None:
    print(f"gasto real acumulado: {res['gasto_real_usd']:.4f} USD; CPU de Legere por página: {res['usd_cpu_pag'] * 1e6:.0f} USD/M")
    for b, d in res["calidad"].items():
        met, menor = PRINCIPAL[b]
        print(f"\n== {b} ({res['paginas'][b]} págs) métrica principal {met} ({'menor' if menor else 'mayor'} es mejor)")
        for p, r in d.items():
            inv = "n/a" if r["tasa_invento"] is None else f"{r['tasa_invento']:.4f}"
            print(f"  {p:16s} n={r['n']:3d} {met}={r.get(met, float('nan')):.4f} (mediana {r.get(met + '_mediana', float('nan')):.4f}) invento={inv} USD/M={r['usd_por_millon_real']:.0f} "
                  f"lat p50/p95={r['lat_p50_s']:.1f}/{r['lat_p95_s']:.1f}s")
        for par, ic in res["pareado"][b]["pares"].items():
            print(f"    {par}: dif={ic['dif']:+.4f} IC95 [{ic['lo']:+.4f}, {ic['hi']:+.4f}] n={ic['n']} {'SIGNIF' if ic['signif'] else 'n.s.'}")
        for p, r in d.items():
            if "h4_tokens_imagen_estimados" in r:
                print(f"  H4 {p}: imagen estimada {r['h4_tokens_imagen_estimados']:.0f} / facturada "
                      f"{r['h4_tokens_imagen_facturados']} / razón prompt {r['h4_razon_prompt_facturado_sobre_estimado']:.2f}")


if __name__ == "__main__":
    main()
