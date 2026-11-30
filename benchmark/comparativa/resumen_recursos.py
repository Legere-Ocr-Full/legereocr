"""Resume rec_estable.json / rec_frio.json / rec_rend.json (correr_recursos.py) en tablas Markdown: mediana de las rondas.

  python -I benchmark/comparativa/resumen_recursos.py DIR_CON_LOS_JSON
"""
import json
import statistics
import sys
from pathlib import Path


def med(v):
    v = [x for x in v if x is not None]
    return round(statistics.median(v), 2) if v else None


def agrupar(filas, clave=lambda r: r["celda"]):
    g = {}
    for r in filas:
        g.setdefault(clave(r), []).append(r)
    return g


def cargar(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else []


def main() -> int:
    d = Path(sys.argv[1])
    est = cargar(d / "rec_estable.json")
    if est:
        print("### Estable (20 paginas, 8 nucleos fisicos, 8 hilos; mediana de rondas)\n")
        print("| celda | rondas | s/pag | CPU-s/pag | pared total s | RAM pico MB | pag/min | tope |")
        print("|---|---|---|---|---|---|---|---|")
        for c, rs in agrupar(est).items():
            print(f"| {c} | {len(rs)} | {med([r.get('s_pag_mediana') for r in rs])} | "
                  f"{med([r.get('cpu_s_pag_mediana') for r in rs])} | {med([r['pared_proceso_s'][0] for r in rs])} | "
                  f"{med([r['ram_pico_ws_mb'][0] for r in rs])} | {med([r.get('paginas_por_min') for r in rs])} | "
                  f"{'ABORTADO' if any(r.get('abortado_por_tope_ram') for r in rs) else 'ok'} |")
    fr = cargar(d / "rec_frio.json")
    if fr:
        print("\n### Arranque en frio (1 pagina, sin calentar: pared hasta la 1a pagina lista)\n")
        print("| celda | rondas | pared s | RAM pico MB |")
        print("|---|---|---|---|")
        for c, rs in agrupar(fr).items():
            print(f"| {c} | {len(rs)} | {med([r['pared_proceso_s'][0] for r in rs])} | "
                  f"{med([r['ram_pico_ws_mb'][0] for r in rs])} |")
    rd = cargar(d / "rec_rend.json")
    if rd:
        print("\n### Rendimiento con N procesos (8 nucleos fisicos compartidos)\n")
        print("| celda | N | hilos/proceso | pag/min | RAM pico suma MB |")
        print("|---|---|---|---|---|")
        for (c, n), rs in agrupar(rd, lambda r: (r["celda"], r["n_procesos"])).items():
            print(f"| {c} | {n} | {rs[0].get('hilos_por_proceso')} | {med([r.get('paginas_por_min') for r in rs])} | "
                  f"{med([sum(r['ram_pico_ws_mb']) for r in rs])} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
