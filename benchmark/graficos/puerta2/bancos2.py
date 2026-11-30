"""Bancos de la segunda puerta de anclaje (22-oct-2026): semillas nuevas (42xxx), AJUSTE y PRUEBA separados.

    python -I bancos2.py ajuste|prueba SALIDA

Variables de entorno (rutas fuera del repo): LEGERE_DESCARGAS, P2_EXCLUIR_PLOTQA (carpetas con ``verdad.json`` de
bancos PlotQA ya usados, separadas por «;»; ``p2_usados.py`` las lista). AJUSTE: diagramas sintéticos (semilla 42101).
PRUEBA: diagramas (42201), sintético español (42211), inglés (42212), años en el eje (42213) y PlotQA con filas que
ningún banco anterior usó (semilla 42214).
"""
from __future__ import annotations

import importlib.util
import io
import json
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

AQUI = Path(__file__).resolve().parent
RAIZ = Path(os.environ.get("LEGERE_WT") or AQUI.parents[2])
CUAR = Path(os.environ.get("LEGERE_DESCARGAS", ""))


def cargar(nombre: str, ruta: Path):
    spec = importlib.util.spec_from_file_location(nombre, ruta)
    m = importlib.util.module_from_spec(spec)
    sys.modules[nombre] = m
    spec.loader.exec_module(m)
    return m


VG = cargar("vg_bancos", RAIZ / "benchmark" / "verificacion" / "graficos4-puerta-oct22" / "bancos.py")
escribir, guardar_png, es_anio = VG.escribir, VG.guardar_png, VG.es_anio


def diagramas(salida: Path, semilla: int, n: int, nombre: str = "diag") -> None:
    """Flujo / organigrama / mapa mental / red: texto impreso y estructura, SIN datos (la tabla correcta es vacía)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sal = salida / nombre
    (sal / "png").mkdir(parents=True, exist_ok=True)
    rnd = random.Random(semilla)
    PAL = ["Start", "Validate input", "Parse request", "Check cache", "Query store", "Transform", "Retry", "Notify",
           "Audit log", "Approve", "Reject", "Publish", "Archive", "Review", "Merge", "Deploy", "Rollback", "End",
           "Intake", "Triage", "Escalate", "Close", "Sync", "Build", "Test", "Release"]
    ORG = ["CEO", "CTO", "CFO", "COO", "Design", "Backend", "Data", "Legal", "Sales", "Support", "Finance", "HR",
           "QA", "Ops", "Research", "Security"]
    out = []
    for k in range(n):
        tipo = ["flujo", "organigrama", "mente", "red"][k % 4]
        fig, ax = plt.subplots(figsize=(rnd.uniform(4.5, 8), rnd.uniform(3.2, 5.5)), dpi=rnd.choice([70, 90, 110, 150]))
        ax.axis("off")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        if tipo == "flujo":
            n_c = rnd.randint(5, 9)
            nom = [PAL[0], *rnd.sample(PAL[1:], n_c - 1)]
            cols = rnd.choice([2, 3, 4])
            for i, t in enumerate(nom):
                x, y = 1.3 + (i % cols) * (9 / cols), 9 - (i // cols) * 3.0
                ax.text(x, y, t, ha="center", va="center", fontsize=rnd.choice([8, 9, 10]),
                        bbox=dict(boxstyle=rnd.choice(["round", "square", "larrow"]), fc="#dfe9f5", ec="k"))
                if i:
                    px, py = 1.3 + ((i - 1) % cols) * (9 / cols), 9 - ((i - 1) // cols) * 3.0
                    ax.annotate("", xy=(x, y + 0.5), xytext=(px, py - 0.5), arrowprops=dict(arrowstyle="->"))
        elif tipo == "organigrama":
            nom = rnd.sample(ORG, 8)
            ax.text(5, 9, nom[0], ha="center", bbox=dict(boxstyle="square", fc="#f5e6c8", ec="k"))
            for i, t in enumerate(nom[1:4]):
                x = 2 + i * 3
                ax.text(x, 6, t, ha="center", bbox=dict(boxstyle="square", fc="#e4f0e0", ec="k"))
                ax.plot([5, x], [8.7, 6.4], "k-", lw=1)
            for i, t in enumerate(nom[4:]):
                x = 1 + i * 2
                ax.text(x, 2.5, t, ha="center", bbox=dict(boxstyle="square", fc="#f0e0e8", ec="k"))
                ax.plot([2 + (i % 3) * 3, x], [5.6, 2.9], "k-", lw=1)
        elif tipo == "mente":
            nom = rnd.sample(ORG + PAL, 7)
            ax.text(5, 5, nom[0], ha="center", fontsize=11, bbox=dict(boxstyle="circle", fc="#ffe9a8", ec="k"))
            for i, t in enumerate(nom[1:]):
                a = 2 * np.pi * i / 6
                x, y = 5 + 3.8 * np.cos(a), 5 + 3.8 * np.sin(a)
                ax.plot([5, x], [5, y], "k-", lw=1)
                ax.text(x, y, t, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#d6ecf3", ec="k"))
        else:
            nom = rnd.sample(ORG + PAL, rnd.randint(5, 8))
            pts = [(rnd.uniform(1, 9), rnd.uniform(1, 9)) for _ in nom]
            for i in range(1, len(pts)):
                j = rnd.randrange(i)
                ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], "-", color="#555", lw=1)
            for (x, y), t in zip(pts, nom):
                ax.text(x, y, t, ha="center", va="center", fontsize=9, bbox=dict(boxstyle="round", fc="#e8dff5", ec="k"))
        buf = io.BytesIO()
        fig.savefig(buf, format="png")
        plt.close(fig)
        img = cv2.imdecode(np.frombuffer(buf.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        out.append({"id": f"dg_{k:02d}", "archivo": guardar_png(sal, f"dg_{k:02d}", img), "tipo": "neg_diagrama",
                    "sub": tipo})
    escribir(sal, out)


def sinteticos(salida: Path, sa: int, sb: int, sanios: int, n: int = 60) -> None:
    gen = cargar("generar_a", RAIZ / "benchmark" / "graficos" / "generar.py")
    sal = salida / "sintA"
    sal.mkdir(parents=True, exist_ok=True)
    banco = gen.generar(n, sa, sal)
    escribir(sal, [{"id": e["id"], "archivo": e["archivo"], "tipo": e["tipo"], "tabla": e["tabla"]} for e in banco])
    sal = salida / "anios"
    sal.mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(600):
        e = gen.especificar(i, sanios)
        if e["tipo"] == "sectores" or not all(es_anio(c) for c in e["categorias"]) or len(out) >= n:
            continue
        img, _geo = gen.dibujar(e)
        img2, par = gen.degradar(img, e)
        ruta = gen.guardar(img2, sal / e["id"], par)
        out.append({"id": e["id"], "archivo": ruta.name, "tipo": e["tipo"], "tabla": gen.tabla_verdad(e),
                    "degradacion": e["degradacion"], "rot_x": e["rot_x"]})
    escribir(sal, out)
    gb = cargar("generar_b", RAIZ / "benchmark" / "verificacion" / "graficos4-oct22" / "generar_b.py")
    sal = salida / "sintB"
    (sal / "png").mkdir(parents=True, exist_ok=True)
    out = []
    for i in range(n):
        e = gb.espec(i, sb)
        img = gb.dibujar(e)
        ext = ".png"
        if e["jpeg"]:
            _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, e["jpeg"]])
            ext = ".jpg"
        else:
            _, buf = cv2.imencode(".png", img)
        (sal / "png" / (e["id"] + ext)).write_bytes(buf.tobytes())
        tabla = [[c, s, v[j]] for s, v in e["series"].items() for j, c in enumerate(e["cats"])]
        out.append({"id": e["id"], "archivo": "png/" + e["id"] + ext, "tipo": e["tipo"], "tabla": tabla})
    escribir(sal, out)


def plotqa(salida: Path, semilla: int) -> None:
    import pyarrow.parquet as pq
    t1 = cargar("plotqa_t1", RAIZ / "benchmark" / "verificacion" / "graficos-t1-oct21" / "plotqa.py")
    usados: set[str] = set()
    for d in filter(None, os.environ.get("P2_EXCLUIR_PLOTQA", "").split(";")):
        usados |= {e["id"] for e in json.loads((Path(d) / "verdad.json").read_text(encoding="utf8"))}
    pf = pq.ParquetFile(CUAR / "plotqa_v" / "test0.parquet")
    cand = {"barras_v": [], "barras_h": [], "linea": []}
    fila = 0
    for b in pf.iter_batches(batch_size=500, columns=["text"]):
        for t in b.column(0).to_pylist():
            tipo, tabla = t1.clasificar(t)
            if tipo and tabla and f"p{fila}" not in usados and tipo in cand:
                cand[tipo].append((fila, tabla))
            fila += 1
    print("candidatos", {k: len(v) for k, v in cand.items()}, "excluidos", len(usados), flush=True)
    rnd = random.Random(semilla)
    elegidos = {}
    for k, c in (("barras_v", 25), ("barras_h", 25), ("linea", 60)):
        for f, tabla in rnd.sample(cand[k], min(c, len(cand[k]))):
            elegidos[f] = (k, tabla)
    sal = salida / "plotqa"
    (sal / "png").mkdir(parents=True, exist_ok=True)
    lista = []
    fila = 0
    for b in pf.iter_batches(batch_size=200, columns=["image"]):
        for im in b.column(0).to_pylist():
            if fila in elegidos:
                tipo, tabla = elegidos[fila]
                (sal / "png" / f"p{fila}.png").write_bytes(im["bytes"])
                lista.append({"id": f"p{fila}", "archivo": f"png/p{fila}.png", "tipo": tipo, "tabla": tabla})
            fila += 1
    escribir(sal, lista)


if __name__ == "__main__":
    sal = Path(sys.argv[2])
    sal.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "ajuste":
        diagramas(sal, 42101, 32)
    else:
        diagramas(sal, 42201, 48)
        sinteticos(sal, 42211, 42212, 42213)
        plotqa(sal, 42214)
