"""Generador del banco sintético de gráficos (fase inicial). Reproducible por semilla.

    python benchmark/graficos/generar.py [--n 300] [--semilla 0] [--salida benchmark/graficos/banco]

Escribe ``g000.png|jpg ...`` y ``verdad.json``. Cada entrada: tipo, título, categorías, series (tabla
generadora = la verdad), si imprime sus valores, la degradación aplicada y la geometría que usa el
oráculo clásico (caja del área de trazado, límites de ejes, colores por serie, centro y radio del
sector). Los datos son inventados; los rótulos, genéricos en español.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
from benchmark.calidad.sinteticas import ruidosa, torcida  # noqa: E402

TIPOS = ["barras", "barras_h", "agrupadas", "apiladas", "lineas", "sectores"]
PESOS = [0.22, 0.10, 0.16, 0.16, 0.20, 0.16]

MESES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio", "Agosto", "Septiembre", "Octubre"]
ZONAS = ["Norte", "Sur", "Centro", "Oriente", "Occidente", "Costa", "Andina", "Llanos"]
PRODUCTOS = ["Café", "Arroz", "Maíz", "Papa", "Plátano", "Yuca", "Cacao", "Frijol"]
AREAS = ["Salud", "Educación", "Vías", "Vivienda", "Cultura", "Deporte", "Ambiente", "Justicia"]
TRIM = ["Trim. 1", "Trim. 2", "Trim. 3", "Trim. 4"]
ANIOS = [str(a) for a in range(2016, 2026)]
CATEGORIAS = {"meses": MESES, "zonas": ZONAS, "productos": PRODUCTOS, "areas": AREAS, "anios": ANIOS}
SERIES = ["Ventas", "Gastos", "Ingresos", "Costos", "Producción", "Meta", "Real", "Presupuesto", "Ejecutado"]
TITULOS = ["Ejecución por periodo", "Resumen de resultados", "Comparativo anual", "Avance de metas",
           "Distribución del presupuesto", "Producción mensual", "Indicadores de gestión", "Balance por área"]
UNIDADES = ["Millones de pesos", "Unidades", "Toneladas", "Número de casos", "Miles de pesos"]
PALETAS = [
    ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf"],
    ["#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3", "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3"],
    ["#003f5c", "#bc5090", "#ffa600", "#58508d", "#ff6361", "#2f9e44", "#8a8a8a", "#a05195"],
    ["#222222", "#888888", "#cccccc", "#555555", "#aaaaaa", "#111111", "#777777", "#dddddd"],
]
ESTILOS = ["default", "ggplot", "bmh", "seaborn-v0_8-whitegrid", "classic", "fivethirtyeight"]


def fmt_es(v: float, dec: int, miles: bool) -> str:
    s = f"{v:,.{dec}f}" if miles else f"{v:.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _valores(rng: random.Random, n: int, dec: int, escala: float, lo: float = 0.18) -> list[float]:
    return [round(escala * rng.uniform(lo, 1.0), dec) for _ in range(n)]


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(round(255 * x)) for x in matplotlib.colors.to_rgb(c))


def especificar(i: int, semilla: int) -> dict:
    rng = random.Random(semilla * 100003 + i)
    tipo = rng.choices(TIPOS, PESOS)[0]
    fam = rng.choice(list(CATEGORIAS))
    pool = TRIM if (fam == "meses" and rng.random() < 0.25) else CATEGORIAS[fam]
    dec = rng.choice([0, 0, 1])
    escala = rng.choice([80, 100, 450, 1500, 9000, 45000])
    if tipo == "sectores":
        n = rng.randint(3, 6)
        w = [rng.uniform(0.6, 3.0) for _ in range(n)]
        pct = [round(100 * x / sum(w), 1) for x in w]
        pct[-1] = round(100.0 - sum(pct[:-1]), 1)
        if min(pct) < 4.0:
            pct = [round(100.0 / n, 1)] * (n - 1) + [round(100.0 - round(100.0 / n, 1) * (n - 1), 1)]
        cats = rng.sample(AREAS if fam in ("areas", "anios", "meses") else pool, n)
        series = {"": pct}
        dec = 1
    else:
        n = rng.randint(3, 4) if pool is TRIM else rng.randint(4, 8)
        n = min(n, len(pool))
        cats = pool[:n] if (fam in ("meses", "anios") or pool is TRIM) else rng.sample(pool, n)
        k = {"barras": 1, "barras_h": 1, "agrupadas": rng.randint(2, 3), "apiladas": rng.randint(2, 4),
             "lineas": rng.randint(1, 3)}[tipo]
        nombres = rng.sample(SERIES, k) if k > 1 else [""]
        series = {}
        for nm in nombres:
            if tipo == "lineas":
                base = rng.uniform(0.3, 0.8)
                v = [round(escala * min(1.0, max(0.12, base + rng.uniform(-0.25, 0.25))), dec) for _ in range(n)]
            elif tipo == "apiladas":
                v = _valores(rng, n, dec, escala / k, 0.25)
            else:
                v = _valores(rng, n, dec, escala)
            series[nm] = v
    return {
        "id": f"g{i:03d}", "tipo": tipo, "titulo": rng.choice(TITULOS), "unidad": rng.choice(UNIDADES),
        "categorias": cats, "series": series, "decimales": dec,
        "imprime_valores": rng.random() < 0.5,
        "miles": rng.random() < 0.85,
        "estilo": rng.choice(ESTILOS), "paleta": rng.randrange(len(PALETAS)),
        "dpi": rng.choice([72, 100, 100, 130, 150]),
        "ancho_in": round(rng.uniform(5.0, 8.0), 2), "alto_in": round(rng.uniform(3.4, 5.0), 2),
        "rot_x": 30 if (rng.random() < 0.2 and n > 5) else 0,
        "leyenda": rng.choice(["upper right", "upper left", "outside"]),
        "degradacion": rng.choices(["ninguna", "jpeg", "inclinada", "ruido"], [0.4, 0.3, 0.15, 0.15])[0],
        "grosor": rng.choice([1.5, 2.0, 2.5]),
        "semilla": rng.randrange(10**6),
    }


def dibujar(e: dict) -> tuple[np.ndarray, dict]:
    """Devuelve la imagen BGR y la geometría (px, origen arriba-izquierda) del gráfico limpio."""
    plt.close("all")
    try:
        plt.style.use(e["estilo"])
    except OSError:
        plt.style.use("default")
    cols = PALETAS[e["paleta"]]
    fig = plt.figure(figsize=(e["ancho_in"], e["alto_in"]), dpi=e["dpi"], facecolor="white")
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    cats, series, tipo, dec, miles = e["categorias"], e["series"], e["tipo"], e["decimales"], e["miles"]
    n, nombres = len(cats), list(series)
    k = len(nombres)
    imp = e["imprime_valores"]
    fs = 8
    geo: dict = {"colores": {}}
    if tipo == "apiladas":
        ymax = max(sum(series[s][c] for s in nombres) for c in range(n))
    elif tipo == "sectores":
        ymax = 100
    else:
        ymax = max(max(v) for v in series.values())
    top = ymax * (1.18 if imp else 1.08)
    if tipo in ("barras", "agrupadas"):
        w = 0.8 / k
        for j, s in enumerate(nombres):
            xs = np.arange(n) - 0.4 + w * (j + 0.5)
            ax.bar(xs, series[s], width=w, color=cols[j], label=s or None, edgecolor="none")
            geo["colores"][s] = _hex(cols[j])
            if imp:
                for x, v in zip(xs, series[s]):
                    ax.text(x, v + top * 0.01, fmt_es(v, dec, miles), ha="center", va="bottom", fontsize=fs)
        geo["ancho_barra"], geo["modo"] = w, "vertical"
    elif tipo == "barras_h":
        ax.barh(np.arange(n), series[""], height=0.6, color=cols[0], edgecolor="none")
        geo["colores"][""] = _hex(cols[0])
        geo["modo"] = "horizontal"
        if imp:
            for y, v in enumerate(series[""]):
                ax.text(v + top * 0.01, y, fmt_es(v, dec, miles), ha="left", va="center", fontsize=fs)
    elif tipo == "apiladas":
        base = np.zeros(n)
        for j, s in enumerate(nombres):
            ax.bar(np.arange(n), series[s], bottom=base, width=0.6, color=cols[j], label=s, edgecolor="none")
            geo["colores"][s] = _hex(cols[j])
            if imp:
                for x in range(n):
                    ax.text(x, base[x] + series[s][x] / 2, fmt_es(series[s][x], dec, miles), ha="center",
                            va="center", fontsize=fs - 1,
                            color="white" if j % 2 == 0 and e["paleta"] != 3 else "black")
            base += np.array(series[s])
        geo["modo"] = "apilado"
    elif tipo == "lineas":
        for j, s in enumerate(nombres):
            ax.plot(np.arange(n), series[s], color=cols[j], marker="o", linewidth=e["grosor"], markersize=5,
                    label=s or None)
            geo["colores"][s] = _hex(cols[j])
            if imp:
                for x, v in enumerate(series[s]):
                    ax.text(x, v + top * 0.02, fmt_es(v, dec, miles), ha="center", va="bottom", fontsize=fs - 1)
        geo["modo"] = "lineas"
    if tipo == "sectores":
        vals = series[""]
        pie_cols = [cols[j % len(cols)] for j in range(n)]
        auto = (lambda p: fmt_es(p, 1, False) + " %") if imp else None
        res = ax.pie(vals, colors=pie_cols, startangle=90, counterclock=False, autopct=auto, pctdistance=0.7,
                     textprops={"fontsize": fs}, wedgeprops={"edgecolor": "white", "linewidth": 1.0})
        ax.legend(res[0], cats, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=fs, frameon=False)
        ax.set_aspect("equal")
        geo["colores"] = {c: _hex(pie_cols[j]) for j, c in enumerate(cats)}
        geo["modo"] = "sectores"
        ax.set_title(e["titulo"], fontsize=10)
    else:
        pos = np.arange(n)
        if tipo == "barras_h":
            ax.set_ylim(n - 0.4, -0.6)
            ax.set_xlim(0, top)
            ax.set_yticks(pos, cats, fontsize=fs)
            ax.set_xlabel(e["unidad"], fontsize=fs)
            geo["lim"] = [0.0, top]
        else:
            ax.set_xlim(-0.6, n - 0.4)
            ax.set_ylim(0.0, top)
            ax.set_xticks(pos, cats, fontsize=fs, rotation=e["rot_x"], ha="right" if e["rot_x"] else "center")
            ax.set_ylabel(e["unidad"], fontsize=fs)
            geo["lim"] = [0.0, top]
            if e["miles"]:
                ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_es(v, 0, True)))
        ax.tick_params(labelsize=fs)
        ax.set_title(e["titulo"], fontsize=10)
        if k > 1:
            if e["leyenda"] == "outside":
                ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=fs, frameon=False)
            else:
                ax.legend(loc=e["leyenda"], fontsize=fs, frameon=False)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    alto = img.shape[0]
    bb = ax.get_window_extent()
    geo["caja"] = [float(bb.x0), float(alto - bb.y1), float(bb.x1), float(alto - bb.y0)]
    geo["n_cat"] = n
    if tipo == "sectores":
        geo["centro"] = [(geo["caja"][0] + geo["caja"][2]) / 2, (geo["caja"][1] + geo["caja"][3]) / 2]
        geo["radio"] = min(geo["caja"][2] - geo["caja"][0], geo["caja"][3] - geo["caja"][1]) / 2
    plt.close(fig)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), geo


def degradar(img: np.ndarray, e: dict) -> tuple[np.ndarray, dict]:
    """Aplica la degradación y devuelve (imagen, parámetros para invertirla)."""
    rng = random.Random(e["semilla"])
    par = {"giro": 0.0, "escala": 1.0, "jpeg": 0, "ruido": 0.0}
    modo = e["degradacion"]
    if modo == "inclinada":
        par["giro"] = round(rng.choice([-1, 1]) * rng.uniform(0.5, 2.0), 2)
        img = torcida(img, par["giro"])
    if modo == "ruido":
        par["escala"] = round(rng.uniform(0.6, 0.85), 2)
        h, w = img.shape[:2]
        img = cv2.resize(img, (int(w * par["escala"]), int(h * par["escala"])), interpolation=cv2.INTER_AREA)
        par["ruido"] = round(rng.uniform(4, 9), 1)
        img = ruidosa(img, par["ruido"], semilla=e["semilla"])
    if modo in ("jpeg", "inclinada", "ruido"):
        par["jpeg"] = rng.randint(30, 70)
    return img, par


def guardar(img: np.ndarray, ruta_sin_ext: Path, par: dict) -> Path:
    if par["jpeg"]:
        ruta = ruta_sin_ext.with_suffix(".jpg")
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, par["jpeg"]])
    else:
        ruta = ruta_sin_ext.with_suffix(".png")
        _, buf = cv2.imencode(".png", img)
    ruta.write_bytes(buf.tobytes())
    return ruta


def tabla_verdad(e: dict) -> list[list]:
    """La verdad como celdas ``[categoria, serie, valor]``."""
    return [[c, s, v[j]] for s, v in e["series"].items() for j, c in enumerate(e["categorias"])]


def generar(n: int, semilla: int, salida: Path) -> list[dict]:
    salida.mkdir(parents=True, exist_ok=True)
    banco = []
    for i in range(n):
        e = especificar(i, semilla)
        img, geo = dibujar(e)
        h0, w0 = img.shape[:2]
        img2, par = degradar(img, e)
        ruta = guardar(img2, salida / e["id"], par)
        e.update({"archivo": ruta.name, "geometria": geo, "tam_limpio": [w0, h0], "par_degradacion": par,
                  "tabla": tabla_verdad(e)})
        banco.append(e)
    (salida / "verdad.json").write_text(json.dumps(banco, ensure_ascii=False, indent=1), encoding="utf8")
    return banco


if __name__ == "__main__":
    import collections
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--salida", default=str(RAIZ / "benchmark" / "graficos" / "banco"))
    a = ap.parse_args()
    b = generar(a.n, a.semilla, Path(a.salida))
    print(len(b), "gráficos;", dict(collections.Counter(x["tipo"] for x in b)),
          "| imprimen valores:", sum(x["imprime_valores"] for x in b))
