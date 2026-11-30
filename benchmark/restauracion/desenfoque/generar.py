r"""Banco de DESENFOQUE: mismo modelo que ``fotometria/banco_duro.py`` (I = T + (P-T)*pagina_desenfocada, x0.6, ruido 2.0,
JPEG 85, papel 235 / tinta 195) pero con PSF general y semillas NUEVAS (70000+).

Condiciones (las longitudes de movimiento y el radio de disco se dan en px de la imagen FINAL; el sigma gaussiano, como
en banco_duro, en px de la página a escala completa):
  dN        gaussiano sigma N/10 (d20 d25 d30 d35 d40)
  mL_A      movimiento rectilíneo de L px (imagen final) con ángulo A grados (m15_30)
  fR        disco (desenfoque de foco) de radio R/10 px de la imagen final (f30 = 3.0 px)
  zA_B      por zonas: sigma gaussiano varía linealmente de A/10 (arriba) a B/10 (abajo) (z10_35)
Particiones: AJUSTE = gt_029..gt_035 (7), PRUEBA = gt_036..gt_043 (8).
Salida: ``<dir>/<cond>/<id>.png``, ``<dir>/banco.json`` y ``<dir>/psf/<cond>.npy`` (PSF verdadera en px finales, 41x41;
para ``z`` la de la fila media) y la regla de sigma por fila para ``z``.

Uso: python -I benchmark\restauracion\desenfoque\generar.py --salida <dir> --particion ajuste|prueba [--conds ...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[3])
CORPUS = Path(os.environ.get("LEGERE_CORPUS_GT", RAIZ / "benchmark" / "fase0" / "corpus"))
PARTICIONES = {"ajuste": [f"gt_{n:03d}" for n in range(29, 36)], "prueba": [f"gt_{n:03d}" for n in range(36, 44)]}
SEMILLA = 70000
ESCALA = 0.6
P, T = 235.0, 195.0
CONDICIONES = ["d20", "d25", "d30", "d35", "d40", "m5_0", "m10_45", "m15_0", "m15_90", "m25_30", "f20", "f30",
               "z10_35", "z35_10",
               "q30", "w30", "q00", "w00"]
# combinadas (orden deconvolución/recetas): q = poca luz (ganancia 0.25), w = sombra (gradiente 55 %); 30 = sigma 3.0, 00 = nítida


def nucleo_movimiento(largo, ang, tam=None):
    """Kernel de línea de ``largo`` px a ángulo ``ang`` (grados, 0 = horizontal), suavizado, suma 1."""
    tam = tam or int(2 * (largo // 2 + 3) + 1)
    s = 8
    k = np.zeros((tam * s, tam * s), np.float32)
    c = tam * s // 2
    dx, dy = np.cos(np.radians(ang)) * largo / 2 * s, -np.sin(np.radians(ang)) * largo / 2 * s
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1.0, s)
    k = cv2.resize(k, (tam, tam), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def nucleo_disco(radio, tam=None):
    tam = tam or int(2 * (int(radio) + 3) + 1)
    s = 8
    y, x = np.mgrid[0:tam * s, 0:tam * s].astype(np.float32)
    c = tam * s / 2
    k = (((x - c) ** 2 + (y - c) ** 2) <= (radio * s) ** 2).astype(np.float32)
    k = cv2.resize(k, (tam, tam), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def sigma_filas(cond, alto):
    m = re.fullmatch(r"z(\d+)_(\d+)", cond)
    a, b = int(m[1]) / 10, int(m[2]) / 10
    return np.linspace(a, b, alto).astype(np.float32)


def desenfocar(pg, cond):
    """Aplica la PSF de la condición a la página 0..1 a escala completa."""
    if re.fullmatch(r"d\d+", cond):
        return cv2.GaussianBlur(pg, (0, 0), int(cond[1:]) / 10)
    m = re.fullmatch(r"m(\d+)_(\d+)", cond)
    if m:
        return cv2.filter2D(pg, -1, nucleo_movimiento(int(m[1]) / ESCALA, int(m[2])), borderType=cv2.BORDER_REPLICATE)
    m = re.fullmatch(r"f(\d+)", cond)
    if m:
        return cv2.filter2D(pg, -1, nucleo_disco(int(m[1]) / 10 / ESCALA), borderType=cv2.BORDER_REPLICATE)
    if cond[0] == "z":
        sig = sigma_filas(cond, pg.shape[0])
        niveles = np.linspace(sig.min(), sig.max(), 9)
        pila = [cv2.GaussianBlur(pg, (0, 0), float(s)) for s in niveles]
        out = np.empty_like(pg)
        pos = np.clip(np.searchsorted(niveles, sig) - 1, 0, 7)
        w = np.clip((sig - niveles[pos]) / (niveles[pos + 1] - niveles[pos] + 1e-9), 0, 1)
        for y in range(pg.shape[0]):
            out[y] = (1 - w[y]) * pila[pos[y]][y] + w[y] * pila[pos[y] + 1][y]
        return out
    raise ValueError(cond)


def psf_verdadera(cond, fila_rel=0.5, tam=41):
    """PSF efectiva en px finales (desenfoque + reducción INTER_AREA), midiendo la respuesta a un impulso."""
    if cond[0] in "qw" and cond[1:].isdigit():
        cond = "d" + cond[1:] if cond[1:] != "00" else "d01"
    n = 400
    imp = np.zeros((n, n), np.float32)
    imp[n // 2, n // 2] = 1.0
    if cond[0] == "z":
        sig = sigma_filas(cond, 1000)[int(fila_rel * 999)]
        r = cv2.GaussianBlur(imp, (0, 0), float(sig))
    else:
        r = desenfocar(imp, cond)
    r = cv2.resize(r, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    c = np.array(np.unravel_index(np.argmax(r), r.shape))
    # centroide para no sesgar el desplazamiento
    ys, xs = np.mgrid[0:r.shape[0], 0:r.shape[1]]
    cy, cx = (r * ys).sum() / r.sum(), (r * xs).sum() / r.sum()
    M = np.float32([[1, 0, tam // 2 - cx], [0, 1, tam // 2 - cy]])
    k = cv2.warpAffine(r, M, (tam, tam), flags=cv2.INTER_LINEAR)
    return (k / k.sum()).astype(np.float32)


def degradar(pagina01, cond, rng, sig=2.0, q=85):
    extra = cond[0] if cond[0] in "qw" and cond[1:].isdigit() else ""
    pg = desenfocar(pagina01, "d" + cond[1:] if extra else cond) if cond[1:] != "00" else pagina01
    I = T + (P - T) * pg
    if extra == "q":
        I = I * 0.25
    elif extra == "w":
        yy, xx = np.mgrid[0:I.shape[0], 0:I.shape[1]].astype(np.float32)
        I = I * (1.0 - 0.55 * np.clip((xx / I.shape[1] * 0.8 + yy / I.shape[0] * 0.6), 0, 1))
    I = cv2.resize(I * 1.0, None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    I = I + rng.normal(0, sig, I.shape).astype(np.float32)
    u8 = np.clip(I, 0, 255).round().astype(np.uint8)
    _, jpg = cv2.imencode(".jpg", u8, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(jpg, cv2.IMREAD_GRAYSCALE)


def limpia_reducida(pagina01):
    """La página limpia en la misma geometría/niveles que la degradada (techo: sin desenfoque ni ruido)."""
    I = cv2.resize((T + (P - T) * pagina01), None, fx=ESCALA, fy=ESCALA, interpolation=cv2.INTER_AREA)
    return np.clip(I, 0, 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--particion", choices=list(PARTICIONES), required=True)
    ap.add_argument("--conds", default="")
    a = ap.parse_args()
    conds = a.conds.split(",") if a.conds else CONDICIONES
    man = {i["id"]: i for i in json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))["items"]}
    banco = []
    (a.salida / "psf").mkdir(parents=True, exist_ok=True)
    (a.salida / "limpia").mkdir(parents=True, exist_ok=True)
    for c in conds:
        np.save(a.salida / "psf" / f"{c}.npy", psf_verdadera(c))
    for ip, pid in enumerate(PARTICIONES[a.particion]):
        arch = CORPUS / man[pid]["variantes"]["limpia"]["archivo"]
        gris = cv2.imdecode(np.fromfile(str(arch), np.uint8), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
        cv2.imencode(".png", limpia_reducida(gris))[1].tofile(str(a.salida / "limpia" / f"{pid}.png"))
        for cond in conds:
            rng = np.random.default_rng(SEMILLA + ip * 100 + CONDICIONES.index(cond))
            d = a.salida / cond
            d.mkdir(parents=True, exist_ok=True)
            ruta = d / f"{pid}.png"
            cv2.imencode(".png", degradar(gris, cond, rng))[1].tofile(str(ruta))
            banco.append({"id": f"{pid}__{cond}", "cond": cond, "base": pid, "img": str(ruta),
                          "limpia": str(a.salida / "limpia" / f"{pid}.png"), "gt": str(CORPUS / man[pid]["gt"])})
    (a.salida / "banco.json").write_text(json.dumps(banco), encoding="utf-8")
    print(len(banco), "imágenes")


if __name__ == "__main__":
    main()
