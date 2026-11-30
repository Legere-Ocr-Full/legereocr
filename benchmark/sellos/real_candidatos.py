r"""Candidatos a sello en páginas REALES (SOLO LECTURA del corpus): guarda las páginas escaneadas, los candidatos y hojas de
contacto para etiquetar a ojo. TODO sale a ``--salida`` (fuera del repo); en informes, solo conteos.

    python -I benchmark\sellos\real_candidatos.py cache RAIZ SALIDA [--desde 0 --hasta 6]     # páginas escaneadas -> JPEG
    python -I benchmark\sellos\real_candidatos.py candidatos SALIDA PRED.json [--repo RAIZ_REPO]  # localiza y guarda
    python -I benchmark\sellos\real_candidatos.py hojas SALIDA PRED.json                        # hojas de contacto numeradas
    python -I benchmark\sellos\real_candidatos.py contar SALIDA PRED.json ETIQUETAS.json        # sellos reales vs falsos

Las etiquetas son ``{"<pagina>|<k>": true|false}`` (k = orden del candidato en PRED), escritas a mano fuera del repo.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ_REPO = Path(__file__).resolve().parents[2]


def cache(raiz: Path, salida: Path, desde: int, hasta: int) -> None:
    sys.path.insert(0, str(RAIZ_REPO))
    import cv2
    from legereocr.ingesta.imagenes import leer_imagen
    from legereocr.ingesta.pdf import iterar_paginas_pdf
    (salida / "paginas").mkdir(parents=True, exist_ok=True)
    k = 0
    for fi, f in enumerate(sorted(p for p in raiz.rglob("*") if p.is_file())):
        suf = f.suffix.lower()
        try:
            if suf == ".pdf":
                it = ((n, p.texto_nativo is not None, p.cargar_imagen) for n, p in enumerate(iterar_paginas_pdf(f)))
            elif suf in (".jpg", ".jpeg", ".png", ".tif", ".tiff"):
                it = iter([(0, False, (lambda f=f: leer_imagen(f)))])
            else:
                continue
            for n, nativa, carga in it:
                if n >= hasta:
                    break
                if n < desde or nativa:
                    continue
                cv2.imwrite(str(salida / "paginas" / f"f{fi:03d}_p{n:02d}.jpg"), carga(), [cv2.IMWRITE_JPEG_QUALITY, 92])
                k += 1
        except Exception:                                                        # noqa: BLE001
            continue
    print("páginas escaneadas guardadas", k)


def candidatos(salida: Path, pred: Path, repo: Path) -> None:
    sys.path.insert(0, str(repo))
    import cv2
    import numpy as np
    from legereocr import sellos
    out = {}
    for ruta in sorted((salida / "paginas").glob("*.jpg")):
        img = cv2.imdecode(np.fromfile(str(ruta), np.uint8), cv2.IMREAD_COLOR)
        cs = sellos.localizar_sellos(img)
        out[ruta.stem] = [{"forma": c.forma, "caja": [int(v) for v in c.caja], "color": bool(c.color)} for c in cs]
    pred.write_text(json.dumps(out), encoding="utf-8")
    print("páginas", len(out), "con candidatos", sum(1 for v in out.values() if v), "candidatos", sum(len(v) for v in out.values()))


def hojas(salida: Path, pred: Path, por_hoja: int = 12) -> None:
    import cv2
    import numpy as np
    datos = json.loads(pred.read_text(encoding="utf-8"))
    celdas = []
    for pag, cs in datos.items():
        img = cv2.imdecode(np.fromfile(str(salida / "paginas" / f"{pag}.jpg"), np.uint8), cv2.IMREAD_COLOR)
        for k, c in enumerate(cs):
            x0, y0, x1, y1 = c["caja"]
            m = int(0.25 * max(x1 - x0, y1 - y0))
            roi = img[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m]
            if roi.size == 0:
                continue
            f = 300.0 / max(roi.shape[:2])
            roi = cv2.resize(roi, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            cel = np.full((330, 300, 3), 255, np.uint8)
            cel[:roi.shape[0], :roi.shape[1]] = roi
            cv2.putText(cel, f"{pag}|{k} {c['forma'][:4]}", (2, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            celdas.append(cel)
    (salida / "hojas").mkdir(exist_ok=True)
    for i in range(0, len(celdas), por_hoja):
        lote = celdas[i:i + por_hoja]
        while len(lote) % 4:
            lote.append(np.full((330, 300, 3), 255, np.uint8))
        filas = [np.hstack(lote[j:j + 4]) for j in range(0, len(lote), 4)]
        cv2.imwrite(str(salida / "hojas" / f"hoja{i // por_hoja:02d}.jpg"), np.vstack(filas), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("celdas", len(celdas))


def contar(pred: Path, etiquetas: Path) -> None:
    datos = json.loads(pred.read_text(encoding="utf-8"))
    et = json.loads(etiquetas.read_text(encoding="utf-8"))
    n = sum(len(v) for v in datos.values())
    vistos = [(p, k) for p, v in datos.items() for k in range(len(v))]
    ok = sum(1 for p, k in vistos if et.get(f"{p}|{k}") is True)
    print(f"candidatos {n}, sellos reales a ojo {ok}, falsos {n - ok}, precisión {ok / max(n, 1):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cache")
    c.add_argument("raiz", type=Path)
    c.add_argument("salida", type=Path)
    c.add_argument("--desde", type=int, default=0)
    c.add_argument("--hasta", type=int, default=6)
    d = sub.add_parser("candidatos")
    d.add_argument("salida", type=Path)
    d.add_argument("pred", type=Path)
    d.add_argument("--repo", type=Path, default=RAIZ_REPO)
    h = sub.add_parser("hojas")
    h.add_argument("salida", type=Path)
    h.add_argument("pred", type=Path)
    t = sub.add_parser("contar")
    t.add_argument("pred", type=Path)
    t.add_argument("etiquetas", type=Path)
    ns = ap.parse_args()
    if ns.cmd == "cache":
        cache(ns.raiz, ns.salida, ns.desde, ns.hasta)
    elif ns.cmd == "candidatos":
        candidatos(ns.salida, ns.pred, ns.repo)
    elif ns.cmd == "hojas":
        hojas(ns.salida, ns.pred)
    else:
        contar(ns.pred, ns.etiquetas)
