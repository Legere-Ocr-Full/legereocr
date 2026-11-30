"""Hipótesis sobre el reconocedor CJK con ruido: cajas verdaderas (o de Paddle) y variantes de recorte/tensor.

Aísla el rec: las cajas del banco son las verdaderas (con el giro de `fuerte` aplicado a las esquinas).

    LEGERE_MODELOS=<modelos> python benchmark/idiomas/cjkrec_hip.py TRABAJO SALIDA.jsonl [--conds fuerte,fuerte0]
        [--vars gt_p4,gt_p0,...] [--paddle-cajas CAJAS.json]
Variantes (`--vars`):
  gt_p{px}_{py}      cajas verdaderas ensanchadas px (horizontal) y py (vertical); rec de Legere (cubetas de ancho)
  pdx_p{px}_{py}     igual, pero con el tensor EXACTO de Paddle (lotes de 6 por ratio, ancho = 48*max_wh_ratio, sin cubeta)
  pdcaja             rec de Legere sobre las cajas de la detección de Paddle (necesita --paddle-cajas)
  pdcaja_x           rec con tensor de Paddle sobre las cajas de Paddle
"""
from __future__ import annotations
import argparse, json, math, os, sys
from pathlib import Path
import cv2, numpy as np
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from cjkruido_e0 import cer

ANGULO_FUERTE = 2.5


def cajas_gt(b, px, py):
    """Cajas verdaderas (x0,y0,x1,y1 de la página limpia) como cuadriláteros 4x2, con el giro de la condición."""
    img = cv2.imdecode(np.fromfile(b["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ANGULO_FUERTE, 1.0) if b["cond"] == "fuerte" else None
    out = []
    for (x0, y0, x1, y1) in b["cajas"]:
        q = np.array([[x0 - px, y0 - py], [x1 + px, y0 - py], [x1 + px, y1 + py], [x0 - px, y1 + py]], np.float32)
        if m is not None:
            q = np.hstack([q, np.ones((4, 1), np.float32)]) @ m.T.astype(np.float32)
        out.append(q.astype(np.float32))
    return img, out


def rec_paddle(sesion, nombre, recortes, bs=6):
    """Tensor y lotes como PaddleX (OCRReisizeNormImg): orden por ratio, ancho = 48*max_wh_ratio del lote (mínimo 320)."""
    from legereocr.motores.reconocimiento import softmax_si_hace_falta
    ratios = [r.shape[1] / r.shape[0] for r in recortes]
    orden = sorted(range(len(recortes)), key=ratios.__getitem__)
    res = [None] * len(recortes)
    for i in range(0, len(orden), bs):
        idx = orden[i:i + bs]
        mwr = max([320 / 48] + [ratios[j] for j in idx])
        W = int(48 * mwr)
        ts = []
        for j in idx:
            r = recortes[j]; h, w = r.shape[:2]
            rw = W if math.ceil(48 * (w / h)) > W else int(math.ceil(48 * (w / h)))
            im = cv2.resize(r, (rw, 48)).astype("float32").transpose(2, 0, 1) / 255
            im = (im - 0.5) / 0.5
            p = np.zeros((3, 48, W), np.float32); p[:, :, :rw] = im
            ts.append(p)
        sal = sesion.run(None, {nombre: np.stack(ts)})[0]
        for k, j in enumerate(idx):
            res[j] = sal[k]
    return res


def decodificar(rec, sal):
    from legereocr.motores.reconocimiento import decodificar_ctc
    return "".join(decodificar_ctc(softmax_si(sal), rec.tabla_ctc)[0])


def softmax_si(sal):
    from legereocr.motores.reconocimiento import softmax_si_hace_falta
    return softmax_si_hace_falta(sal)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("trabajo", type=Path); ap.add_argument("salida", type=Path)
    ap.add_argument("--conds", default="fuerte,fuerte0"); ap.add_argument("--vars", default="gt_p4_4")
    ap.add_argument("--paddle-cajas", type=Path)
    ap.add_argument("--recs", default="v5s", help="v5s (rec de idioma=) y/o v6m (PP-OCRv6 medium, charset completo del yml oficial)")
    ap.add_argument("--yml-v6m", type=Path, help="inference.yml oficial de PP-OCRv6_medium_rec (para el charset completo)")
    ap.add_argument("--reanudar", action="store_true", help="añade a SALIDA saltando los ids ya escritos")
    a = ap.parse_args()
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k != "LEGERE_MODELOS"]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    from legereocr import Legere
    from legereocr.motores.reconocimiento import recortar_caja
    pc = json.loads(a.paddle_cajas.read_text(encoding="utf-8")) if a.paddle_cajas else {}
    banco = [b for b in json.loads((a.trabajo / "banco_ruido.json").read_text(encoding="utf-8")) if b["cond"] in a.conds.split(",")]
    motores = {}
    from legereocr.motores.reconocimiento import Reconocedor
    from legereocr.motores.descarga import entradas_de_yml
    carpeta = Path(os.environ["LEGERE_MODELOS"])
    extra = {}
    if "v6m" in a.recs.split(","):
        cs = a.salida.with_suffix(".v6m_charset.txt")
        ent = entradas_de_yml(a.yml_v6m.read_text(encoding="utf-8"))
        cs.write_text(chr(10).join(ent) + chr(10), encoding="utf-8", newline=chr(10))
        extra["v6m"] = Reconocedor(carpeta / "PP-OCRv6_medium_rec.onnx", cs, None)
    hechos = set()
    if a.reanudar and a.salida.exists():
        hechos = {json.loads(l)["id"] for l in a.salida.read_text(encoding="utf-8").splitlines() if l.strip().endswith("}")}
    with a.salida.open("a" if a.reanudar else "w", encoding="utf-8") as out:
        for b in banco:
            if b["id"] in hechos:
                continue
            if b["iso"] not in motores:
                m = Legere(idioma=b["iso"]); motores[b["iso"]] = (m, m._asegurar_motores()[1])
            gt = "".join(b["lineas"])
            for nr, v0 in [(r, v) for r in a.recs.split(",") for v in a.vars.split(",")]:
                rec = motores[b["iso"]][1] if nr == "v5s" else extra[nr]
                sesion = rec._asegurar_sesion(); nombre = rec._nombre_entrada
                v = v0
                if v.startswith("gt_p") or v.startswith("pdx_p"):
                    px, py = (float(x) for x in v.split("_p", 1)[1].split("_"))
                    img, cajas = cajas_gt(b, px, py)
                elif v.startswith("pdcaja"):
                    if b["id"] not in pc:
                        continue
                    img = cv2.imdecode(np.fromfile(b["png"], dtype=np.uint8), cv2.IMREAD_COLOR)
                    cajas = [np.array(p, np.float32) for p in pc[b["id"]]["polys"]]
                if v.startswith("pdx_") or v == "pdcaja_x":
                    recs = [recortar_caja(img, c) for c in cajas]
                    sal = rec_paddle(sesion, nombre, recs)
                    txt = "".join(decodificar(rec, s) for s in sal)
                else:
                    txt = "".join(l.texto for l in rec.reconocer(img, cajas))
                out.write(json.dumps({"var": f"{nr}:{v}", "id": b["id"], "iso": b["iso"], "cond": b["cond"], "base": b["base"],
                                      "cer": round(cer(gt, txt), 5)}, ensure_ascii=False) + "\n")
            out.flush()
    for m, _ in motores.values():
        m.cerrar()
    return 0

if __name__ == "__main__":
    sys.exit(main())
