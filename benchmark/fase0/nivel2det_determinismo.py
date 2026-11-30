"""Determinismo y equivalencia de la compuerta de trabajo del nivel 2.

  python benchmark/fase0/nivel2det_determinismo.py SALIDA.json [N_GT]

Brazos (misma página, mismo proceso, intercalados): ``nuevo`` x3 (compuerta por trabajo, por defecto), ``sinplazo`` x1
(LEGERE_NIVEL2_TIEMPO_MAX_S=0 y LINEAS_MAX=0) y ``viejo`` x2 (solo reloj de 15 s, como antes). Firma de cada página =
texto + confianza + cajas. Se espera: nuevo idéntico entre corridas y a sinplazo; viejo puede variar con la carga.
"""
import hashlib, json, os, sys
from pathlib import Path
import cv2, numpy as np
from legereocr import Legere

RAIZ = Path(os.environ.get("LEGERE_DATOS_RAIZ") or Path(__file__).resolve().parents[2])
PAL = "contrato numero 202600000926 valor total pesos plazo entrega obra suministro acta pago anticipo".split()
BRAZOS = {"nuevo": {}, "sinplazo": {"LEGERE_NIVEL2_TIEMPO_MAX_S": "0", "LEGERE_NIVEL2_LINEAS_MAX": "0"},
          "viejo": {"LEGERE_NIVEL2_TIEMPO_MAX_S": "15", "LEGERE_NIVEL2_LINEAS_MAX": "0"}}
CORRIDAS = [("nuevo", 0), ("viejo", 0), ("nuevo", 1), ("sinplazo", 0), ("viejo", 1), ("nuevo", 2)]


def degradada(k):
    rng = np.random.default_rng(40000 + k)
    img = np.full((1650, 1275), 245, np.uint8)
    for y in range(80, 1580, 38):
        cv2.putText(img, " ".join(rng.choice(PAL, 7)), (60, y), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 30, 2)
    img = cv2.GaussianBlur(img, (0, 0), 0.6 + 0.25 * k)
    return np.clip(img * (1 - 0.06 * k) + rng.normal(0, 6 + 5 * k, img.shape) + 12 * k, 0, 255).astype(np.uint8)


def firma(pag):
    return hashlib.sha256(repr([(l.texto, round(float(l.confianza), 6), np.round(np.asarray(l.caja, float), 3).tolist())
                                for l in pag.lineas]).encode()).hexdigest()[:12]


def main():
    salida, n_gt = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 20
    tmp = Path(os.environ.get("TEMP", ".")) / "n2det"
    tmp.mkdir(exist_ok=True)
    rutas = sorted((RAIZ / "benchmark/fase0/corpus/imagenes").glob("*__fuerte.png"))[:n_gt]
    for k in range(4, 10):
        r = tmp / f"deg_{k}.png"
        cv2.imencode(".png", degradada(k))[1].tofile(str(r))
        rutas.append(r)
    ocr = Legere()
    res = {}
    for brazo, rep in CORRIDAS:
        for var in ("LEGERE_NIVEL2_TIEMPO_MAX_S", "LEGERE_NIVEL2_LINEAS_MAX"):
            os.environ.pop(var, None)
        os.environ.update(BRAZOS[brazo])
        for r in rutas:
            p = ocr.analizar(r).paginas[0]
            d = p.diagnostico
            res.setdefault(r.name, {}).setdefault(brazo, []).append(
                {"firma": firma(p), "n2": bool(d.get("nivel2_intentado")), "gano": bool(d.get("nivel2_gano")),
                 "omit_trabajo": bool(d.get("nivel2_omitido_por_trabajo")), "omit_tiempo": bool(d.get("nivel2_omitido_por_tiempo")),
                 "lineas": len(p.lineas)})
        print(brazo, rep, flush=True)
        salida.write_text(json.dumps(res), encoding="utf-8")
    ocr.cerrar()


if __name__ == "__main__":
    main()
