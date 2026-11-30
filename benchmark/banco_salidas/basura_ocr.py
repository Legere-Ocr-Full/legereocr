"""Cache del OCR y del layout de un banco de paginas (para medir texto inventado sin repetir el modelo).
Uso: python basura_ocr.py MANIFIESTO.json SALIDA.jsonl [IDS_MAX]      Reanuda. Variable: LEGERE_MODELOS.
Por pagina: lineas (texto, caja, confianza, palabras), tamano de la imagen corregida y regiones del layout (clase, confianza, caja)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")


def main():
    man = json.loads(Path(sys.argv[1]).read_text("utf8"))
    sal = Path(sys.argv[2])
    if len(sys.argv) > 3:
        man = man[:int(sys.argv[3])]
    hechos = set()
    if sal.is_file():
        hechos = {json.loads(l)["id"] for l in sal.read_text("utf8").splitlines() if l.strip()}
    import legereocr
    from legereocr import Legere
    from legereocr.salidas.figuras_doc import _regiones_layout_todas
    print("legereocr:", Path(legereocr.__file__).parent, flush=True)
    ocr = Legere()
    for m in man:
        if m["id"] in hechos:
            continue
        try:
            t0 = time.perf_counter()
            doc, imagenes = ocr._doc_e_imagenes(m["ruta"], None, None, con_figuras=True, imagen_nativas=True)
            with imagenes:
                pg = doc.paginas[0]
                img = imagenes.get(pg.indice)
                regs = _regiones_layout_todas(img, ocr._modelos_dir, ocr._perfil) if img is not None else []
                rec = {"id": m["id"], "W": pg.ancho, "H": pg.alto, "s": round(time.perf_counter() - t0, 2),
                       "lineas": [{"t": ln.texto, "c": [float(v) for v in ln.caja], "conf": float(ln.confianza),
                                   "p": [[p.texto, [float(v) for v in p.caja], float(p.confianza)] for p in (ln.palabras or [])]}
                                  for ln in pg.lineas],
                       "layout": [[r.clase, float(r.confianza), [float(v) for v in r.caja]] for r in regs]}
            with open(sal, "a", encoding="utf8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(m["id"], len(rec["lineas"]), rec["s"], flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", m["id"], type(e).__name__, str(e)[:150], flush=True)
    print("fin", flush=True)


if __name__ == "__main__":
    main()
