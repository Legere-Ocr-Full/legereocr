"""A/B del Word con y sin el apartado de texto basura sobre dibujos (LEGERE_BASURA_FIGURA=0/1), un solo OCR por pagina.
Uso: python basura_word.py MANIFIESTO.json SALIDA.jsonl CARPETA_DOCX      Reanuda. Variables: LEGERE_MODELOS.
Por pagina: indices de las lineas apartadas, tiempo de cada Word (orden intercalado) y firma del texto tecleado."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")


def main():
    man = json.loads(Path(sys.argv[1]).read_text("utf8"))
    sal = Path(sys.argv[2]); dd = Path(sys.argv[3]); dd.mkdir(parents=True, exist_ok=True)
    hechos = set()
    if sal.is_file():
        hechos = {json.loads(l)["id"] for l in sal.read_text("utf8").splitlines() if l.strip()}
    import legereocr
    from legereocr import Legere
    import legereocr.api as api
    import legereocr.salidas.word as word
    from legereocr.salidas.word import documento_a_word
    print("legereocr:", Path(legereocr.__file__).parent, flush=True)
    ocr = Legere()
    captura = {}
    orig = word._recortes_de_basura_en_figura

    def espia(pagina, imagen, cache, *a, **k):
        nueva, figs = orig(pagina, imagen, cache, *a, **k)
        quedan = {id(x) for x in nueva.lineas}
        captura["mov"] = [i for i, ln in enumerate(pagina.lineas) if id(ln) not in quedan]
        previas = a[1] if len(a) > 1 else k.get("figuras_previas", ())
        captura["cub"] = [i for i, ln in enumerate(pagina.lineas)
                          if any(f.caja[0] <= (ln.caja[0] + ln.caja[2]) / 2 <= f.caja[2]
                                 and f.caja[1] <= (ln.caja[1] + ln.caja[3]) / 2 <= f.caja[3] for f in previas)]
        return nueva, figs
    word._recortes_de_basura_en_figura = espia
    for n, m in enumerate(man):
        if m["id"] in hechos:
            continue
        try:
            doc, imagenes = ocr._doc_e_imagenes(m["ruta"], None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
            rec = {"id": m["id"], "t": {}}
            with imagenes:
                api._anotar_documento(doc, m["ruta"], None, reescribe=True)
                for modo in (("0", "1") if n % 2 == 0 else ("1", "0")):
                    os.environ["LEGERE_BASURA_FIGURA"] = modo
                    captura.clear()
                    dest = dd / f"{m['id']}_{modo}.docx"
                    t0 = time.perf_counter()
                    documento_a_word(doc, dest, imagenes or None, modelos_dir=ocr._modelos_dir, perfil=ocr._perfil)
                    rec["t"][modo] = round(time.perf_counter() - t0, 3)
                    if modo == "1":
                        rec["mov"] = captura.get("mov", [])
                        rec["cub"] = captura.get("cub", [])
            with open(sal, "a", encoding="utf8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(m["id"], len(rec["mov"]), rec["t"], flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", m["id"], type(e).__name__, str(e)[:150], flush=True)
        finally:
            os.environ.pop("LEGERE_BASURA_FIGURA", None)
    print("fin", flush=True)


if __name__ == "__main__":
    main()
