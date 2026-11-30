"""Verificacion independiente de LEGERE_BASURA_FIGURA: por pagina, UN OCR y las salidas Word y Markdown con la regla apagada (=0) y
encendida (=1), en orden intercalado. Reanuda.
Uso: python basuraverif_correr.py MANIFIESTO.json SALIDA.jsonl CARPETA_DOCX      Variable: LEGERE_MODELOS.
Por pagina: lineas del OCR (texto, caja, confianza), regiones del layout, lineas que el Word aparta (``mov``), las que cubre una figura
previa (``cub``), las que el Markdown omite (``md_drop``), si los Markdown difieren, firma del Word con y sin (para la identidad) y tiempos.
Los .docx solo se conservan en las paginas donde algo se aparta."""
from __future__ import annotations
import difflib, hashlib, json, os, sys, time, zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
os.environ.setdefault("LEGERE_ARENA", "0")


def firma(ruta):
    h = hashlib.sha256()
    with zipfile.ZipFile(ruta) as z:
        for n in sorted(z.namelist()):
            if n.startswith("docProps/"):
                continue
            h.update(n.encode()); h.update(z.read(n))
    return h.hexdigest()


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
    from legereocr.salidas.markdown import markdown, _basura_de_figura
    from legereocr.salidas.figuras_doc import _regiones_layout_todas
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
            rec = {"id": m["id"], "t": {}, "tmd": {}}
            with imagenes:
                api._anotar_documento(doc, m["ruta"], None, reescribe=True)
                pg = doc.paginas[0]
                img = imagenes.get(pg.indice)
                regs = _regiones_layout_todas(img, ocr._modelos_dir, ocr._perfil) if img is not None else []
                rec.update(W=pg.ancho, H=pg.alto,
                           lineas=[{"t": ln.texto, "c": [float(v) for v in ln.caja], "conf": float(ln.confianza),
                                    "dud": bool(getattr(ln, "dudosa", False))} for ln in pg.lineas],
                           layout=[[r.clase, float(r.confianza), [float(v) for v in r.caja]] for r in regs])
                firmas = {}
                for modo in (("0", "1") if n % 2 == 0 else ("1", "0")):
                    os.environ["LEGERE_BASURA_FIGURA"] = modo
                    captura.clear()
                    dest = dd / f"{m['id']}_{modo}.docx"
                    t0 = time.perf_counter()
                    documento_a_word(doc, dest, imagenes or None, modelos_dir=ocr._modelos_dir, perfil=ocr._perfil)
                    rec["t"][modo] = round(time.perf_counter() - t0, 3)
                    firmas[modo] = firma(dest)
                    if modo == "1":
                        rec["mov"] = captura.get("mov", [])
                        rec["cub"] = captura.get("cub", [])
                rec["word_igual"] = firmas["0"] == firmas["1"]
                # Markdown como el de la CLI: con las regiones de PP-DocLayoutV3 adjuntas a la pagina
                if img is not None:
                    ocr._adjuntar_regiones(pg, img, forzar=True)
                rec["con_regiones"] = bool(getattr(pg, "regiones", None))
                mds = {}
                for modo in (("0", "1") if n % 2 == 0 else ("1", "0")):
                    os.environ["LEGERE_BASURA_FIGURA"] = modo
                    t0 = time.perf_counter()
                    mds[modo] = markdown(doc)
                    rec["tmd"][modo] = round(time.perf_counter() - t0, 4)
                rec["md_igual"] = mds["0"] == mds["1"]
                os.environ["LEGERE_BASURA_FIGURA"] = "1"
                regiones = getattr(pg, "regiones", None) or []
                malas = _basura_de_figura(pg, regiones) if regiones else set()
                rec["md_drop"] = [i for i, ln in enumerate(pg.lineas) if id(ln) in malas]
                if not rec["md_igual"]:
                    rec["md_diff"] = [d for d in difflib.unified_diff(mds["0"].splitlines(), mds["1"].splitlines(), lineterm="", n=0)
                                      if d[:1] in "+-" and d[:3] not in ("+++", "---")][:60]
                    (dd / f"{m['id']}_0.md").write_text(mds["0"], "utf8")
                    (dd / f"{m['id']}_1.md").write_text(mds["1"], "utf8")
            if rec["word_igual"] and not rec["mov"]:
                for modo in "01":
                    (dd / f"{m['id']}_{modo}.docx").unlink(missing_ok=True)
            with open(sal, "a", encoding="utf8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(m["id"], "mov", len(rec["mov"]), "md_drop", len(rec["md_drop"]), "wI", rec["word_igual"], "mI", rec["md_igual"], rec["t"], flush=True)
        except Exception as e:  # noqa: BLE001
            print("ERR", m["id"], type(e).__name__, str(e)[:150], flush=True)
        finally:
            os.environ.pop("LEGERE_BASURA_FIGURA", None)
    print("fin", flush=True)


if __name__ == "__main__":
    main()
