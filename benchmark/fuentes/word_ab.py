"""A/B del Word con la fuente identificada: hoy (LEGERE_FUENTES=0), con el paquete completo y con el nucleo.

Uso: ``python -I -X utf8 word_ab.py {banco|gt|tickets|wr210|omni14}``. Una pasada de OCR por imagen y tres escrituras del Word.
Variables SIN valor por defecto con ruta interna: ``LEGERE_FUE2_TRABAJO`` (salida), ``LEGERE_FUE2_BANCO`` (carpeta con el
``manifiesto.json`` de ``banco.py``), ``LEGERE_FUE2_TICKETS`` (carpeta con wr_*.jpeg y cord_*.png), ``LEGERE_FUE2_COMPLETO`` y
``LEGERE_FUE2_NUCLEO`` (carpetas del paquete: ``descarga.descargar_fuentes``). El GT sale de ``benchmark/fase0/corpus/imagenes``.
Escribe ``<trabajo>/<banco>/res.json`` y ``<id>.{hoy,completo,nucleo}.docx``."""
import json, os, random, sys, time
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
import legereocr
from legereocr import Legere
from legereocr.salidas import word as W

nombre = sys.argv[1]
T = Path(os.environ["LEGERE_FUE2_TRABAJO"]) / nombre
T.mkdir(parents=True, exist_ok=True)
if nombre in ("banco", "omni14"):
    m = json.load(open(Path(os.environ["LEGERE_FUE2_BANCO"]) / "manifiesto.json", encoding="utf-8"))
    imgs = [(x["id"], Path(x["imagen"])) for x in m]
    if nombre == "omni14":
        imgs = [t for t in imgs if t[0] == "omni_14"]
elif nombre == "gt":
    imgs = [("gt_" + p.stem, p) for p in sorted((Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ) / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))]
else:
    d = Path(os.environ["LEGERE_FUE2_TICKETS"])
    wr = sorted(d.glob("wr_*")); co = sorted(d.glob("cord_*"))
    r = random.Random(7)
    sel = r.sample(wr, 15) + r.sample(co, 15)
    if nombre == "wr210":
        sel = [p for p in wr if p.stem == "wr_210"]
        os.environ["LEGERE_SEPARADORES"] = "0"
    imgs = [(p.stem, p) for p in sel]
BRAZOS = {"hoy": ("0", None), "completo": ("1", os.environ["LEGERE_FUE2_COMPLETO"]), "nucleo": ("1", os.environ["LEGERE_FUE2_NUCLEO"])}
res_f = T / "res.json"
res = json.load(open(res_f)) if res_f.exists() else {}
lg = Legere()
for k, ruta in imgs:
    if k in res:
        continue
    try:
        doc, imagenes = lg._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            from legereocr import api
            api._anotar_documento(doc, ruta, None, reescribe=True)
            r = {"paginas": len(doc.paginas),
                 "lineas": [[[ln.texto, round((ln.caja[2] - ln.caja[0]) / pg.ancho, 5)] for ln in pg.lineas if len(ln.texto.strip()) >= 8]
                            for pg in doc.paginas]}
            for brazo, (flag, carpeta) in BRAZOS.items():
                os.environ["LEGERE_FUENTES"] = flag
                if carpeta:
                    os.environ["LEGERE_FUENTES_DIR"] = carpeta
                t0 = time.perf_counter()
                destino = T / f"{k}.{brazo}.docx"
                W.documento_a_word(doc, destino, imagenes or None, modelos_dir=lg._modelos_dir, perfil=lg._perfil)
                r["t_" + brazo] = round(time.perf_counter() - t0, 2)
        res[k] = r
    except Exception as e:
        res[k] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    res_f.write_text(json.dumps(res, indent=0), "utf-8")
    print(k, res[k], flush=True)
print("hecho", len(res))
