"""A/B del anclaje de flotantes del Word: ANTES (ultimo parrafo) contra DESPUES (primer parrafo de la pagina).

Uso: ``python -I -X utf8 anclaflotante_ab.py {banco|gt|tickets|wr210}``. Una pasada de OCR por imagen y dos escrituras de Word.
Variables sin valor por defecto con ruta interna: ``LEGERE_ANCLA_TRABAJO`` (salida), ``LEGERE_ANCLA_BANCO`` (carpeta con el
``manifiesto.json`` de ``banco.py``), ``LEGERE_ANCLA_TICKETS`` (carpeta con wr_*.jpeg y cord_*.png). El GT sale de
``benchmark/fase0/corpus/imagenes``. Escribe ``<trabajo>/<banco>/res.json`` y los docx que difieren."""
import io, json, os, random, re, sys, zipfile
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
import legereocr
from legereocr import Legere
from legereocr.salidas import word as W

nombre = sys.argv[1]
T = Path(os.environ["LEGERE_ANCLA_TRABAJO"]) / nombre
T.mkdir(parents=True, exist_ok=True)
if nombre == "banco":
    m = json.load(open(Path(os.environ["LEGERE_ANCLA_BANCO"]) / "manifiesto.json", encoding="utf-8"))
    imgs = [(x["id"], Path(x["imagen"])) for x in m]
elif nombre == "gt":
    imgs = [("gt_" + p.stem, p) for p in sorted((Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ) / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))]
else:
    d = Path(os.environ["LEGERE_ANCLA_TICKETS"])
    wr = sorted(d.glob("wr_*")); co = sorted(d.glob("cord_*"))
    r = random.Random(7)
    sel = r.sample(wr, 15) + r.sample(co, 15)
    if nombre == "wr210":
        sel = [p for p in wr if p.stem == "wr_210"]
        os.environ["LEGERE_SEPARADORES"] = "0"
    imgs = [(p.stem, p) for p in sel]
res_f = T / "res.json"
res = json.load(open(res_f)) if res_f.exists() else {}
lg = Legere()
nuevo = W._primer_parrafo_de_pagina
viejo = lambda documento, n_antes: documento.paragraphs[-1]
cuenta = []
orig_anc = W._anclar_flotante
def contar(par, f):
    cuenta[-1] += 1
    return orig_anc(par, f)
orig_cfg = W._configurar_seccion
def cfg(*a, **k):
    cuenta.append(0)
    return orig_cfg(*a, **k)
W._anclar_flotante = contar; W._configurar_seccion = cfg

def dx(b):
    x = zipfile.ZipFile(io.BytesIO(b)).read("word/document.xml").decode("utf8")
    x = re.sub(r' w:rsid\w*="[^"]*"', "", x)
    return re.sub(r"<w:r>(?:(?!</w:r>).)*?<wp:anchor.*?</wp:anchor>.*?</w:r>", "", x, flags=re.S), x

def esc(doc, imagenes, modo, tmp):
    W._primer_parrafo_de_pagina = nuevo if modo == "on" else viejo
    cuenta.clear()
    W.documento_a_word(doc, tmp, imagenes or None, modelos_dir=lg._modelos_dir, perfil=lg._perfil)
    return tmp.read_bytes(), list(cuenta)

for k, ruta in imgs:
    if k in res:
        continue
    try:
        doc, imagenes = lg._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            from legereocr import api
            api._anotar_documento(doc, ruta, None, reescribe=True)
            tmp = T / "_t.docx"
            w0, c0 = esc(doc, imagenes, "off", tmp)
            w1, c1 = esc(doc, imagenes, "on", tmp)
        sin0, full0 = dx(w0); sin1, full1 = dx(w1)
        r = {"paginas": len(doc.paginas), "flot_por_pagina": c1, "cuerpo_igual": sin0 == sin1, "xml_igual": full0 == full1}
        if not r["xml_igual"]:
            (T / f"{k}.off.docx").write_bytes(w0); (T / f"{k}.on.docx").write_bytes(w1)
        if os.environ.get("LEGERE_ANCLA_TODOS"):
            (T / f"{k}.on.docx").write_bytes(w1)      # para contar desbordes (H2) en todos los documentos
        res[k] = r
    except Exception as e:
        res[k] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    res_f.write_text(json.dumps(res, indent=0), "utf-8")
    print(k, {a: b for a, b in res[k].items() if a in ("cuerpo_igual", "xml_igual", "error")}, flush=True)
print("hecho", len(res))
