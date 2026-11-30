"""A/B de separadores: una pasada por imagen; Markdown y Word con LEGERE_SEPARADORES=0 (antes) y por defecto (despues).

Uso: ``python -I wordmenores_separadores.py {tickets|formularios|gt}``. Variables sin valor por defecto: ``LEGERE_SEP_TRABAJO``
(``tickets/`` y ``f3_scan.json`` para tickets, ``xfund/`` para XFUND), ``LEGERE_FUNSD`` (carpeta ``images`` de FUNSD).
El GT sale de ``benchmark/fase0/corpus/imagenes``. Escribe ``ab/<banco>/res.json`` y los ``.off/.on`` de md y docx con diferencia."""
import json, os, re, sys, time, zipfile, io
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
import legereocr
from legereocr import Legere, api
from legereocr.salidas.markdown import markdown
from legereocr.salidas.word import documento_a_word
W = Path(os.environ["LEGERE_SEP_TRABAJO"]); AB = W / "ab"
nombre = sys.argv[1]
if nombre == "tickets":
    d = json.load(open(W / "f3_scan.json"))
    con = [k for k, v in d.items() if v["separadores"]]
    sin = [k for k, v in d.items() if not v["separadores"]][:6]
    imgs = [(k, W / "tickets" / d[k]["archivo"]) for k in con + sin]
elif nombre == "formularios":
    imgs = [("funsd_" + p.stem, p) for p in sorted(Path(os.environ["LEGERE_FUNSD"]).glob("*.png"))]
    imgs += [("xfund_" + p.parent.name + "_" + p.stem, p) for p in sorted((W / "xfund").rglob("*.jpg"))]
elif nombre == "gt":
    imgs = [("gt_" + p.stem, p) for p in sorted((RAIZ / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))]
out = AB / nombre; out.mkdir(parents=True, exist_ok=True)
res_f = out / "res.json"
res = json.load(open(res_f)) if res_f.exists() else {}
lg = Legere()

def dx(b):
    x = zipfile.ZipFile(io.BytesIO(b)).read("word/document.xml").decode("utf8")
    return re.sub(r' w:rsid\w*="[^"]*"', "", x)

def render(doc, imagenes, tmp):
    t0 = time.perf_counter(); md = markdown(doc); t1 = time.perf_counter()
    documento_a_word(doc, tmp, imagenes or None, modelos_dir=lg._modelos_dir, perfil=lg._perfil)
    t2 = time.perf_counter()
    return md, tmp.read_bytes(), t1 - t0, t2 - t1

for k, ruta in imgs:
    if k in res: continue
    try:
        t0 = time.perf_counter()
        doc, imagenes = lg._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            api._anotar_documento(doc, ruta, None, reescribe=True)
            t_pase = time.perf_counter() - t0
            tmp = out / "_t.docx"
            seps = [ln.texto for p in doc.paginas for ln in p.lineas]
            os.environ["LEGERE_SEPARADORES"] = "0"
            md0, w0, tm0, tw0 = render(doc, imagenes, tmp)
            os.environ.pop("LEGERE_SEPARADORES")
            md1, w1, tm1, tw1 = render(doc, imagenes, tmp)
            os.environ["LEGERE_SEPARADORES"] = "0"
            _, _, tm0b, tw0b = render(doc, imagenes, tmp)
            os.environ.pop("LEGERE_SEPARADORES")
            _, _, tm1b, tw1b = render(doc, imagenes, tmp)
        r = {"pase": t_pase, "t_off": tm0 + tw0 + tm0b + tw0b, "t_on": tm1 + tw1 + tm1b + tw1b,
             "md_dif": md0 != md1, "word_dif": dx(w0) != dx(w1)}
        if r["md_dif"] or r["word_dif"]:
            (out / f"{k}.off.md").write_text(md0, "utf-8"); (out / f"{k}.on.md").write_text(md1, "utf-8")
            (out / f"{k}.off.docx").write_bytes(w0); (out / f"{k}.on.docx").write_bytes(w1)
        res[k] = r
    except Exception as e:
        res[k] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    res_f.write_text(json.dumps(res, indent=0), "utf-8")
    print(k, {a: b for a, b in res[k].items() if a in ("md_dif", "word_dif", "error")}, flush=True)
print("hecho", len(res))
