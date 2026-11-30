"""A/B (fase 2b) del Word con la fuente identificada: brazos configurables (ver ``BRAZOS``), cada uno con el paquete COMPLETO.
Bancos: banco, gt, tickets, omni14 y ``h0`` (20 paginas sinteticas del GT 172 cuya fuente se conoce por el manifiesto).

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
elif nombre == "h0":
    import json as _j
    base = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ) / "benchmark" / "fase0" / "corpus"
    man = _j.load(open(base / "manifest.json", encoding="utf-8"))
    VERDAD = {"arial.ttf": "Liberation Sans", "times.ttf": "Liberation Serif", "calibri.ttf": "Carlito",
              "segoeui.ttf": "Selawik", "cambria.ttc": "Caladea"}
    imgs = []
    for it in man["items"]:
        if it["fuente"] != "nativo" and it["composicion"]["tipografia"] in VERDAD:
            for var in ("limpia", "leve"):
                imgs.append((f"{it['id']}__{var}", base / it["variantes"][var]["archivo"], VERDAD[it["composicion"]["tipografia"]]))
    imgs = imgs[:20]
elif nombre == "gt":
    imgs = [("gt_" + p.stem, p) for p in sorted((Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or RAIZ) / "benchmark" / "fase0" / "corpus" / "imagenes").glob("*.png"))]
    imgs = imgs[::int(os.environ.get("LEGERE_FUE3_MUESTRA", "1"))]       # 3: una de cada tres (por tiempo)
else:
    d = Path(os.environ["LEGERE_FUE2_TICKETS"])
    wr = sorted(d.glob("wr_*")); co = sorted(d.glob("cord_*"))
    r = random.Random(7)
    sel = r.sample(wr, 15) + r.sample(co, 15)
    if nombre == "wr210":
        sel = [p for p in wr if p.stem == "wr_210"]
        os.environ["LEGERE_SEPARADORES"] = "0"
    imgs = [(p.stem, p) for p in sel]
from legereocr.salidas import fuentes_id as FI
COMPLETO = os.environ["LEGERE_FUE2_COMPLETO"]
# brazo -> (LEGERE_FUENTES, forzada?, ajustes de fuentes_id.AJUSTES)
BRAZOS = {"hoy": ("0", False, {}), "ident": ("1", False, {}), "verdad": ("1", True, {})}
for a in os.environ.get("LEGERE_FUE3_BRAZOS", "").split(";"):     # "nombre=clave:valor,clave:valor"
    if a.strip():
        n, _, kv = a.partition("=")
        BRAZOS[n.strip()] = ("0" if n.strip().startswith(("h3","u","i","h4i")) else "1", n.strip().startswith("verdad"), dict(x.split(":") for x in kv.split(",") if x))
SOLO = [b for b in os.environ.get("LEGERE_FUE3_SOLO", ",".join(BRAZOS)).split(",") if b]
BRAZOS = {b: BRAZOS[b] for b in SOLO}
if nombre != "h0":
    BRAZOS = {b: v for b, v in BRAZOS.items() if not v[1]}
res_f = T / "res.json"
res = json.load(open(res_f)) if res_f.exists() else {}
lg = Legere()
for k, ruta, *vf in imgs:
    if k in res and all("t_" + b in res[k] for b in BRAZOS):
        continue
    try:
        doc, imagenes = lg._doc_e_imagenes(ruta, None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            from legereocr import api
            api._anotar_documento(doc, ruta, None, reescribe=True)
            r = res.get(k) or {}
            r.update({"paginas": len(doc.paginas),
                 "lineas": [[[ln.texto, round((ln.caja[2] - ln.caja[0]) / pg.ancho, 5)] for ln in pg.lineas if len(ln.texto.strip()) >= 8]
                            for pg in doc.paginas]})
            os.environ["LEGERE_FUENTES_DIR"] = COMPLETO
            for brazo, (flag, forz, ajustes) in BRAZOS.items():
                os.environ["LEGERE_FUENTES"] = flag
                FI.FORZADA = vf[0] if (forz and vf) else None
                FI.AJUSTES.clear(); FI.AJUSTES.update({kk: float(vv) for kk, vv in ajustes.items()})
                FI.TRAZA = []
                t0 = time.perf_counter()
                destino = T / f"{k}.{brazo}.docx"
                W.documento_a_word(doc, destino, imagenes or None, modelos_dir=lg._modelos_dir, perfil=lg._perfil)
                r["traza_" + brazo] = FI.TRAZA
                r["t_" + brazo] = round(time.perf_counter() - t0, 2)
        res[k] = r
    except Exception as e:
        res[k] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
    res_f.write_text(json.dumps(res, indent=0), "utf-8")
    print(k, res[k], flush=True)
print("hecho", len(res))
