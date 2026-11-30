r"""Velocidad del preprocesado (diagnosticar + corregir), sin OCR. Sin modelos salvo el juez de color (no se llama si no hay compuerta).
Uso: pre_velocidad.py RAIZ FUENTE N SALTO MODO [salida.json]
  FUENTE: gt (banco fase0) | real (LEGERE_CORPUS_REAL, 2 primeras paginas de cada archivo; solo lectura)
  MODO:   tiempo (reloj por etapa, 3 repeticiones, mejor) | perfil (cProfile, top por tottime) | hash (solo hashes de salida)
La salida JSON lleva un hash por imagen (de la imagen corregida + banderas) para comparar bit a bit entre ramas."""
import cProfile, gc, hashlib, io, json, os, pstats, sys, time
from pathlib import Path
RAIZ, FUENTE, N, SALTO, MODO = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
SAL = sys.argv[6] if len(sys.argv) > 6 else None
for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_CORPUS_REAL")]: del os.environ[k]
os.environ["LEGERE_ARENA"] = "0"
sys.path.insert(0, RAIZ)
import numpy as np
from legereocr import pre
from legereocr.pre import jpeg
import legereocr
assert Path(legereocr.__file__).resolve().is_relative_to(Path(RAIZ).resolve()), legereocr.__file__
MODELOS = os.environ.get("LEGERE_MODELOS")

def imagenes():
    if FUENTE == "gt":
        corpus = Path(os.environ.get("LEGERE_BANCO_GT", str(Path(__file__).resolve().parent / "fase0" / "corpus")))
        man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
        rutas = [str(corpus / v["archivo"]) for it in man["items"] for n in ("limpia", "leve", "media", "fuerte") if (v := it["variantes"].get(n))][::SALTO][:N]
        import cv2
        for i, r in enumerate(rutas):
            yield f"gt{i:03d}", cv2.imdecode(np.fromfile(r, np.uint8), cv2.IMREAD_COLOR), False
    else:
        from legereocr.ingesta import iterar_paginas
        raiz = Path(os.environ["LEGERE_CORPUS_REAL"]); n = 0; k = 0
        for f in sorted(p for p in raiz.rglob("*") if p.is_file() and p.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png")):
            k += 1
            if (k - 1) % SALTO: continue
            try:
                for pc in iterar_paginas(f, paginas=slice(0, 2)):
                    if n >= N: return
                    yield f"real{n:03d}", pc.cargar_imagen(), bool(getattr(pc, "exif_camara", False)); n += 1
            except Exception: continue

def una(img, exif):
    img, info = jpeg.aplicar(img)
    diag = pre.diagnosticar(img, exif_camara=exif, cjk=False, modelos_dir=MODELOS)
    if info: diag["jpeg"] = info
    out, tr = pre.corregir(img, diag, nivel=1, modelos_dir=MODELOS)
    return img, diag, out, tr

def huella(out, diag):
    h = hashlib.sha256(np.ascontiguousarray(out).tobytes()); h.update(str(out.shape).encode())
    return h.hexdigest()[:16]

lote = list(imagenes()); print("imagenes", len(lote), "Mpx medio", round(np.mean([i.shape[0] * i.shape[1] for _, i, _ in lote]) / 1e6, 2), file=sys.stderr)
res = {}
una(lote[0][1].copy(), lote[0][2])
if MODO == "etapas":
    import importlib, inspect, pkgutil
    ACUM = {}
    def envolver(mod, n):
        f = getattr(mod, n); k = f"{mod.__name__.split('.')[-1]}.{n}"
        def g(*a, **kw):
            t = time.perf_counter()
            try: return f(*a, **kw)
            finally:
                e = ACUM.setdefault(k, [0.0, 0]); e[0] += time.perf_counter() - t; e[1] += 1
        setattr(mod, n, g)
    for mi in pkgutil.iter_modules(pre.__path__):
        try: mod = importlib.import_module("legereocr.pre." + mi.name)
        except Exception: continue
        for n, f in list(vars(mod).items()):
            if inspect.isfunction(f) and f.__module__ == mod.__name__: envolver(mod, n)
    ACUM.clear(); t0 = time.perf_counter()
    for nombre, img, ex in lote: una(img, ex)
    tot = time.perf_counter() - t0; print("total ms/pag", round(1000 * tot / len(lote), 1))
    for k, (t, c) in sorted(ACUM.items(), key=lambda x: -x[1][0])[:int(os.environ.get("PREVEL_TOP", "30"))]:
        print(f"{k:42s} {1000 * t / len(lote):7.2f} ms/pag  {c / len(lote):5.2f} llam/pag")
elif MODO == "perfil":
    pr = cProfile.Profile(); pr.enable()
    for nombre, img, ex in lote: una(img, ex)
    pr.disable(); s = io.StringIO(); st = pstats.Stats(pr, stream=s).sort_stats(os.environ.get("PREVEL_ORD","tottime")); st.print_stats(int(os.environ.get("PREVEL_TOP","28"))); [st.print_callers(x) for x in filter(None, os.environ.get("PREVEL_CALL","").split(","))]; print(s.getvalue()[:int(os.environ.get("O9C_MAX","6500"))])
else:
    reps = 3 if MODO == "tiempo" else 1
    tiempos = []
    for nombre, img, ex in lote:
        mejor = 1e9
        for _ in range(reps):
            gc.collect(); t = time.perf_counter(); r = una(img, ex); mejor = min(mejor, time.perf_counter() - t)
        res[nombre] = huella(r[2], r[1]); tiempos.append(mejor)
    print(json.dumps(dict(n=len(lote), ms_pag=round(1000 * float(np.mean(tiempos)), 1), mediana=round(1000 * float(np.median(tiempos)), 1), total_s=round(float(np.sum(tiempos)), 2))))
    if SAL: Path(SAL).write_text(json.dumps(dict(tiempos=tiempos, hashes=res)), encoding="utf-8")
