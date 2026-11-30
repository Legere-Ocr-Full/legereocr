"""Verificación independiente de LEGERE_BEAM=texto con páginas sintéticas NUEVAS (semillas 80000+).

  python benchmark/beam/verificar_beam.py generar DIR [--por-categoria 40] [--semilla 80000]
  python benchmark/beam/verificar_beam.py correr DIR SALIDA.json --config plano|dominio|texto
  python benchmark/beam/verificar_beam.py comparar DIR A.json B.json

Todo el texto es inventado (nombres, entidades y palabras ficticios; contrato 202600000926). Las páginas se
renderizan con PIL usando fuentes distintas a las de los generadores de los bancos y se degradan (desenfoque,
ruido, JPEG, giro, contraste). Categorías: ``comun``, ``propios``, ``siglas``, ``raras``, ``guion``, ``mayus``.
``DIR`` es una carpeta de trabajo fuera del repo. Corridas pesadas: bajo ``benchmark/con_tope.py``.
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import random
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))

CATEGORIAS = ("comun", "propios", "siglas", "raras", "guion", "mayus")

COMUN = ("el contratista se obliga a ejecutar el objeto del contrato conforme a las especificaciones técnicas "
         "establecidas en los documentos del proceso de selección y a las normas vigentes sobre contratación estatal "
         "la entidad contratante podrá imponer multas por incumplimiento parcial de las obligaciones derivadas del "
         "presente acuerdo previo trámite del procedimiento sancionatorio y garantía del derecho de defensa "
         "el supervisor verificará el cumplimiento de los requisitos de seguridad social y aportes parafiscales "
         "las partes acuerdan que cualquier controversia se resolverá mediante conciliación antes de acudir a la "
         "jurisdicción contencioso administrativa y que la cesión del contrato requiere autorización previa").split()
# Nombres de persona y de entidad INVENTADOS para el banco sintético: no corresponden a personas ni entidades reales.
NOMBRES = ("Hernán Quintero Valbuena|Marisol Taborda Echeverri|Gilberto Samper Ochoa|Yolanda Arrieta Pinzón|"
           "Ferney Cuadros Lizarazo|Nubia Escandón Villamil|Ovidio Tangarife Maldonado|Edilma Corrales Bohórquez|"
           "Wilmer Ardila Sarmiento|Aydeé Montenegro Ibáñez|Rigoberto Carvajalino Mesa|Zoraida Peñuela Cifuentes|"
           "Municipio de Villaclara|Departamento de Alto Guayabal|Corporación Río Tamarindo|Fundación Aurora Sinú|"
           "Cooperativa Agrosuroeste|Consorcio Puente Guaviare|Universidad Politécnica del Atrato|Hospital San Anselmo "
           "de Quibdó").split("|")
SIGLAS = ("DIAN SECOP ESAP UNGRD ICBF SENA INVIAS CDP RUT NIT SIIF FONCADE COOPAGRO UPME CRC ANLA DANE CAR "
          "ICFES FONADE ARL EPS SMMLV IVA UVT PAA POAI CONPES").split()
RARAS = ("ferrocementación hidrosedimentológica quimiorresistente anticonstitucionalmente tetrafluoroetileno "
         "electrodesionización geomembrana bioestratigráfico polidimensional interferométrico desoxirribonucleico "
         "sobrecimiento cuatrienalmente reglamentarización inembargabilidad pluriactividad ecohidrológico "
         "microtunelación fitosanitario exoesqueleto tropicalización hexafluoruro retroexcavadora").split()
LARGAS = ("responsabilidad|contraprestación|interventoría|subcontratación|indemnización|jurisdiccional|"
          "reglamentación|administrativamente|incumplimiento|obligatoriedad|confidencialidad|liquidación").split("|")

FUENTES = ("cambria.ttc", "calibri.ttf", "consola.ttf", "cour.ttf", "georgia.ttf", "verdana.ttf", "times.ttf",
           "tahoma.ttf", "arial.ttf")


def _linea(rng: random.Random, cat: str) -> str:
    def palabras(n):
        return [rng.choice(COMUN) for _ in range(n)]
    if cat == "comun":
        return " ".join(palabras(rng.randint(7, 11))).capitalize() + "."
    if cat == "propios":
        return f"{' '.join(palabras(2))} {rng.choice(NOMBRES)} {' '.join(palabras(rng.randint(1, 3)))}"
    if cat == "siglas":
        return f"{' '.join(palabras(2))} {rng.choice(SIGLAS)} {' '.join(palabras(2))} {rng.choice(SIGLAS)} " \
               f"{' '.join(palabras(rng.randint(1, 2)))}"
    if cat == "raras":
        return f"{' '.join(palabras(2))} {rng.choice(RARAS)} {' '.join(palabras(2))} {rng.choice(RARAS)}"
    if cat == "mayus":
        return " ".join(palabras(rng.randint(3, 6))).upper()
    return " ".join(palabras(rng.randint(5, 7)))   # guion: se parte aparte


def _partir_guion(rng: random.Random) -> list[str]:
    """Dos líneas con una palabra larga partida con guion al final de la primera."""
    larga = rng.choice(LARGAS)
    k = rng.randint(3, len(larga) - 3)
    pre = " ".join(rng.choice(COMUN) for _ in range(rng.randint(4, 6)))
    post = " ".join(rng.choice(COMUN) for _ in range(rng.randint(3, 5)))
    return [f"{pre} {larga[:k]}-", f"{larga[k:]} {post}"]


def _degradar(img, rng: random.Random):
    import numpy as np
    from PIL import Image, ImageFilter
    if rng.random() < 0.7:
        f = rng.uniform(0.4, 0.75)
        w, h = img.size
        img = img.resize((int(w * f), int(h * f)), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.8)))
    a = np.asarray(img, dtype=np.float32)
    c = rng.uniform(0.55, 1.0)
    a = 255 - (255 - a) * c
    a += np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(10, 34), a.shape)
    img = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    img = img.rotate(rng.uniform(-1.2, 1.2), resample=Image.BILINEAR, fillcolor=(235, 235, 235))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(15, 50))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


def generar(a) -> int:
    from PIL import Image, ImageDraw, ImageFont
    destino = Path(a.dir)
    destino.mkdir(parents=True, exist_ok=True)
    fuentes = [f for f in FUENTES if (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / f).is_file()]
    gt = {}
    for ci, cat in enumerate(CATEGORIAS):
        for i in range(a.por_categoria):
            semilla = a.semilla + ci * 1000 + i
            rng = random.Random(semilla)
            lineas = []
            while len(lineas) < 22:
                lineas += _partir_guion(rng) if cat == "guion" else [_linea(rng, cat)]
            lineas = lineas[:22]
            tam = rng.choice((20, 22, 24, 26, 28))
            fuente = ImageFont.truetype(rng.choice(fuentes), tam)
            img = Image.new("RGB", (1240, 60 + 22 * int(tam * 1.7) + 60), (255, 255, 255))
            d = ImageDraw.Draw(img)
            for k, l in enumerate(lineas):
                d.text((70, 60 + k * int(tam * 1.7)), l, fill=(20, 20, 20), font=fuente)
            img = _degradar(img, rng)
            nombre = f"{cat}_{semilla}.png"
            img.save(destino / nombre)
            gt[nombre] = {"cat": cat, "gt": "\n".join(lineas), "semilla": semilla, "tam": tam}
    (destino / "gt.json").write_text(json.dumps(gt, ensure_ascii=False), encoding="utf-8")
    print("paginas", len(gt))
    return 0


def correr(a) -> int:
    for k in [k for k in os.environ if k.startswith("LEGERE_") and k not in ("LEGERE_MODELOS", "LEGERE_MODELOS_DIR")]:
        del os.environ[k]
    os.environ["LEGERE_ARENA"] = "0"
    os.environ["LEGERE_NIVEL2"] = "0"
    kw = {"perfil": "equilibrado"}
    if a.config in ("dominio", "texto"):
        kw["dominio"] = "es-legal"
    if a.config == "texto":
        os.environ["LEGERE_BEAM"] = "texto"
    modelos = os.environ.get("LEGERE_MODELOS") or os.environ.get("LEGERE_MODELOS_DIR")
    if modelos:
        kw["modelos_dir"] = modelos
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    from legereocr.api import _texto_pagina
    print("paquete:", Path(legereocr.__file__).parent.parent.name, flush=True)
    gt = json.loads((Path(a.dir) / "gt.json").read_text(encoding="utf-8"))
    lg = Legere(**kw)
    res, t0 = {}, time.perf_counter()
    for i, (nombre, _) in enumerate(sorted(gt.items())):
        doc = lg.analizar(Path(a.dir) / nombre, tablas=False)
        res[nombre] = {"texto": "\n\n".join(_texto_pagina(p) for p in doc.paginas)}
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(gt)}", flush=True)
    Path(a.salida).write_text(json.dumps({"meta": {"config": a.config, "seg": time.perf_counter() - t0},
                                          "items": res}, ensure_ascii=False), encoding="utf-8")
    print("fin", round(time.perf_counter() - t0), "s", flush=True)
    return 0


def _ic(dif, n=2000, semilla=42):
    rng = random.Random(semilla)
    medias = sorted(sum(rng.choice(dif) for _ in dif) / len(dif) for _ in range(n))
    return sum(dif) / len(dif), medias[int(0.025 * n)], medias[int(0.975 * n) - 1]


def comparar(a) -> int:
    import metricas as M
    gt = json.loads((Path(a.dir) / "gt.json").read_text(encoding="utf-8"))
    A = json.loads(Path(a.a).read_text(encoding="utf-8"))["items"]
    B = json.loads(Path(a.b).read_text(encoding="utf-8"))["items"]
    claves = sorted(set(A) & set(B))
    ca = {k: M.cer(gt[k]["gt"], A[k]["texto"]) for k in claves}
    cb = {k: M.cer(gt[k]["gt"], B[k]["texto"]) for k in claves}
    for cat in ("TODAS",) + CATEGORIAS:
        ks = [k for k in claves if cat == "TODAS" or gt[k]["cat"] == cat]
        if not ks:
            continue
        m, lo, hi = _ic([cb[k] - ca[k] for k in ks])
        sig = "significativo" if lo > 0 or hi < 0 else "n.s."
        # palabras cambiadas por B respecto de A, juzgadas contra la verdad
        arregla = rompe = otras = 0
        for k in ks:
            ref = set(M.normalizar(gt[k]["gt"]).split())
            pa, pb = M.normalizar(A[k]["texto"]).split(), M.normalizar(B[k]["texto"]).split()
            for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, pa, pb, autojunk=False).get_opcodes():
                if op == "equal":
                    continue
                antes, despues = pa[i1:i2], pb[j1:j2]
                ok_a = sum(w in ref for w in antes)
                ok_b = sum(w in ref for w in despues)
                if ok_b > ok_a:
                    arregla += 1
                elif ok_b < ok_a:
                    rompe += 1
                else:
                    otras += 1
        print(f"{cat:8s} n={len(ks):3d} CER A {sum(ca[k] for k in ks)/len(ks):.4f} B {sum(cb[k] for k in ks)/len(ks):.4f} "
              f"dif B-A {m:+.4f} IC95 [{lo:+.4f}, {hi:+.4f}] {sig} | cambios de palabra: arregla {arregla} rompe {rompe} "
              f"neutro {otras}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("generar")
    g.add_argument("dir")
    g.add_argument("--por-categoria", type=int, default=40)
    g.add_argument("--semilla", type=int, default=80000)
    c = sp.add_parser("correr")
    c.add_argument("dir")
    c.add_argument("salida")
    c.add_argument("--config", choices=["plano", "dominio", "texto"], required=True)
    d = sp.add_parser("comparar")
    d.add_argument("dir")
    d.add_argument("a")
    d.add_argument("b")
    a = ap.parse_args()
    return {"generar": generar, "correr": correr, "comparar": comparar}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
