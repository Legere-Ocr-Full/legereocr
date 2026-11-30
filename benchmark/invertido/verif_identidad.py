"""Con LEGERE_REGLA_CONTINUA=0 y LEGERE_FONDO_OSCURO=0 la salida debe ser IDENTICA a la de la rama base.

  python -I benchmark/invertido/verif_identidad.py PAQUETE_RAMA PAQUETE_BASE LISTA.json [LISTA2.json ...] [--n 20] [--word 6]

PAQUETE_* = raiz de cada checkout (la carpeta que contiene ``legereocr/``). Cada paquete corre en un subproceso propio con su
sys.path; la rama con las dos variables en 0, la base con el entorno limpio. Compara el JSON del Documento (sin campos de tiempo)
y el ``word/document.xml`` del .docx. Imprime coincidencias; no guarda texto de documentos.
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HIJO = r'''
import json, os, sys
pkg, ruta, salida, docx = sys.argv[1:5]
sys.path.insert(0, pkg)
import legereocr
from legereocr import Legere
from legereocr.cli import _documento_json
lg = Legere(modelos_dir=os.environ["LEGERE_MODELOS"])
doc = lg.analizar(ruta)
def limpio(x):
    if isinstance(x, dict):
        return {k: limpio(v) for k, v in x.items() if not any(s in k.lower() for s in ("tiempo", "_ms", "ms_", "segundos", "duracion", "elapsed"))}
    if isinstance(x, list):
        return [limpio(v) for v in x]
    return x
open(salida, "w", encoding="utf-8").write(json.dumps(limpio(_documento_json(doc)), sort_keys=True, ensure_ascii=False, default=str))
if docx != "-":
    lg.word(ruta, docx)
print(str(legereocr.__file__))
'''


def correr(pkg, ruta, tmp, tag, env_extra, word):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LEGERE_") or k in ("LEGERE_MODELOS",)}
    env.update(env_extra)
    env["LEGERE_ARENA"] = "0"
    sal, dx = tmp / f"{tag}.json", (tmp / f"{tag}.docx") if word else None
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-c", HIJO, str(pkg), str(ruta), str(sal), str(dx) if dx else "-"],
                       env=env, capture_output=True, text=True, timeout=900)
    if r.returncode:
        return None, None, r.stderr[-200:]
    xml = zipfile.ZipFile(dx).read("word/document.xml") if dx and dx.exists() else b""
    return hashlib.sha256(sal.read_bytes()).hexdigest(), hashlib.sha256(xml).hexdigest() if xml else "", r.stdout.strip()


def main() -> int:
    a = sys.argv[1:]
    n = int(a[a.index("--n") + 1]) if "--n" in a else 20
    nw = int(a[a.index("--word") + 1]) if "--word" in a else 6
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or a[i - 1] not in ("--n", "--word"))]
    rama, base, listas = Path(pos[0]), Path(pos[1]), pos[2:]
    rutas = []
    for l in listas:
        for t in json.loads(Path(l).read_text(encoding="utf-8")):
            rutas.append(t["ruta"])
    paso = max(1, len(rutas) // n)
    rutas = rutas[::paso][:n]
    iguales_json = iguales_word = comparados_word = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for i, r in enumerate(rutas):
            w = i < nw
            h0, x0, p0 = correr(rama, r, tmp, "rama", {"LEGERE_REGLA_CONTINUA": "0", "LEGERE_FONDO_OSCURO": "0"}, w)
            h1, x1, p1 = correr(base, r, tmp, "base", {}, w)
            if h0 is None or h1 is None:
                print(i, "error", p0 if h0 is None else p1)
                continue
            iguales_json += h0 == h1
            if w:
                comparados_word += 1
                iguales_word += x0 == x1
            print(i, "json", "IGUAL" if h0 == h1 else "DISTINTO", "word", ("IGUAL" if x0 == x1 else "DISTINTO") if w else "-", flush=True)
    print(f"json iguales {iguales_json}/{len(rutas)}; word iguales {iguales_word}/{comparados_word}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
