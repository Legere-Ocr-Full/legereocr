"""Mide una variante del catálogo contra el default y deja sus cifras para el menú.

Para cada clave (``det_v6_small``, ``rec_v6_tiny``, ... ver ``python -m legereocr.motores.catalogo``):

1. la descarga si falta (HTTPS, commit y SHA-256 fijados en ``motores/descarga.py``; el
   reconocedor trae además su charset, verificado por SHA-256);
2. corre el OCR sobre el corpus GT de fase 0 (172 imágenes: 43 bases x limpia/leve/media/fuerte)
   en un proceso aparte, con el MISMO perfil y las MISMAS palancas que la referencia
   (``LEGERE_NIVEL2=0``, ``LEGERE_ARENA=0``; es la configuración ``legere-default`` de
   ``benchmark/fase0/correr_legere.py``), cambiando SOLO ``det_modelo`` o ``rec_modelo``;
3. mide CER micro por estrato y global, y el delta contra el default con bootstrap pareado por
   BASE (``benchmark/fase0/sintetizar.py``: IC95 y p de dos colas);
4. s/pág (media y mediana por imagen), pico de RAM del proceso (working set) y MB del modelo;
5. los 13 casos reales (``--casos``): cuántos pasan. Solo se guarda el conteo.

La referencia (el default del perfil) se corre una vez y se reutiliza (``_res/default.jsonl``).
Salida: ``benchmark/catalogo/resultados/<clave>.json`` (solo agregados, versionable) y los
textos por imagen en ``benchmark/catalogo/_res/`` (gitignorado: derivan de documentos reales).
``--tabla`` regenera la tabla de ``RESULTADOS-CATALOGO.md`` a partir de ``resultados/``.

Uso:
  .venv\\Scripts\\python.exe -I -X utf8 benchmark\\catalogo\\probar_modelo.py det_v6_small rec_v6_tiny
  ... --perfil maximo --modelos RUTA --corpus RUTA\\benchmark\\fase0\\corpus --casos RUTA\\casos13
  ... --tabla
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
RES = AQUI / "_res"
RESULTADOS = AQUI / "resultados"
VARIANTES = ("limpia", "leve", "media", "fuerte")
ENV_BASE = {"LEGERE_NIVEL2": "0", "LEGERE_ARENA": "0"}


# ------------------------------ utilidades ------------------------------

def _pico_ram_mb() -> float:
    """Pico del working set de ESTE proceso en MB (Windows); 0.0 si no se puede medir."""
    try:
        import ctypes
        from ctypes import wintypes

        class Contadores(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

        c = Contadores()
        c.cb = ctypes.sizeof(c)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Contadores),
                                               wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return 0.0
        return round(c.PeakWorkingSetSize / (1 << 20), 1)
    except Exception:
        return 0.0


def _rol(clave: str) -> str:
    from legereocr.motores.descarga import REGISTRO

    return REGISTRO[clave].rol


def _overrides(clave: str) -> dict:
    if clave == "default":
        return {}
    return {"det_modelo" if _rol(clave) == "deteccion" else "rec_modelo": clave}


# ------------------------------ proceso hijo ------------------------------

def _worker(a) -> int:
    for k in [k for k in os.environ if k.startswith("LEGERE_")]:
        del os.environ[k]
    os.environ.update(ENV_BASE)
    sys.path.insert(0, str(RAIZ))
    import legereocr
    from legereocr import Legere
    from legereocr.post import lineas_confiables

    manifest = json.loads((a.corpus / "manifest.json").read_text(encoding="utf-8"))
    items = [(it["id"], v, it["variantes"][v]["archivo"])
             for it in manifest["items"] for v in VARIANTES if v in it["variantes"]]
    t0 = time.perf_counter()
    lg = Legere(perfil=a.perfil, modelos_dir=a.modelos, **_overrides(a.worker))
    det, rec, _ = lg._asegurar_motores()
    lg.analizar(a.corpus / items[0][2])                     # calentamiento: no se registra
    carga_s = round(time.perf_counter() - t0, 1)
    perfil = lg.perfil
    ruta = a.salida
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", encoding="utf-8") as f:
        for n, (id_, var, archivo) in enumerate(items, 1):
            t1 = time.perf_counter()
            doc = lg.analizar(a.corpus / archivo)
            ms = (time.perf_counter() - t1) * 1000
            texto = "\n".join(l.texto for l in lineas_confiables(doc.paginas[0]) if l.texto)
            f.write(json.dumps({"clave": f"{id_}__{var}", "texto": texto,
                                "tiempo_ms": round(ms, 1)}, ensure_ascii=False) + "\n")
            if n % 40 == 0:
                print(f"  {a.worker}: {n}/{len(items)}", flush=True)
    meta = {"clave": a.worker, "perfil": perfil.nombre, "det_modelo": perfil.det_modelo,
            "rec_modelo": perfil.rec_modelo, "pico_ram_mb": _pico_ram_mb(),
            "carga_calentamiento_s": carga_s, "version": legereocr.__version__,
            "casos_pasa": None, "casos_total": None}
    if a.casos and (a.casos / "casos.json").is_file():
        sys.path.insert(0, str(a.casos))
        from propiedades import cumple

        datos = json.loads((a.casos / "casos.json").read_text(encoding="utf-8"))
        pasa = 0
        for caso in datos["casos"]:
            doc = lg.analizar(a.casos / caso["archivo"], tablas=False)
            lectura = " ".join((ln.texto or "") for pg in doc.paginas for ln in (pg.lineas or []))
            pasa += bool(cumple(caso["esperado"], lectura))
        meta["casos_pasa"], meta["casos_total"] = pasa, len(datos["casos"])
        meta["pico_ram_mb"] = max(meta["pico_ram_mb"], _pico_ram_mb())
    ruta.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    lg.cerrar()
    return 0


# ------------------------------ proceso padre ------------------------------

def _asegurar_modelo(clave: str, modelos: Path) -> int:
    """Baja (si falta) el modelo y su charset; devuelve sus bytes en disco."""
    sys.path.insert(0, str(RAIZ))
    from legereocr.motores import descarga

    if clave == "default":
        return 0
    m = descarga.REGISTRO[clave]
    if m.charset_yml_url:
        descarga.descargar_reconocedor(clave, modelos)
    else:
        descarga.descargar(clave, modelos)
    return descarga.ruta_modelo(clave, modelos).stat().st_size


def _correr(clave: str, a) -> Path:
    salida = RES / f"{clave}.jsonl"
    if salida.is_file() and salida.with_suffix(".meta.json").is_file() and not a.rehacer:
        print(f"[{clave}] ya medido ({salida.name}); --rehacer para repetir")
        return salida
    cmd = [sys.executable, "-I", "-X", "utf8", str(Path(__file__).resolve()), "--worker", clave,
           "--perfil", a.perfil, "--modelos", str(a.modelos), "--corpus", str(a.corpus),
           "--salida", str(salida)]
    if a.casos:
        cmd += ["--casos", str(a.casos)]
    env = dict(os.environ, PYTHONPATH=str(RAIZ))
    print(f"[{clave}] midiendo ...", flush=True)
    subprocess.run(cmd, check=True, env=env)
    return salida


def _cargar(p: Path) -> dict[str, dict]:
    return {j["clave"]: j for j in (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
                                    if l.strip())}


def _analizar(clave: str, a, mb_modelo: float) -> dict:
    sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
    import sintetizar as S

    S.AQUI = a.corpus.parent                                   # el corpus vive junto al manifest
    corpus = S.cargar_corpus()
    ref = _cargar(RES / "default.jsonl")
    cand = _cargar(RES / f"{clave}.jsonl")
    meta = json.loads((RES / f"{clave}.meta.json").read_text(encoding="utf-8"))
    f_ref, f_c = S.filas_config(corpus, ref), S.filas_config(corpus, cand)
    out = {"clave": clave, "perfil": meta["perfil"], "mb_modelo": round(mb_modelo, 1),
           "pico_ram_mb": meta["pico_ram_mb"], "carga_calentamiento_s": meta["carga_calentamiento_s"],
           "casos_pasa": meta["casos_pasa"], "casos_total": meta["casos_total"], "estratos": {}}
    for estrato in (None, *VARIANTES):
        x = [f for f in f_c if estrato is None or f["variante"] == estrato]
        y = [f for f in f_ref if estrato is None or f["variante"] == estrato]
        cer = lambda fs: sum(f["dist_c"] for f in fs) / sum(f["len_c"] for f in fs)  # noqa: E731
        tiempos = [f["tiempo_ms"] for f in x if f["tiempo_ms"] is not None]
        bs = S.bootstrap_delta(x, y)
        out["estratos"][estrato or "global"] = {
            "n": len(x), "cer": round(cer(x), 5), "cer_default": round(cer(y), 5),
            "delta": bs["delta_cer_micro_observado"], "ic95": bs["ic95"],
            "p": bs["p_dos_colas_aprox"], "significativo": bs["significativo_al_5pct"],
            "s_pag": round(statistics.fmean(tiempos) / 1000, 3),
            "s_pag_mediana": round(statistics.median(tiempos) / 1000, 3)}
    return out


def _tabla() -> str:
    filas = []
    for p in sorted(RESULTADOS.glob("*.json")):
        filas.append(json.loads(p.read_text(encoding="utf-8")))
    orden = {"default": 0}
    filas.sort(key=lambda r: (orden.get(r["clave"], 1), r["clave"]))
    enc = ("| Variante | MB | CER limpia | CER media | CER fuerte | s/pág | Pico RAM (MB) | 13 casos |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|")
    lin = [enc]
    for r in filas:
        e = r["estratos"]

        def celda(k):
            d = e[k]
            marca = ""
            if r["clave"] != "default":
                marca = f" ({d['delta']:+.4f}{'*' if d['significativo'] else ''})"
            return f"{d['cer']:.4f}{marca}"

        casos = f"{r['casos_pasa']}/{r['casos_total']}" if r.get("casos_total") else "-"
        lin.append(f"| `{r['clave']}` | {r['mb_modelo']} | {celda('limpia')} | {celda('media')} | "
                   f"{celda('fuerte')} | {e['global']['s_pag']:.2f} | {r['pico_ram_mb']:.0f} | {casos} |")
    return "\n".join(lin)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("claves", nargs="*")
    ap.add_argument("--perfil", default="maximo")
    ap.add_argument("--modelos", type=Path, default=RAIZ / "modelos")
    ap.add_argument("--corpus", type=Path, default=RAIZ / "benchmark" / "fase0" / "corpus")
    ap.add_argument("--casos", type=Path, default=None,
                    help="carpeta del paquete de los 13 casos reales (casos.json + propiedades.py)")
    ap.add_argument("--rehacer", action="store_true")
    ap.add_argument("--tabla", action="store_true", help="imprime la tabla de resultados/ y sale")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    ap.add_argument("--salida", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return _worker(a)
    if a.tabla:
        print(_tabla())
        return 0
    if not a.claves:
        ap.error("indique al menos una clave del catálogo (python -m legereocr.motores.catalogo)")
    RES.mkdir(parents=True, exist_ok=True)
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(RAIZ))
    for clave in dict.fromkeys(["default", *a.claves]):
        mb = _asegurar_modelo(clave, a.modelos) / (1 << 20)
        if clave == "default":
            from legereocr.perfiles import resolver_perfil

            p = resolver_perfil(a.perfil)
            from legereocr.motores.descarga import ruta_modelo
            mb = sum(ruta_modelo(k, a.modelos).stat().st_size for k in (p.det_modelo, p.rec_modelo)) / (1 << 20)
        _correr(clave, a)
        resultado = _analizar(clave, a, mb)
        (RESULTADOS / f"{clave}.json").write_text(json.dumps(resultado, indent=1, ensure_ascii=False),
                                                  encoding="utf-8")
        g = resultado["estratos"]
        print(f"[{clave}] CER limpia {g['limpia']['cer']:.4f} media {g['media']['cer']:.4f} "
              f"fuerte {g['fuerte']['cer']:.4f} | global d={g['global']['delta']:+.4f} "
              f"IC95 {g['global']['ic95']} p={g['global']['p']} | {g['global']['s_pag']:.2f} s/pág | "
              f"RAM {resultado['pico_ram_mb']:.0f} MB | casos {resultado['casos_pasa']}/"
              f"{resultado['casos_total']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
