"""Descarga de los datasets externos (Hugging Face, HTTPS) a ``benchmark/externos/datos/`` (gitignorada).

Uso:
    python benchmark/externos/descargar.py omnidocbench --json            # solo anotaciones (42 MB)
    python benchmark/externos/descargar.py omnidocbench --muestra 30      # imágenes de la muestra
    python benchmark/externos/descargar.py omnidocbench --todo            # 1651 imágenes (~3.3 GB)
    python benchmark/externos/descargar.py olmocr                         # 1403 PDF + 7 jsonl (~357 MB)

Solo biblioteca estándar. Reanudable: salta lo que ya está con el tamaño correcto.
Registra en ``datos/<nombre>/PROCEDENCIA.json`` el commit del dataset y la licencia declarada.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "datos"
REPOS = {
    "omnidocbench": "opendatalab/OmniDocBench",
    "olmocr": "allenai/olmOCR-bench",
}
CARPETAS = {"omnidocbench": "omnidocbench", "olmocr": "olmocr_bench"}


def _json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)


def _listar(repo: str) -> tuple[dict, list[tuple[str, int]]]:
    info = _json(f"https://huggingface.co/api/datasets/{repo}?blobs=true")
    return info, [(s["rfilename"], s.get("size") or 0) for s in info["siblings"]]


def _bajar(repo: str, ruta: str, tam: int, destino: Path) -> str:
    destino.parent.mkdir(parents=True, exist_ok=True)
    if destino.exists() and (not tam or destino.stat().st_size == tam):
        return "ok"
    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(ruta)}"
    parcial = destino.with_suffix(destino.suffix + ".parte")
    for intento in range(3):
        try:
            with urllib.request.urlopen(url, timeout=120) as r, open(parcial, "wb") as f:
                while bloque := r.read(1 << 20):
                    f.write(bloque)
            if tam and parcial.stat().st_size != tam:
                raise OSError(f"tamaño {parcial.stat().st_size} != {tam}")
            parcial.replace(destino)
            return "descargado"
        except Exception as exc:  # noqa: BLE001 - reintento
            err = str(exc)
    return f"ERROR {ruta}: {err}"


def _lote(repo: str, archivos: list[tuple[str, int]], base: Path, prefijo_quitar: str = "") -> int:
    def uno(a):
        ruta, tam = a
        rel = ruta[len(prefijo_quitar):] if prefijo_quitar and ruta.startswith(prefijo_quitar) else ruta
        return _bajar(repo, ruta, tam, base / rel)
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(uno, archivos))
    fallos = [r for r in res if r.startswith("ERROR")]
    print(f"{len(archivos)} archivos: {res.count('descargado')} nuevos, {res.count('ok')} ya estaban, {len(fallos)} fallos")
    for f in fallos[:5]:
        print(f)
    return len(fallos)


def en_particion(imagen: str, particion: str | None) -> bool:
    """Partición determinista por página: ``prueba`` = hash SHA-1 del nombre impar, ``ajuste`` = par."""
    import hashlib
    if not particion:
        return True
    impar = hashlib.sha1(imagen.encode("utf8")).digest()[-1] & 1
    return bool(impar) == (particion == "prueba")


def muestra_omnidocbench(n: int, idioma: str | None, semilla: int = 20261017,
                         particion: str | None = None) -> list[str]:
    """Nombres de imagen de una muestra determinista estratificada por data_source (y filtrada por idioma)."""
    import random
    gt = json.loads((DATOS / CARPETAS["omnidocbench"] / "OmniDocBench.json").read_text(encoding="utf8"))
    grupos: dict[str, list[str]] = {}
    for p in gt:
        a = p["page_info"]["page_attribute"]
        if idioma and a.get("language") != idioma:
            continue
        if not en_particion(p["page_info"]["image_path"], particion):
            continue
        grupos.setdefault(a.get("data_source") or "otro", []).append(p["page_info"]["image_path"])
    rnd = random.Random(semilla)
    for v in grupos.values():
        v.sort()
        rnd.shuffle(v)
    elegidas: list[str] = []
    while len(elegidas) < n and any(grupos.values()):
        for k in sorted(grupos):
            if grupos[k] and len(elegidas) < n:
                elegidas.append(grupos[k].pop())
    return sorted(elegidas)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=sorted(REPOS))
    ap.add_argument("--json", action="store_true", help="omnidocbench: solo OmniDocBench.json y README")
    ap.add_argument("--muestra", type=int, default=0, help="omnidocbench: N imágenes (estratificada)")
    ap.add_argument("--idioma", default="english", help="omnidocbench: idioma de la muestra ('' = todos)")
    ap.add_argument("--todo", action="store_true", help="omnidocbench: todas las imágenes")
    ap.add_argument("--particion", choices=["ajuste", "prueba"], default=None,
                    help="omnidocbench: solo páginas de esa mitad (hash del nombre); lo ajustado va en 'ajuste'")
    args = ap.parse_args()

    repo = REPOS[args.dataset]
    base = DATOS / CARPETAS[args.dataset]
    base.mkdir(parents=True, exist_ok=True)
    info, archivos = _listar(repo)
    licencia = (info.get("cardData") or {}).get("license")
    (base / "PROCEDENCIA.json").write_text(json.dumps(
        {"repo": repo, "commit": info.get("sha"), "licencia_declarada": licencia,
         "modificado": info.get("lastModified")}, indent=2), encoding="utf8")
    print(f"{repo} commit {str(info.get('sha'))[:10]} licencia={licencia}")

    if args.dataset == "olmocr":
        return 1 if _lote(repo, [a for a in archivos if a[0].startswith("bench_data/") or a[0] in ("README.md", "eval.yaml")], base) else 0

    fijos = [a for a in archivos if a[0] in ("OmniDocBench.json", "README.md")]
    fallos = _lote(repo, fijos, base)
    if args.json and not (args.muestra or args.todo):
        return 1 if fallos else 0
    tam = dict(archivos)
    if args.todo:
        imgs = [a for a in archivos if a[0].startswith("images/")]
    else:
        nombres = muestra_omnidocbench(args.muestra, args.idioma or None, particion=args.particion)
        imgs = [(f"images/{n}", tam.get(f"images/{n}", 0)) for n in nombres]
        nombre_muestra = f"muestra_{args.particion}{args.muestra}.json" if args.particion else "muestra.json"
        (base / nombre_muestra).write_text(json.dumps(nombres, indent=1), encoding="utf8")
    fallos += _lote(repo, imgs, base)
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
