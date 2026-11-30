"""Tabla compacta de las variantes de inv2_correr.py: punta cada PREFIJO.<variante>.jsonl con verif_puntuar.py.

  python -I benchmark/invertido/inv2_tabla.py TRABAJO.json PREFIJO VARIANTE [VARIANTE...] [--cjk]
"""
import json
import subprocess
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent


def main() -> int:
    a = sys.argv[1:]
    cjk = "--cjk" in a
    a = [x for x in a if x != "--cjk"]
    trabajo, prefijo, variantes = a[0], a[1], a[2:]
    for v in variantes:
        res = Path(f"{prefijo}.{v}.jsonl")
        if not res.exists():
            continue
        sal = Path(f"{prefijo}.{v}.puntos.json")
        cmd = [sys.executable, "-I", "-X", "utf8", str(AQUI / "verif_puntuar.py"), trabajo, str(res), str(sal)] + (["--cjk"] if cjk else [])
        subprocess.run(cmd, capture_output=True, check=True)
        r = json.loads(sal.read_text(encoding="utf-8"))["resumen"]
        print(f"{Path(prefijo).name:22s} {v:5s} n={r['paginas']:3d} cer {r['cer_antes']:.4f}->{r['cer_despues']:.4f} "
              f"dif {r['dif']:+.4f} [{r['ic95'][0]:+.4f},{r['ic95'][1]:+.4f}]{'*' if r['sig'] else ' '} "
              f"pag m/p {r['paginas_mejoran']}/{r['paginas_empeoran']} reng p/m {r['renglones_peor']}/{r['renglones_mejor']} "
              f"inv/rec {r['inventados']}/{r['recuperados']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
