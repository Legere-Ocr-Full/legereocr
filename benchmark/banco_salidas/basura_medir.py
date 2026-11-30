"""Tamano del problema: lineas inventadas sobre dibujos. Uso: python basura_medir.py MANIFIESTO.json OCR.jsonl [SALIDA.json]"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basura_lib import clasificar  # noqa: E402


def main():
    man = {m["id"]: m for m in json.loads(Path(sys.argv[1]).read_text("utf8"))}
    ocr = [json.loads(l) for l in Path(sys.argv[2]).read_text("utf8").splitlines() if l.strip()]
    n_pag = len(ocr); con_fig = 0; con_inv = 0; tot_inv = 0; lin_fig = 0; por_pag = {}
    for oc in ocr:
        m = man[oc["id"]]
        if m["figs"]:
            con_fig += 1
        cl = clasificar(m, oc)
        inv = [c for c in cl if c["inventada"]]
        lin_fig += sum(1 for c in cl if c["fig"] >= 0)
        if inv:
            con_inv += 1
        tot_inv += len(inv)
        por_pag[oc["id"]] = len(inv)
    print(f"paginas {n_pag}, con Picture {con_fig}, con >=1 inventada {con_inv} ({con_inv / max(con_fig, 1):.1%} de las con dibujo), "
          f"lineas sobre figura {lin_fig}, inventadas {tot_inv}")
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(por_pag), "utf8")


if __name__ == "__main__":
    main()
