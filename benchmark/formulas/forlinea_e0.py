r"""E0: descompone la ED de texto de las paginas con formula (las que Paddle termino) en
(a) bloques de la verdad con formula en linea (``$...$``) y (b) el resto. Lee los resultados del evaluador.

    python -I -X utf8 benchmark/formulas/forlinea_e0.py A B [--res CARPETA_RESULTADOS]
Variables: LEGERE_OMNIDOC, LEGERE_FORM_TMP (con resultados/ y pred/f1_paddle/). A, B: nombres en resultados/
(p. ej. T2 y f1_paddle). Cada ED de bloque se reparte entre el numero de pares de la pagina (promedio por pagina)."""
import glob, json, os, re, sys
from pathlib import Path

TMP = Path(os.environ["LEGERE_FORM_TMP"]); BASE = Path(os.environ["LEGERE_OMNIDOC"])
INL = re.compile(r"\$[^$]+\$")


def cargar(nom):
    d = json.load(open(next((TMP / "resultados" / nom).glob("*text_block_result.json")), encoding="utf8"))
    pp = json.load(open(next((TMP / "resultados" / nom).glob("*text_block_per_page_edit.json")), encoding="utf8"))
    return d, pp


def partes(d, pagina):
    L = [r for r in d if r["img_id"] == pagina]
    n = max(len(L), 1)
    a = sum(float(r["edit"]) for r in L if INL.search(r["gt"] or "")) / n
    b = sum(float(r["edit"]) for r in L if not INL.search(r["gt"] or "")) / n
    return a, b, sum(1 for r in L if INL.search(r["gt"] or "")), len(L)


def paginas_formula():
    gt = json.load(open(BASE / "gt_f1.json", encoding="utf8"))
    return {os.path.basename(p["page_info"]["image_path"]) for p in gt
            if any(e["category_type"] == "equation_isolated" for e in p["layout_dets"])}


def main():
    A, B = sys.argv[1], sys.argv[2]
    hechas = {Path(f).stem for f in glob.glob(str(TMP / "pred" / "f1_paddle" / "*.md"))}
    da, pa = cargar(A); db, pb = cargar(B)
    ks = sorted(k for k in pa if k in pb and k in paginas_formula() and Path(k).stem in hechas)
    print(f"{len(ks)} paginas. columnas: ED total, (a) en linea, (b) resto  [bloques con $, bloques]")
    tot = [0] * 6
    for k in ks:
        xa, xb = partes(da, k), partes(db, k)
        print(f"{k[:30]:30s} {A}: {pa[k]:.3f} a={xa[0]:.3f} b={xa[1]:.3f} [{xa[2]}/{xa[3]}] | {B}: {pb[k]:.3f} a={xb[0]:.3f} b={xb[1]:.3f}")
        for i, v in enumerate((pa[k], xa[0], xa[1], pb[k], xb[0], xb[1])):
            tot[i] += v
    n = len(ks)
    print(f"MEDIA {A}: tot={tot[0]/n:.4f} a={tot[1]/n:.4f} b={tot[2]/n:.4f} | {B}: tot={tot[3]/n:.4f} a={tot[4]/n:.4f} b={tot[5]/n:.4f}")


main()
