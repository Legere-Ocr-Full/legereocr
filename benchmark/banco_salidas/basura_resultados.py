"""Compuerta de texto basura sobre dibujos. Uso: python basura_resultados.py MANIFIESTO.json OCR.jsonl WORD.jsonl [SALIDA.json]
Variable opcional: AZAR (semilla del bootstrap, 1 por defecto)."""
import json, os, sys, random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basura_lib import clasificar  # noqa: E402


def boot(difs, n=4000, sem=1):
    rnd = random.Random(sem); k = len(difs)
    medias = sorted(sum(difs[rnd.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return sum(difs) / k, medias[int(0.025 * n)], medias[int(0.975 * n)]


def main():
    man = {m["id"]: m for m in json.loads(Path(sys.argv[1]).read_text("utf8"))}
    ocr = {r["id"]: r for r in (json.loads(l) for l in Path(sys.argv[2]).read_text("utf8").splitlines() if l.strip())}
    wd = {r["id"]: r for r in (json.loads(l) for l in Path(sys.argv[3]).read_text("utf8").splitlines() if l.strip())}
    sem = int(os.environ.get("AZAR", "1"))
    antes, despues, pag_act, lineas_verd, mov_verd, mov_verd4, verd4 = [], [], 0, 0, 0, 0, 0
    mov_tot = 0; mov_verd_lista = []; lin_fig = 0; t0, t1, t_act0, t_act1 = [], [], [], []
    for pid, w in wd.items():
        if pid not in ocr:
            continue
        m, oc = man[pid], ocr[pid]
        cl = {c["i"]: c for c in clasificar(m, oc)}
        mov = set(w["mov"])
        cub = set(w.get("cub", []))                      # bajo una figura que el Word ya hacia: no se tecleaban
        inv = [i for i, c in cl.items() if c["inventada"] and i not in cub]
        antes.append(len(inv)); despues.append(sum(1 for i in inv if i not in mov))
        lin_fig += sum(1 for c in cl.values() if c["fig"] >= 0)
        for i, c in cl.items():
            if c["cer"] <= 0.5:
                lineas_verd += 1
                if len(c["texto"].strip()) >= 4:
                    verd4 += 1
                if i in mov:
                    mov_verd += 1
                    if len(c["texto"].strip()) >= 4:
                        mov_verd4 += 1; mov_verd_lista.append([pid, i, c["texto"], c["conf"]])
        mov_tot += len(mov)
        if mov:
            pag_act += 1
            t_act0.append(w["t"]["0"]); t_act1.append(w["t"]["1"])
        else:
            t0.append(w["t"]["0"]); t1.append(w["t"]["1"])
    d = [a - b for a, b in zip(antes, despues)]
    media, lo, hi = boot(d, sem=sem)
    pf = [i for i, a in enumerate(antes) if a]
    print(f"paginas {len(wd)}, con inventadas antes {len(pf)}, despues {sum(1 for b in despues if b)}")
    print(f"inventadas TECLEADAS (sin celda sobre Picture, fuera de figuras ya hechas): antes {sum(antes)} despues {sum(despues)}; diferencia por pagina {media:.2f} IC95 [{lo:.2f}, {hi:.2f}]")
    print(f"lineas apartadas {mov_tot} en {pag_act} paginas; verdaderas apartadas {mov_verd}/{lineas_verd} = {100*mov_verd/max(lineas_verd,1):.3f}% ; con >=4 car {mov_verd4}/{verd4} = {100*mov_verd4/max(verd4,1):.3f}%")
    def razon(a, b):
        if not a:
            return None
        r = [y / x for x, y in zip(a, b) if x > 0]
        return boot(r, sem=sem)
    print("tiempo donde actua (1/0)", razon(t_act0, t_act1), "n", len(t_act0), "; donde no actua", razon(t0, t1), "n", len(t0))
    if len(sys.argv) > 4:
        Path(sys.argv[4]).write_text(json.dumps({"verdaderas_apartadas_4": mov_verd_lista}, ensure_ascii=False), "utf8")


if __name__ == "__main__":
    main()
