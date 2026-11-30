"""Cell-F1 sintético con y sin consenso + rasgos de cada pareja (para la compuerta del consenso).

    LEGERE_F1_DATOS=<carpeta datos de medir.py> python -I -X utf8 consenso_f1.py salida.json
Captura SLANet y líneas una vez por tabla; ``on``/``off`` re-aplican ``combinar`` sin volver a correr modelos.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas_pagina"))
sys.path.insert(0, str(RAIZ / "benchmark" / "tablas"))
MODELOS = Path(os.environ.get("LEGERE_MODELOS") or RAIZ / "modelos")


def main() -> None:
    os.environ.setdefault("LEGERE_ARENA", "0")
    import medir
    import legereocr.tablas as mod_tablas
    from legereocr import ingesta
    from legereocr.api import Legere
    from legereocr.salidas.estructura_tabla import construir_tablas
    from legereocr.tablas.aritmetica import anotar_tabla
    from consenso_rasgos import rasgos
    from consenso_replay import aplicar, parejas
    carpeta = Path(os.environ["LEGERE_F1_DATOS"])
    verdad = json.loads((carpeta / "verdad.json").read_text(encoding="utf-8"))
    cap: dict = {}

    def diferido(tablas, lineas, imagen):
        palabras = [p for li in lineas or [] for p in li.palabras if p.texto.strip()]
        cap["x"] = (copy.deepcopy(tablas), construir_tablas(imagen, palabras), palabras)
        return tablas

    mod_tablas.ExtractorTablas._aplicar_consenso = staticmethod(diferido)
    ocr = Legere(perfil="minimo", modelos_dir=MODELOS)
    out = []
    for tgt in verdad["tablas"]:
        cap.clear()
        cruda = next(iter(ingesta.iterar_paginas(carpeta / tgt["archivo"])))
        pagina, imagen = ocr._procesar_pagina(cruda, devolver_imagen=True)
        mod_tablas.extraer_tablas(pagina, imagen, modelos_dir=MODELOS)
        sl, vis, pal = cap.get("x", ([], [], []))
        gt = medir._celdas_verdad(tgt)

        def f1_de(tablas):
            for t in tablas:
                anotar_tabla(t)
            return max((medir.cell_f1(medir._celdas_predichas(t), gt)[2] for t in tablas), default=0.0)

        fila = {"archivo": tgt["archivo"], "estilo": tgt["estilo"], "fusionada": tgt["fusionada"],
                "f1_on": f1_de(aplicar(sl, vis)), "f1_off": f1_de(aplicar(sl, vis, lambda ts, tv: False)),
                "n_pares": sum(1 for _, pi in parejas(sl, vis) if pi is not None)}
        pares = [(tv, pi) for tv, pi in parejas(sl, vis) if pi is not None]
        if pares:
            fila.update(rasgos(sl[pares[0][1]], pares[0][0], pal))
            fila["rasgos_todos"] = [rasgos(sl[pi], tv, pal) for tv, pi in pares]
        out.append(fila)
        print(fila["archivo"], round(fila["f1_on"], 3), round(fila["f1_off"], 3), fila["n_pares"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out), encoding="utf8")


if __name__ == "__main__":
    main()
