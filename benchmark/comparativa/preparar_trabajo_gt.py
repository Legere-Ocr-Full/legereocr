"""Lista de trabajo del GT fase 0 (172 imagenes) en el formato de los runners: [{clave,id,nivel,ruta,gt}].

  python -I benchmark/comparativa/preparar_trabajo_gt.py SALIDA.json [--palabras]

--palabras agrega la verdad como lista de palabras (texto aplanado con metricas.normalizar_lineas) y usa la variante como
"nivel": es el formato de benchmark/publico/puntuar_xfund.py, que puntua LIBRE DE ORDEN (aisla lectura de orden).

El corpus (gitignorado) se busca en LEGERE_REPO_PRINCIPAL/benchmark/fase0/corpus (por defecto, este repo).
"""
import json
import os
import sys
from pathlib import Path

RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
CORPUS = RAIZ / "benchmark" / "fase0" / "corpus"


def main() -> int:
    con_palabras = "--palabras" in sys.argv
    if con_palabras:
        sys.path.insert(0, str(RAIZ / "benchmark" / "fase0"))
        import metricas
    man = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    trabajo = []
    for item in man["items"]:
        for nivel in ("limpia", "leve", "media", "fuerte"):
            var = item["variantes"].get(nivel)
            if var:
                t = {"clave": f"{item['id']}__{nivel}", "id": item["id"], "nivel": nivel,
                     "ruta": str(CORPUS / var["archivo"]), "gt": item["gt"]}
                if con_palabras:
                    plano = " ".join(metricas.normalizar_lineas((CORPUS / item["gt"]).read_text(encoding="utf-8")))
                    t["palabras"] = plano.split()
                trabajo.append(t)
    Path(sys.argv[1]).write_text(json.dumps(trabajo, ensure_ascii=False), encoding="utf-8")
    print(len(trabajo), "imagenes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
