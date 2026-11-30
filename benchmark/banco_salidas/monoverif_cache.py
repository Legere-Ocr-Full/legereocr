"""OCR una vez por pagina; guarda el doc (pickle) y la imagen corregida en <cache>/. Uso: python monoverif_cache.py <lista.json> <cache>
<lista.json> = [[id, ruta_imagen], ...]. Reanuda. Variables: LEGERE_MODELOS."""
import json, os, pickle, sys
from pathlib import Path
RAIZ = Path(os.environ.get("LEGERE_REPO_PRINCIPAL") or Path(__file__).resolve().parents[2])
sys.path.insert(0, os.environ.get("LEGERE_PAQUETE") or str(RAIZ))
import cv2
import legereocr
from legereocr import Legere, api
print("legereocr:", Path(legereocr.__file__).parent, flush=True)
lista = json.load(open(sys.argv[1], encoding="utf8")); CA = Path(sys.argv[2]); CA.mkdir(parents=True, exist_ok=True)
lg = Legere()
for k, ruta in lista:
    if (CA / (k + ".pkl")).exists():
        continue
    try:
        doc, imagenes = lg._doc_e_imagenes(Path(ruta), None, None, con_figuras=True, imagen_nativas=True, siempre_imagen=True)
        with imagenes:
            api._anotar_documento(doc, Path(ruta), None, reescribe=True)
            ims = {}
            for p in doc.paginas:
                im = imagenes.get(p.indice)
                if im is not None:
                    cv2.imwrite(str(CA / f"{k}_{p.indice}.png"), im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                    ims[p.indice] = f"{k}_{p.indice}.png"
        pickle.dump({"doc": doc, "ims": ims, "ruta": str(ruta)}, open(CA / (k + ".pkl"), "wb"))
        print(k, flush=True)
    except Exception as e:
        print(k, "ERROR", type(e).__name__, str(e)[:100], flush=True)
