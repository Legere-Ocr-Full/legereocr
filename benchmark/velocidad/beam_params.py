"""H2 del beam: captura las entradas (log-probs, hotwords) de las lineas decodificadas en modo `texto` y las re-decodifica
con variantes de `beam_width` / `TOKEN_MIN_LOGP` / cache de hotwords, sin re-correr los modelos.

    LEGERE_MODELOS=<modelos> LEGERE_DATOS_RAIZ=<raiz> python benchmark/velocidad/beam_params.py SALIDA.json [N_IMG]

Por variante: segundos totales de decodificacion y lineas cuyo texto difiere de la referencia (ancho 24, token_min -5)."""
import json
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
DATOS = Path(os.environ.get("LEGERE_DATOS_RAIZ") or RAIZ)
os.environ["LEGERE_ARENA"] = "0"
os.environ["LEGERE_NIVEL2"] = "0"
os.environ["LEGERE_BEAM"] = "texto"
from legereocr import Legere  # noqa: E402
from legereocr.motores import decodificacion as dm  # noqa: E402

N = int(sys.argv[2]) if len(sys.argv) > 2 else 25
corpus = DATOS / "benchmark" / "fase0" / "corpus"
man = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
imgs = [corpus / v["archivo"] for it in man["items"] for v in it["variantes"].values()][::5][:N]
capt, dec_ref = [], [None]
orig = dm.DecodificadorBeam._decodificar_completo


def espia(self, logits, hotwords, hw, bw):
    dec_ref[0] = self
    capt.append((logits.copy(), hotwords, hw))
    return orig(self, logits, hotwords, hw, bw)


dm.DecodificadorBeam._decodificar_completo = espia
lg = Legere("equilibrado", dominio="es-legal", beam="texto", modelos_dir=os.environ["LEGERE_MODELOS"])
for i in imgs:
    lg.analizar(i, tablas=False)
dm.DecodificadorBeam._decodificar_completo = orig
dec = dec_ref[0]
print("lineas capturadas", len(capt), flush=True)


def correr(ancho, tmin):
    dm.TOKEN_MIN_LOGP = tmin
    t = time.perf_counter()
    out = [dec._decodificar_completo(l, h, w, ancho)[0] for l, h, w in capt]
    return time.perf_counter() - t, out


res = {}
correr(24, -5.0)  # calentar
seg0, ref = correr(24, -5.0)
import hashlib
res["ref_24_-5"] = {"seg": seg0, "difieren": 0, "sha": hashlib.sha256("|".join(ref).encode()).hexdigest()[:16]}
for ancho, tmin in ((24, -5.0), (16, -5.0), (12, -5.0), (8, -5.0), (4, -5.0), (24, -4.0), (24, -3.0), (12, -4.0), (8, -3.0)):
    seg, out = correr(ancho, tmin)
    res[f"{ancho}_{tmin}"] = {"seg": seg, "difieren": sum(a != b for a, b in zip(out, ref))}
    print(ancho, tmin, res[f"{ancho}_{tmin}"], flush=True)
res["lineas"] = len(capt)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8")

# Cache del HotwordScorer: alternado en el mismo proceso (3 pares) para anular el ruido de carga.
from pyctcdecode import decoder as _d  # noqa: E402
from pyctcdecode.language_model import HotwordScorer as _Base  # noqa: E402

dm._cachear_scorer_hotwords()
_cach = _d.HotwordScorer
alt = {"con": [], "sin": []}
for _ in range(3):
    for nombre, clase in (("sin", _Base), ("con", _cach)):
        _d.HotwordScorer = clase
        alt[nombre].append(correr(24, -5.0)[0])
res["alternado"] = alt
Path(sys.argv[1]).write_text(json.dumps(res, indent=1), encoding="utf-8")
print("alternado", alt)
