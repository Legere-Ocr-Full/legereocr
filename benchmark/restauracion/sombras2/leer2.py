r"""``sombras/leer.py`` con recetas extra para atribuir el dano del ``pre`` en sombras suaves (hipotesis 2).
Recetas nuevas (se leen SIN ``pre``): ``gauss`` (aplanar_fondo), ``afilar``, ``gauss_niv_afilar``, ``corregir1`` (pre.corregir nivel 1),
``corr_sin_afilar`` (corregir 1 con ``borrosa`` apagada), ``corr_sin_fondo`` (corregir 1 con ``iluminacion_desigual`` apagada).
Uso igual que leer.py."""
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "sombras"))
import leer as L  # noqa: E402
from legereocr.pre import diagnostico, recetas  # noqa: E402


def _corr(img, **apagar):
    d = diagnostico.diagnosticar(img)
    for k in apagar:
        d[k] = False
    return recetas.corregir(img, d, 1)[0]


import os  # noqa: E402
if os.environ.get("SOMBRAS2_SIN_DESKEW") == "1":      # para medir deformacion: la salida debe conservar el tamano de la entrada
    recetas.UMBRAL_DESKEW = 1e9
L.RECETAS.update({
    "gauss": lambda img, **_: recetas.aplanar_fondo(img),
    "afilar": lambda img, **_: recetas.afilar(img, 0.8),
    "gauss_niv_afilar": lambda img, **_: recetas.afilar(L.r_gauss_niv(img), 0.8),
    "corregir1": lambda img, **_: _corr(img),
    "corr_sin_afilar": lambda img, **_: _corr(img, borrosa=False),
    "corr_sin_fondo": lambda img, **_: _corr(img, iluminacion_desigual=False),
})
if __name__ == "__main__":
    L.main()
