"""Catálogo de variantes oficiales de detector y reconocedor (menú liviano <-> potente).

Legere no entrena: usa los modelos oficiales de Baidu/PaddlePaddle (Apache-2.0, ONNX,
HTTPS, SHA-256 fijado en código) y deja elegir. ``det_modelo`` y ``rec_modelo`` aceptan
cualquier clave de aquí, por API (``Legere(det_modelo=..., rec_modelo=...)``) o por entorno
(``LEGERE_DET_MODELO`` / ``LEGERE_REC_MODELO``). Los DEFAULTS de los perfiles no cambian
salvo que una variante mejore con significancia y compense tiempo/RAM: las cifras de cada
variante (CER por estrato, s/pág, RAM, MB) están en ``benchmark/catalogo/RESULTADOS-CATALOGO.md``
y las produce ``benchmark/catalogo/probar_modelo.py <clave>``. Para adoptar una versión
futura (p. ej. PP-OCRv7): añadir su entrada en ``descarga.REGISTRO`` (commit y SHA-256
fijados), sus umbrales en ``deteccion.PARAMETROS_DET`` (del ``inference.yml`` oficial) y las
claves aquí; luego correr ``probar_modelo.py`` y comparar con el default.

Uso:  .venv\\Scripts\\python.exe -m legereocr.motores.catalogo
"""

from __future__ import annotations

from dataclasses import dataclass

from .descarga import REGISTRO


@dataclass(frozen=True)
class Variante:
    clave: str
    rol: str          # "deteccion" | "reconocimiento"
    familia: str
    tamano: str       # tiny | small | mobile | medium | server
    nota: str


CATALOGO: tuple[Variante, ...] = (
    Variante("det_mobile", "deteccion", "PP-OCRv5", "mobile", "default de minimo/equilibrado"),
    Variante("det_server", "deteccion", "PP-OCRv5", "server", "default de maximo"),
    Variante("det_v6_tiny", "deteccion", "PP-OCRv6", "tiny", "umbral de caja 0.4 (yml oficial)"),
    Variante("det_v6_small", "deteccion", "PP-OCRv6", "small", ""),
    Variante("det_v6_medium", "deteccion", "PP-OCRv6", "medium", ""),
    Variante("rec_latin", "reconocimiento", "PP-OCRv5", "mobile",
             "default: latino con tildes y ñ (charset propio de 502 símbolos)"),
    Variante("rec_v6_tiny", "reconocimiento", "PP-OCRv6", "tiny",
             "multilingüe 6 904 símbolos, restringido a latín"),
    Variante("rec_v6_small", "reconocimiento", "PP-OCRv6", "small",
             "multilingüe 18 708 símbolos, restringido a latín"),
    Variante("rec_v6_medium", "reconocimiento", "PP-OCRv6", "medium",
             "multilingüe 18 708 símbolos, restringido a latín"),
    Variante("rec_v6_medium_cjk", "reconocimiento", "PP-OCRv6", "medium",
             "multilingüe 18 708 símbolos, charset COMPLETO (chino/japonés); el de Paddle 3.x"),
    Variante("rec_v5_server", "reconocimiento", "PP-OCRv5", "server",
             "chino/japonés/inglés 18 383 símbolos, restringido a latín"),
)

POR_CLAVE = {v.clave: v for v in CATALOGO}


def claves(rol: str | None = None) -> list[str]:
    """Claves del catálogo, opcionalmente de un solo rol."""
    return [v.clave for v in CATALOGO if rol is None or v.rol == rol]


def _main() -> int:
    print(f"{'clave':16} {'rol':15} {'familia':9} {'tamaño':7} {'MB':>6}  nota")
    for v in CATALOGO:
        mb = REGISTRO[v.clave].bytes_esperados / (1 << 20)
        print(f"{v.clave:16} {v.rol:15} {v.familia:9} {v.tamano:7} {mb:6.1f}  {v.nota}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
