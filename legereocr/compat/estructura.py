"""Descriptor estructural de resultados OCR: claves/tipos/shapes, jamás contenido.

Es el lenguaje común de la "fidelidad de forma" del adaptador
``legereocr.compat.paddle``: ``scripts/capturar_estructura_paddle.py`` lo usa
(cargado por ruta de archivo, sin importar el paquete) para fotografiar la
estructura del resultado del PaddleOCR REAL en ``.venv-paddle``, y
``tests/test_compat_paddle.py`` compara esa fotografía
(``tests/datos/estructura_paddle_predict.json``) contra lo que produce nuestro
adaptador. Si paddle cambia de forma o nuestro espejo se desvía, el test lo ve.

Este módulo no importa nada de legereocr (numpy es opcional y perezoso): debe
poder ejecutarse también dentro del venv de paddle.
"""
from __future__ import annotations

# Tope de recursión del descriptor: los resultados de PaddleOCR 3.x anidan
# como mucho lista → resultado → dicts internos → arrays (profundidad 4).
PROFUNDIDAD_MAX = 5


def describir(obj, profundidad: int = 0) -> dict:
    """Estructura recursiva de ``obj``: tipos, claves, dtypes y dims — sin valores.

    Los dict (y subclases, como el ``OCRResult`` de paddlex o el nuestro)
    registran ``es_dict`` + sus claves; los ndarray registran dtype, ndim y la
    forma POSTERIOR al primer eje (el primer eje es el número de líneas/filas,
    variable por imagen); listas y tuplas registran longitud y la estructura
    del primer elemento.
    """
    try:
        import numpy as np
    except ImportError:                      # descriptor utilizable sin numpy
        np = None

    if profundidad >= PROFUNDIDAD_MAX:
        return {"tipo": type(obj).__name__, "truncado": True}
    if isinstance(obj, dict):
        return {
            "tipo": type(obj).__name__,
            "es_dict": True,
            "claves": {str(k): describir(v, profundidad + 1)
                       for k, v in obj.items()},
        }
    if np is not None and isinstance(obj, np.ndarray):
        return {"tipo": "ndarray", "dtype": str(obj.dtype),
                "ndim": int(obj.ndim),
                "forma_posterior": [int(d) for d in obj.shape[1:]]}
    if isinstance(obj, (list, tuple)):
        return {
            "tipo": "list" if isinstance(obj, list) else "tuple",
            "n": len(obj),
            "elem": describir(obj[0], profundidad + 1) if len(obj) else None,
        }
    if isinstance(obj, bool):                # antes que int: bool es int
        return {"tipo": "bool"}
    if isinstance(obj, int):
        return {"tipo": "int"}
    if isinstance(obj, float):
        return {"tipo": "float"}
    if isinstance(obj, str):
        return {"tipo": "str"}
    if obj is None:
        return {"tipo": "NoneType"}
    return {"tipo": type(obj).__name__}


def vista_comparable(descriptor: dict | None):
    """Reduce un descriptor a lo INVARIANTE entre imágenes distintas.

    Quita lo que varía con el contenido (número de líneas ``n``, dims de la
    imagen) y conserva lo estructural: nombre de tipo, conjunto de claves,
    dtype/ndim y la ÚLTIMA dimensión de los arrays (canales BGR=3, vértices
    x,y=2, caja x0y0x1y1=4). Dos resultados con la misma forma — aunque sean
    de imágenes distintas — producen vistas IGUALES (comparables con ``==``).
    """
    if descriptor is None:
        return None
    tipo = descriptor.get("tipo")
    if descriptor.get("es_dict"):
        return {"tipo": tipo,
                "claves": {clave: vista_comparable(valor)
                           for clave, valor in descriptor["claves"].items()}}
    if tipo in ("list", "tuple"):
        return {"tipo": tipo, "elem": vista_comparable(descriptor.get("elem"))}
    if tipo == "ndarray":
        forma = descriptor.get("forma_posterior") or []
        return {"tipo": "ndarray", "dtype": descriptor.get("dtype"),
                "ndim": descriptor.get("ndim"),
                "ultima_dim": forma[-1] if forma else None}
    return {"tipo": tipo}
