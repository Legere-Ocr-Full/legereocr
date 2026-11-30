"""Reglas vectoriales de una página nativa → celdas de tabla sin pasar por el umbral de píxeles."""

from __future__ import annotations

import importlib.util
import random
from pathlib import Path

from legereocr.ingesta.pdf import ImagenNativa, iterar_paginas_pdf
from legereocr.salidas.estructura_tabla import construir_tablas
from legereocr.tipos import Palabra

_RUTA = Path(__file__).resolve().parents[1] / "benchmark" / "nativo" / "sintetico.py"
_spec = importlib.util.spec_from_file_location("sintetico_nativo2", _RUTA)
sint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sint)


def _tabla_gris(ruta, gris):
    """Tabla con bordes dibujados con el gris dado (0 = negro, 0.93 = casi invisible)."""
    ops, gt, _ = sint.pagina_tabla(random.Random(5), "barajado", True)
    ops.insert(0, f"{gris} G")
    sint.escribir_pdf(ruta, [ops])
    return gt


def _tablas(ruta):
    crudo = next(iter(iterar_paginas_pdf(ruta)))
    esc = crudo.dpi_efectivo / 72.0
    img = crudo.cargar_imagen()
    palabras = [Palabra(texto=p.texto, caja=tuple(v * esc for v in p.caja_pt), confianza=1.0)
                for ln in crudo.lineas_nativas for p in ln.palabras]
    return img, construir_tablas(img, palabras)


def test_imagen_nativa_lleva_las_reglas_en_px(tmp_path):
    _tabla_gris(tmp_path / "t.pdf", 0.0)
    img, _ = _tablas(tmp_path / "t.pdf")
    assert isinstance(img, ImagenNativa)
    assert len(img.reglas_px) >= 8 + 6        # 8 filas + 6 columnas de borde
    assert img[:10].reglas_px == ()           # un recorte pierde las reglas (otro marco)


def test_linea_gris_casi_invisible_igual_forma_la_tabla(tmp_path):
    gt = _tabla_gris(tmp_path / "t.pdf", 0.93)
    img, tablas = _tablas(tmp_path / "t.pdf")
    from legereocr.ingesta.pdf import np
    # contraste: la misma página SIN reglas (solo píxeles) no ve la tabla
    assert construir_tablas(img.view(np.ndarray), []) == []
    assert len(tablas) == 1
    assert (tablas[0].n_filas, tablas[0].n_columnas) == (8, 5)
    textos = {(c.fila, c.columna): c.texto() for c in tablas[0].celdas}
    for c in gt["tablas"][0]["celdas"]:
        assert textos[(c["fila"], c["col"])] == c["texto"]


def test_pagina_sin_reglas_no_cambia_de_tipo(tmp_path):
    ops, _, _ = sint.pagina_form(random.Random(1), "natural")
    sint.escribir_pdf(tmp_path / "f.pdf", [ops])
    img, tablas = _tablas(tmp_path / "f.pdf")
    assert not isinstance(img, ImagenNativa) and tablas == []
